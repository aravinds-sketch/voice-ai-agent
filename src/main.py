import asyncio
import base64
import logging
import os
import uuid
from typing import Dict
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Response
from fastapi.responses import HTMLResponse
import plivo

from services.whisper_stt import WhisperSTT
from services.openai_llm import OpenAILLM
from services.openai_tts import OpenAITTS
from services.plivo_handler import PlivoAudioHandler
from models.reservation import ConversationContext, ConversationState

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Store active calls
active_calls: Dict[str, "CallSession"] = {}


class CallSession:
    """Manages a single call session with all services."""

    def __init__(self, call_id: str):
        self.call_id = call_id
        self.context = ConversationContext(call_id=call_id)

        # Initialize services
        self.stt = WhisperSTT(api_key=os.getenv("OPENAI_API_KEY"))
        self.llm = OpenAILLM(api_key=os.getenv("OPENAI_API_KEY"))
        self.tts = OpenAITTS(api_key=os.getenv("OPENAI_API_KEY"))

        self.plivo_handler: PlivoAudioHandler = None
        self.is_processing = False
        self.pending_transcript = ""

    async def start(self, plivo_handler: PlivoAudioHandler):
        """Start the call session."""
        self.plivo_handler = plivo_handler

        # Connect to Whisper STT
        await self.stt.connect(on_transcript=self.on_transcript)

        # Send initial greeting
        greeting = await self.llm.get_initial_greeting()
        self.context.add_message("assistant", greeting)
        await self.speak(greeting)

        logger.info(f"Call session started: {self.call_id}")

    async def on_transcript(self, transcript: str, is_final: bool):
        """Handle transcribed speech from the caller."""
        if not transcript.strip():
            return

        if is_final:
            # Process the final transcript
            self.pending_transcript = ""
            logger.info(f"Caller said: {transcript}")

            # Don't process if already processing
            if self.is_processing:
                return

            self.is_processing = True
            try:
                await self.process_user_input(transcript)
            finally:
                self.is_processing = False
        else:
            # Accumulate interim results
            self.pending_transcript = transcript

    async def process_user_input(self, user_message: str):
        """Process user input and generate response."""
        # Add user message to context
        self.context.add_message("user", user_message)

        # Generate LLM response
        response = await self.llm.generate_response(
            conversation_history=self.context.get_messages_for_llm()[:-1],  # Exclude current message
            user_message=user_message,
        )

        # Add assistant response to context
        self.context.add_message("assistant", response)

        # Speak the response
        await self.speak(response)

    async def speak(self, text: str):
        """Convert text to speech and send to caller."""
        try:
            # Generate TTS audio in mulaw format for telephony
            audio_bytes = await self.tts.text_to_speech_mulaw(text)

            # Send audio to caller via Plivo
            if self.plivo_handler:
                await self.plivo_handler.send_audio(audio_bytes)

            logger.info(f"Agent said: {text}")

        except Exception as e:
            logger.error(f"Error in speak: {e}")

    async def handle_audio(self, audio_bytes: bytes):
        """Handle incoming audio from caller."""
        # Send audio to Whisper for transcription
        await self.stt.send_audio(audio_bytes)

    async def end(self):
        """End the call session and cleanup."""
        await self.stt.close()
        await self.tts.close()
        logger.info(f"Call session ended: {self.call_id}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    logger.info("Starting Voice AI Agent Server...")
    yield
    # Cleanup on shutdown
    for call_id, session in list(active_calls.items()):
        await session.end()
    logger.info("Voice AI Agent Server stopped")


# Create FastAPI app
app = FastAPI(
    title="Voice AI Agent - Mario's Italian Kitchen",
    description="Conversational Voice AI for restaurant reservations",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "status": "running",
        "service": "Voice AI Agent",
        "active_calls": len(active_calls),
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/plivo/answer")
async def plivo_answer():
    """
    Plivo webhook for answering inbound calls.
    Returns XML to start audio streaming.
    """
    # Get WebSocket URL from environment or construct it
    ws_url = os.getenv("WEBSOCKET_URL", "wss://your-server.com/ws/audio")

    # Create Plivo XML response
    response = plivo.xml.ResponseElement()

    # Start audio streaming
    stream = plivo.xml.StreamElement(
        ws_url,
        bidirectional=True,
        audioTrack="inbound",
        contentType="audio/x-mulaw;rate=8000",
    )
    response.add(stream)

    # Keep the call alive
    response.add(plivo.xml.WaitElement(length=3600))  # 1 hour max

    xml_response = response.to_string()
    logger.info(f"Plivo answer XML: {xml_response}")

    return Response(content=xml_response, media_type="application/xml")


@app.websocket("/ws/audio")
async def websocket_audio(websocket: WebSocket):
    """
    WebSocket endpoint for Plivo audio streaming.
    Handles bidirectional audio communication.
    """
    call_id = str(uuid.uuid4())
    session = CallSession(call_id)
    active_calls[call_id] = session

    plivo_handler = PlivoAudioHandler(websocket)

    try:
        async def on_call_start(plivo_call_id: str):
            """Called when Plivo call starts."""
            nonlocal call_id
            # Update call_id with Plivo's call ID
            if plivo_call_id:
                old_id = call_id
                call_id = plivo_call_id
                session.call_id = call_id
                session.context.call_id = call_id
                active_calls[call_id] = session
                if old_id in active_calls:
                    del active_calls[old_id]
            await session.start(plivo_handler)

        async def on_call_end():
            """Called when Plivo call ends."""
            await session.end()
            if call_id in active_calls:
                del active_calls[call_id]

        async def on_audio_received(audio_bytes: bytes):
            """Called when audio is received from caller."""
            await session.handle_audio(audio_bytes)

        # Handle the WebSocket connection
        await plivo_handler.handle_connection(
            on_audio_received=on_audio_received,
            on_call_start=on_call_start,
            on_call_end=on_call_end,
        )

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {call_id}")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        await session.end()
        if call_id in active_calls:
            del active_calls[call_id]


@app.get("/demo", response_class=HTMLResponse)
async def demo_page():
    """
    Demo page for testing the voice agent without Plivo.
    Uses browser microphone for input.
    """
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Voice AI Agent Demo - Mario's Italian Kitchen</title>
        <style>
            body {
                font-family: 'Segoe UI', Arial, sans-serif;
                max-width: 800px;
                margin: 0 auto;
                padding: 20px;
                background: #1a1a2e;
                color: #eee;
            }
            h1 {
                color: #e94560;
                text-align: center;
            }
            .container {
                background: #16213e;
                border-radius: 10px;
                padding: 20px;
                margin: 20px 0;
            }
            .chat-box {
                height: 400px;
                overflow-y: auto;
                border: 1px solid #e94560;
                border-radius: 8px;
                padding: 15px;
                margin-bottom: 20px;
                background: #0f0f23;
            }
            .message {
                margin: 10px 0;
                padding: 10px 15px;
                border-radius: 15px;
                max-width: 80%;
            }
            .user {
                background: #e94560;
                margin-left: auto;
                text-align: right;
            }
            .agent {
                background: #0f3460;
                margin-right: auto;
            }
            .controls {
                display: flex;
                gap: 10px;
                justify-content: center;
            }
            button {
                padding: 15px 30px;
                font-size: 16px;
                border: none;
                border-radius: 25px;
                cursor: pointer;
                transition: all 0.3s;
            }
            #startBtn {
                background: #e94560;
                color: white;
            }
            #startBtn:hover {
                background: #ff6b6b;
            }
            #startBtn:disabled {
                background: #666;
            }
            #stopBtn {
                background: #333;
                color: white;
            }
            #stopBtn:hover {
                background: #555;
            }
            .status {
                text-align: center;
                color: #888;
                margin: 10px 0;
            }
            .recording {
                color: #e94560;
                animation: pulse 1s infinite;
            }
            @keyframes pulse {
                0%, 100% { opacity: 1; }
                50% { opacity: 0.5; }
            }
        </style>
    </head>
    <body>
        <h1>Mario's Italian Kitchen</h1>
        <h2 style="text-align: center; color: #888;">Voice AI Reservation Agent</h2>

        <div class="container">
            <div class="chat-box" id="chatBox"></div>
            <div class="status" id="status">Click "Start Call" to begin</div>
            <div class="controls">
                <button id="startBtn" onclick="startCall()">Start Call</button>
                <button id="stopBtn" onclick="stopCall()" disabled>End Call</button>
            </div>
        </div>

        <script>
            const chatBox = document.getElementById('chatBox');
            const status = document.getElementById('status');
            const startBtn = document.getElementById('startBtn');
            const stopBtn = document.getElementById('stopBtn');

            let ws = null;
            let mediaRecorder = null;
            let audioContext = null;

            function addMessage(text, isUser) {
                const div = document.createElement('div');
                div.className = 'message ' + (isUser ? 'user' : 'agent');
                div.textContent = text;
                chatBox.appendChild(div);
                chatBox.scrollTop = chatBox.scrollHeight;
            }

            async function startCall() {
                try {
                    // Connect to WebSocket
                    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                    ws = new WebSocket(`${protocol}//${window.location.host}/ws/demo`);

                    ws.onopen = async () => {
                        status.textContent = 'Connected! Speak into your microphone...';
                        status.className = 'status recording';
                        startBtn.disabled = true;
                        stopBtn.disabled = false;

                        // Get microphone access
                        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

                        // Set up audio context for processing
                        audioContext = new AudioContext({ sampleRate: 8000 });
                        const source = audioContext.createMediaStreamSource(stream);
                        const processor = audioContext.createScriptProcessor(4096, 1, 1);

                        processor.onaudioprocess = (e) => {
                            if (ws && ws.readyState === WebSocket.OPEN) {
                                const inputData = e.inputBuffer.getChannelData(0);
                                // Convert to mulaw would go here in production
                                // For demo, we send raw audio
                                const buffer = new ArrayBuffer(inputData.length * 2);
                                const view = new DataView(buffer);
                                for (let i = 0; i < inputData.length; i++) {
                                    view.setInt16(i * 2, inputData[i] * 32767, true);
                                }
                                ws.send(buffer);
                            }
                        };

                        source.connect(processor);
                        processor.connect(audioContext.destination);
                    };

                    ws.onmessage = (event) => {
                        const data = JSON.parse(event.data);
                        if (data.type === 'transcript') {
                            addMessage(data.text, true);
                        } else if (data.type === 'response') {
                            addMessage(data.text, false);
                            // Play audio response
                            if (data.audio) {
                                const audio = new Audio('data:audio/mp3;base64,' + data.audio);
                                audio.play();
                            }
                        }
                    };

                    ws.onclose = () => {
                        status.textContent = 'Call ended';
                        status.className = 'status';
                        startBtn.disabled = false;
                        stopBtn.disabled = true;
                    };

                } catch (err) {
                    console.error('Error:', err);
                    status.textContent = 'Error: ' + err.message;
                }
            }

            function stopCall() {
                if (ws) {
                    ws.close();
                }
                if (audioContext) {
                    audioContext.close();
                }
                status.textContent = 'Call ended';
                status.className = 'status';
                startBtn.disabled = false;
                stopBtn.disabled = true;
            }
        </script>
    </body>
    </html>
    """


@app.websocket("/ws/demo")
async def websocket_demo(websocket: WebSocket):
    """
    Demo WebSocket endpoint for browser-based testing.
    Simulates the call flow without Plivo.
    """
    await websocket.accept()
    call_id = str(uuid.uuid4())

    # Initialize services
    llm = OpenAILLM(api_key=os.getenv("OPENAI_API_KEY"))
    tts = OpenAITTS(api_key=os.getenv("OPENAI_API_KEY"))
    stt = WhisperSTT(api_key=os.getenv("OPENAI_API_KEY"))

    conversation_history = []

    try:
        # Send initial greeting
        greeting = await llm.get_initial_greeting()
        conversation_history.append({"role": "assistant", "content": greeting})

        # Generate greeting audio
        audio_bytes = await tts.text_to_speech(greeting)
        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        await websocket.send_json({
            "type": "response",
            "text": greeting,
            "audio": audio_b64,
        })

        # Connect to Whisper STT
        async def on_transcript(text: str, is_final: bool):
            if is_final and text.strip():
                # Send transcript to client
                await websocket.send_json({
                    "type": "transcript",
                    "text": text,
                })

                # Add to history
                conversation_history.append({"role": "user", "content": text})

                # Generate response
                response = await llm.generate_response(
                    conversation_history=conversation_history[:-1],
                    user_message=text,
                )
                conversation_history.append({"role": "assistant", "content": response})

                # Generate audio
                audio_bytes = await tts.text_to_speech(response)
                audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

                await websocket.send_json({
                    "type": "response",
                    "text": response,
                    "audio": audio_b64,
                })

        await stt.connect(on_transcript)

        # Receive audio from browser
        while True:
            data = await websocket.receive_bytes()
            await stt.send_audio(data)

    except WebSocketDisconnect:
        logger.info(f"Demo WebSocket disconnected: {call_id}")
    except Exception as e:
        logger.error(f"Demo WebSocket error: {e}")
    finally:
        await stt.close()
        await tts.close()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))

    uvicorn.run(app, host=host, port=port)
