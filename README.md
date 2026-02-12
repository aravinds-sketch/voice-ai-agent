# Voice AI Agent - Mario's Italian Kitchen

A conversational Voice AI agent for restaurant reservations using Deepgram (STT), OpenAI (LLM), ElevenLabs (TTS), and Plivo (Voice API).

## Architecture

```
Inbound Call → Plivo → WebSocket → Deepgram STT → OpenAI LLM → ElevenLabs TTS → WebSocket → Plivo → Caller
```

### Components

| Component | Purpose | Technology |
|-----------|---------|------------|
| Voice API | Handle inbound calls | Plivo |
| Speech-to-Text | Convert caller speech to text | Deepgram Nova-2 |
| LLM | Process intent and generate responses | OpenAI GPT-4o-mini |
| Text-to-Speech | Convert agent responses to audio | ElevenLabs |
| Backend Server | Orchestrate the entire flow | Python FastAPI |

## Features

- Real-time speech-to-text transcription
- Natural language conversation for booking reservations
- High-quality voice synthesis
- Collects: date, time, party size, and guest name
- Confirms reservation details before ending call
- Basic error handling for misheard inputs

## Project Structure

```
voice_ai_test/
├── src/
│   ├── main.py                 # FastAPI application
│   ├── models/
│   │   └── reservation.py      # Reservation state models
│   └── services/
│       ├── deepgram_stt.py     # Deepgram STT service
│       ├── openai_llm.py       # OpenAI LLM service
│       ├── elevenlabs_tts.py   # ElevenLabs TTS service
│       └── plivo_handler.py    # Plivo WebSocket handler
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

### 1. Install Dependencies

```bash
cd /Users/aravinds/Desktop/voice_ai_test
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```env
# Deepgram API Key (Speech-to-Text)
DEEPGRAM_API_KEY=your_deepgram_api_key

# OpenAI API Key (LLM)
OPENAI_API_KEY=your_openai_api_key

# ElevenLabs API Key (Text-to-Speech)
ELEVENLABS_API_KEY=your_elevenlabs_api_key
ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM  # Rachel voice (default)

# Plivo Credentials (Voice API)
PLIVO_AUTH_ID=your_plivo_auth_id
PLIVO_AUTH_TOKEN=your_plivo_auth_token
PLIVO_PHONE_NUMBER=your_plivo_phone_number

# Server Configuration
HOST=0.0.0.0
PORT=8000
WEBSOCKET_URL=wss://your-public-url.com/ws/audio
```

### 3. Get API Keys

1. **Deepgram**: Sign up at [deepgram.com](https://deepgram.com) and get an API key
2. **OpenAI**: Get an API key from [platform.openai.com](https://platform.openai.com)
3. **ElevenLabs**: Sign up at [elevenlabs.io](https://elevenlabs.io) and get an API key
4. **Plivo**: Sign up at [plivo.com](https://plivo.com) and get Auth ID and Token

### 4. Run the Server

```bash
cd src
python main.py
```

Or with uvicorn directly:

```bash
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

## Usage

### With Plivo (Production)

1. Deploy the server to a public URL (use ngrok for local testing)
2. Configure Plivo to point to your webhook:
   - Answer URL: `https://your-server.com/plivo/answer`
3. Call your Plivo phone number

### Demo Mode (Browser Testing)

1. Start the server
2. Open `http://localhost:8000/demo` in your browser
3. Click "Start Call" and speak into your microphone

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Health check |
| `/health` | GET | Health check |
| `/plivo/answer` | POST | Plivo webhook for answering calls |
| `/ws/audio` | WebSocket | Plivo audio streaming |
| `/demo` | GET | Browser demo page |
| `/ws/demo` | WebSocket | Browser demo WebSocket |

## Conversation Flow

1. **Greeting**: Agent greets the caller and asks for reservation date
2. **Date Collection**: Agent asks what date they'd like to reserve
3. **Time Collection**: Agent asks for preferred time and offers alternatives
4. **Party Size**: Agent asks how many people will be dining
5. **Name Collection**: Agent asks for a name for the reservation
6. **Confirmation**: Agent confirms all details and thanks the caller

## Example Conversation

```
Agent: "Hi, thanks for calling Mario's Italian Kitchen! I'd be happy to help
        you with a reservation. What date were you thinking?"

Caller: "This Saturday evening, around 7."

Agent: "This Saturday sounds great. I have openings at 6:45 and 7:30.
        Which works better for you?"

Caller: "7:30 is fine."

Agent: "Perfect, 7:30 it is. How many will be joining you?"

Caller: "Four people."

Agent: "Great, party of 4. And what name should I put the reservation under?"

Caller: "Smith."

Agent: "Wonderful! I have you down for Saturday at 7:30 PM, party of 4
        under Smith. We look forward to seeing you!"
```

## Local Development with ngrok

For local testing with Plivo, use ngrok to expose your local server:

```bash
ngrok http 8000
```

Then update your `.env` with the ngrok URL:

```env
WEBSOCKET_URL=wss://your-ngrok-id.ngrok.io/ws/audio
```

And configure Plivo's Answer URL to:
```
https://your-ngrok-id.ngrok.io/plivo/answer
```

## Troubleshooting

### No audio from agent
- Check ElevenLabs API key and voice ID
- Verify the voice ID exists in your ElevenLabs account

### Transcription not working
- Check Deepgram API key
- Ensure audio is in correct format (mulaw, 8kHz for Plivo)

### LLM not responding
- Check OpenAI API key
- Verify you have API credits available

### WebSocket connection failing
- Ensure your server is publicly accessible
- Check that WEBSOCKET_URL is correct in .env
- Verify Plivo webhook configuration
