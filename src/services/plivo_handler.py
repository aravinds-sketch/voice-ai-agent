import asyncio
import base64
import json
import logging
from typing import Callable, Optional
from fastapi import WebSocket

logger = logging.getLogger(__name__)


class PlivoAudioHandler:
    """
    Handles Plivo audio streaming WebSocket connection.
    Receives audio from caller and sends audio back.
    """

    def __init__(self, websocket: WebSocket):
        self.websocket = websocket
        self.stream_id: Optional[str] = None
        self.call_id: Optional[str] = None
        self.is_active = False
        self.on_audio_received: Optional[Callable[[bytes], None]] = None

    async def handle_connection(
        self,
        on_audio_received: Callable[[bytes], None],
        on_call_start: Optional[Callable[[str], None]] = None,
        on_call_end: Optional[Callable[[], None]] = None,
    ):
        """
        Handle the Plivo WebSocket connection.

        Args:
            on_audio_received: Callback when audio data is received
            on_call_start: Callback when call starts
            on_call_end: Callback when call ends
        """
        self.on_audio_received = on_audio_received

        try:
            await self.websocket.accept()
            self.is_active = True
            logger.info("Plivo WebSocket connection accepted")

            async for message in self.websocket.iter_text():
                try:
                    data = json.loads(message)
                    event = data.get("event")

                    if event == "start":
                        # Call has started - log raw data to debug format
                        logger.info(f"Raw start event: {data}")

                        # Try different field name formats (Plivo uses nested 'start' object)
                        start_data = data.get("start", {})
                        self.stream_id = (
                            data.get("streamId") or
                            data.get("stream_id") or
                            start_data.get("streamId") or
                            start_data.get("streamSid") or
                            "default_stream"  # Fallback to allow audio
                        )
                        self.call_id = (
                            data.get("callId") or
                            data.get("call_id") or
                            start_data.get("callId") or
                            start_data.get("callSid")
                        )
                        logger.info(f"Call started - Stream ID: {self.stream_id}, Call ID: {self.call_id}")
                        if on_call_start:
                            await on_call_start(self.call_id)

                    elif event == "media":
                        # Audio data received from caller
                        media = data.get("media", {})
                        payload = media.get("payload")
                        if payload:
                            # Decode base64 audio
                            audio_bytes = base64.b64decode(payload)
                            if self.on_audio_received:
                                await self.on_audio_received(audio_bytes)

                    elif event == "stop":
                        # Call has ended
                        logger.info(f"Call ended - Stream ID: {self.stream_id}")
                        if on_call_end:
                            await on_call_end()
                        break

                except json.JSONDecodeError as e:
                    logger.error(f"Failed to parse Plivo message: {e}")

        except Exception as e:
            logger.error(f"Error in Plivo handler: {e}")
        finally:
            self.is_active = False

    async def send_audio(self, audio_bytes: bytes):
        """
        Send audio back to the caller via Plivo.

        Args:
            audio_bytes: Audio data in mulaw format
        """
        if not self.is_active or not self.stream_id:
            logger.warning("Cannot send audio - connection not active")
            return

        try:
            # Encode audio as base64
            payload = base64.b64encode(audio_bytes).decode("utf-8")

            message = {
                "event": "playAudio",
                "media": {
                    "contentType": "audio/x-mulaw",
                    "sampleRate": 8000,
                    "payload": payload,
                },
            }

            await self.websocket.send_text(json.dumps(message))
            logger.debug(f"Sent {len(audio_bytes)} bytes of audio to caller")

        except Exception as e:
            logger.error(f"Error sending audio to Plivo: {e}")

    async def send_clear(self):
        """Clear any queued audio on Plivo side."""
        if not self.is_active:
            return

        try:
            message = {"event": "clear"}
            await self.websocket.send_text(json.dumps(message))
            logger.debug("Sent clear signal to Plivo")
        except Exception as e:
            logger.error(f"Error sending clear to Plivo: {e}")

    async def close(self):
        """Close the WebSocket connection."""
        self.is_active = False
        try:
            await self.websocket.close()
            logger.info("Plivo WebSocket closed")
        except Exception as e:
            logger.error(f"Error closing Plivo WebSocket: {e}")
