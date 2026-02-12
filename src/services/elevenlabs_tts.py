import asyncio
import base64
import logging
from typing import AsyncGenerator, Optional
import aiohttp

logger = logging.getLogger(__name__)


class ElevenLabsTTS:
    """
    ElevenLabs Text-to-Speech service.
    Converts text to natural-sounding speech audio.
    """

    BASE_URL = "https://api.elevenlabs.io/v1"

    # Recommended voices for phone/customer service
    RECOMMENDED_VOICES = {
        "rachel": "21m00Tcm4TlvDq8ikWAM",  # Warm, professional female
        "drew": "29vD33N1CtxCmqQRPOHJ",  # Friendly male
        "clyde": "2EiwWnXFnvU5JabPnv8n",  # Professional male
        "sarah": "EXAVITQu4vr4xnSDxMaL",  # Conversational female
    }

    def __init__(
        self,
        api_key: str,
        voice_id: Optional[str] = None,
        model_id: str = "eleven_turbo_v2",
    ):
        """
        Initialize ElevenLabs TTS.

        Args:
            api_key: ElevenLabs API key
            voice_id: Voice ID to use (defaults to Rachel)
            model_id: Model to use (eleven_turbo_v2 is fastest)
        """
        self.api_key = api_key
        self.voice_id = voice_id or self.RECOMMENDED_VOICES["rachel"]
        self.model_id = model_id
        self.session: Optional[aiohttp.ClientSession] = None

    async def _ensure_session(self):
        """Ensure aiohttp session exists."""
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession(
                headers={
                    "xi-api-key": self.api_key,
                    "Content-Type": "application/json",
                }
            )

    async def text_to_speech(self, text: str) -> bytes:
        """
        Convert text to speech and return audio bytes.

        Args:
            text: Text to convert to speech

        Returns:
            Audio bytes in MP3 format
        """
        await self._ensure_session()

        url = f"{self.BASE_URL}/text-to-speech/{self.voice_id}"

        payload = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "style": 0.0,
                "use_speaker_boost": True,
            },
        }

        try:
            async with self.session.post(url, json=payload) as response:
                if response.status == 200:
                    audio_data = await response.read()
                    logger.debug(f"Generated {len(audio_data)} bytes of audio")
                    return audio_data
                else:
                    error_text = await response.text()
                    logger.error(f"ElevenLabs API error: {response.status} - {error_text}")
                    raise Exception(f"TTS API error: {response.status}")

        except Exception as e:
            logger.error(f"Error in text_to_speech: {e}")
            raise

    async def text_to_speech_stream(
        self, text: str
    ) -> AsyncGenerator[bytes, None]:
        """
        Stream text to speech for lower latency.

        Args:
            text: Text to convert to speech

        Yields:
            Audio chunks as they become available
        """
        await self._ensure_session()

        url = f"{self.BASE_URL}/text-to-speech/{self.voice_id}/stream"

        payload = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
            },
            "output_format": "ulaw_8000",  # Phone-compatible format
        }

        try:
            async with self.session.post(url, json=payload) as response:
                if response.status == 200:
                    async for chunk in response.content.iter_chunked(1024):
                        yield chunk
                else:
                    error_text = await response.text()
                    logger.error(f"ElevenLabs stream error: {response.status} - {error_text}")
                    raise Exception(f"TTS stream error: {response.status}")

        except Exception as e:
            logger.error(f"Error in text_to_speech_stream: {e}")
            raise

    async def text_to_speech_mulaw(self, text: str) -> bytes:
        """
        Convert text to speech in mulaw format for Plivo.

        Args:
            text: Text to convert

        Returns:
            Audio bytes in mulaw 8kHz format
        """
        await self._ensure_session()

        url = f"{self.BASE_URL}/text-to-speech/{self.voice_id}"

        payload = {
            "text": text,
            "model_id": self.model_id,
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "style": 0.0,
                "use_speaker_boost": True,
            },
            "output_format": "ulaw_8000",  # mulaw format at 8kHz for telephony
        }

        try:
            async with self.session.post(url, json=payload) as response:
                if response.status == 200:
                    audio_data = await response.read()
                    logger.debug(f"Generated {len(audio_data)} bytes of mulaw audio")
                    return audio_data
                else:
                    error_text = await response.text()
                    logger.error(f"ElevenLabs API error: {response.status} - {error_text}")
                    raise Exception(f"TTS API error: {response.status}")

        except Exception as e:
            logger.error(f"Error in text_to_speech_mulaw: {e}")
            raise

    async def close(self):
        """Close the aiohttp session."""
        if self.session and not self.session.closed:
            await self.session.close()
            logger.info("ElevenLabs session closed")
