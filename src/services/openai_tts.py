import logging
import struct
from typing import Optional

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# Mulaw encoding table (PCM to mulaw)
MULAW_BIAS = 0x84
MULAW_CLIP = 32635


def _pcm_to_mulaw(pcm_value: int) -> int:
    """Convert a single 16-bit PCM sample to 8-bit mulaw."""
    sign = (pcm_value >> 8) & 0x80
    if sign:
        pcm_value = -pcm_value
    if pcm_value > MULAW_CLIP:
        pcm_value = MULAW_CLIP
    pcm_value += MULAW_BIAS

    exponent = 7
    for i in range(7, 0, -1):
        if pcm_value & (1 << (i + 3)):
            exponent = i
            break
    else:
        exponent = 0

    mantissa = (pcm_value >> (exponent + 3)) & 0x0F
    mulaw_byte = ~(sign | (exponent << 4) | mantissa) & 0xFF
    return mulaw_byte


def pcm_to_mulaw(pcm_data: bytes) -> bytes:
    """Convert PCM audio (16-bit, little-endian) to mulaw."""
    samples = struct.unpack(f"<{len(pcm_data) // 2}h", pcm_data)
    mulaw_samples = [_pcm_to_mulaw(s) for s in samples]
    return bytes(mulaw_samples)


def resample_linear(pcm_data: bytes, from_rate: int, to_rate: int) -> bytes:
    """
    Simple linear interpolation resampling.

    Args:
        pcm_data: Input PCM data (16-bit, mono, little-endian)
        from_rate: Original sample rate
        to_rate: Target sample rate

    Returns:
        Resampled PCM data
    """
    samples = struct.unpack(f"<{len(pcm_data) // 2}h", pcm_data)

    ratio = from_rate / to_rate
    new_length = int(len(samples) / ratio)

    resampled = []
    for i in range(new_length):
        src_idx = i * ratio
        idx = int(src_idx)
        frac = src_idx - idx

        if idx + 1 < len(samples):
            # Linear interpolation
            sample = int(samples[idx] * (1 - frac) + samples[idx + 1] * frac)
        else:
            sample = samples[idx] if idx < len(samples) else 0

        resampled.append(sample)

    return struct.pack(f"<{len(resampled)}h", *resampled)


class OpenAITTS:
    """
    OpenAI Text-to-Speech service.
    Converts text to speech audio using OpenAI's TTS API.
    """

    # Available voices
    VOICES = {
        "alloy": "alloy",      # Neutral
        "echo": "echo",        # Male
        "fable": "fable",      # British
        "onyx": "onyx",        # Deep male
        "nova": "nova",        # Female
        "shimmer": "shimmer",  # Female, warm
    }

    def __init__(
        self,
        api_key: str,
        voice: str = "nova",
        model: str = "tts-1",
    ):
        """
        Initialize OpenAI TTS.

        Args:
            api_key: OpenAI API key
            voice: Voice to use (alloy, echo, fable, onyx, nova, shimmer)
            model: Model to use (tts-1 for speed, tts-1-hd for quality)
        """
        self.client = AsyncOpenAI(api_key=api_key)
        self.voice = voice
        self.model = model

    async def text_to_speech(self, text: str) -> bytes:
        """
        Convert text to speech and return audio bytes.

        Args:
            text: Text to convert to speech

        Returns:
            Audio bytes in MP3 format
        """
        try:
            response = await self.client.audio.speech.create(
                model=self.model,
                voice=self.voice,
                input=text,
                response_format="mp3",
            )

            audio_data = response.content
            logger.debug(f"Generated {len(audio_data)} bytes of MP3 audio")
            return audio_data

        except Exception as e:
            logger.error(f"Error in text_to_speech: {e}")
            raise

    async def text_to_speech_mulaw(self, text: str) -> bytes:
        """
        Convert text to speech in mulaw format for Plivo telephony.

        Args:
            text: Text to convert

        Returns:
            Audio bytes in mulaw 8kHz format
        """
        try:
            # Get PCM audio from OpenAI (24kHz, 16-bit, mono)
            response = await self.client.audio.speech.create(
                model=self.model,
                voice=self.voice,
                input=text,
                response_format="pcm",  # Raw PCM: 24kHz, 16-bit, mono, little-endian
            )

            pcm_24k = response.content
            logger.debug(f"Got {len(pcm_24k)} bytes of PCM audio from OpenAI")

            # Resample from 24kHz to 8kHz
            pcm_8k = resample_linear(pcm_24k, 24000, 8000)

            # Convert to mulaw
            mulaw_audio = pcm_to_mulaw(pcm_8k)

            logger.debug(f"Converted to {len(mulaw_audio)} bytes of mulaw audio")
            return mulaw_audio

        except Exception as e:
            logger.error(f"Error in text_to_speech_mulaw: {e}")
            raise

    async def close(self):
        """Close the TTS service (no-op for OpenAI, but keeps interface consistent)."""
        logger.info("OpenAI TTS closed")
