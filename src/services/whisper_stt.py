import asyncio
import io
import logging
import struct
import wave
from typing import Callable, Optional

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# Mulaw to linear PCM conversion table
MULAW_DECODE_TABLE = [
    -32124, -31100, -30076, -29052, -28028, -27004, -25980, -24956,
    -23932, -22908, -21884, -20860, -19836, -18812, -17788, -16764,
    -15996, -15484, -14972, -14460, -13948, -13436, -12924, -12412,
    -11900, -11388, -10876, -10364, -9852, -9340, -8828, -8316,
    -7932, -7676, -7420, -7164, -6908, -6652, -6396, -6140,
    -5884, -5628, -5372, -5116, -4860, -4604, -4348, -4092,
    -3900, -3772, -3644, -3516, -3388, -3260, -3132, -3004,
    -2876, -2748, -2620, -2492, -2364, -2236, -2108, -1980,
    -1884, -1820, -1756, -1692, -1628, -1564, -1500, -1436,
    -1372, -1308, -1244, -1180, -1116, -1052, -988, -924,
    -876, -844, -812, -780, -748, -716, -684, -652,
    -620, -588, -556, -524, -492, -460, -428, -396,
    -372, -356, -340, -324, -308, -292, -276, -260,
    -244, -228, -212, -196, -180, -164, -148, -132,
    -120, -112, -104, -96, -88, -80, -72, -64,
    -56, -48, -40, -32, -24, -16, -8, 0,
    32124, 31100, 30076, 29052, 28028, 27004, 25980, 24956,
    23932, 22908, 21884, 20860, 19836, 18812, 17788, 16764,
    15996, 15484, 14972, 14460, 13948, 13436, 12924, 12412,
    11900, 11388, 10876, 10364, 9852, 9340, 8828, 8316,
    7932, 7676, 7420, 7164, 6908, 6652, 6396, 6140,
    5884, 5628, 5372, 5116, 4860, 4604, 4348, 4092,
    3900, 3772, 3644, 3516, 3388, 3260, 3132, 3004,
    2876, 2748, 2620, 2492, 2364, 2236, 2108, 1980,
    1884, 1820, 1756, 1692, 1628, 1564, 1500, 1436,
    1372, 1308, 1244, 1180, 1116, 1052, 988, 924,
    876, 844, 812, 780, 748, 716, 684, 652,
    620, 588, 556, 524, 492, 460, 428, 396,
    372, 356, 340, 324, 308, 292, 276, 260,
    244, 228, 212, 196, 180, 164, 148, 132,
    120, 112, 104, 96, 88, 80, 72, 64,
    56, 48, 40, 32, 24, 16, 8, 0,
]


class WhisperSTT:
    """
    OpenAI Whisper Speech-to-Text service with audio buffering.
    Buffers audio and uses silence detection to determine when to transcribe.
    """

    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(api_key=api_key)
        self.on_transcript: Optional[Callable[[str, bool], None]] = None

        # Audio buffering
        self.audio_buffer: bytearray = bytearray()
        self.is_connected = False

        # Silence detection parameters
        self.sample_rate = 8000
        self.silence_threshold = 500  # Energy threshold for silence
        self.silence_duration_ms = 700  # ms of silence to trigger transcription
        self.min_audio_duration_ms = 300  # Minimum audio to process

        # State tracking
        self.last_audio_time = 0
        self.speech_started = False
        self.silence_samples = 0
        self.processing_task: Optional[asyncio.Task] = None
        self._monitor_task: Optional[asyncio.Task] = None

    async def connect(self, on_transcript: Callable[[str, bool], None]):
        """
        Initialize the Whisper STT service.

        Args:
            on_transcript: Callback function called with (transcript_text, is_final)
        """
        self.on_transcript = on_transcript
        self.is_connected = True
        self.audio_buffer = bytearray()
        self.speech_started = False
        self.silence_samples = 0

        # Start background monitor for silence detection
        self._monitor_task = asyncio.create_task(self._silence_monitor())

        logger.info("Whisper STT initialized")

    async def _silence_monitor(self):
        """Monitor for extended silence to trigger transcription."""
        while self.is_connected:
            await asyncio.sleep(0.1)  # Check every 100ms

            if self.speech_started and len(self.audio_buffer) > 0:
                # Calculate how many samples represent silence duration
                silence_threshold_samples = int(
                    self.sample_rate * self.silence_duration_ms / 1000
                )

                if self.silence_samples >= silence_threshold_samples:
                    # Enough silence detected, transcribe the buffer
                    await self._process_buffer()

    def _mulaw_to_pcm(self, mulaw_data: bytes) -> bytes:
        """Convert mulaw audio to linear PCM."""
        pcm_data = []
        for byte in mulaw_data:
            pcm_data.append(MULAW_DECODE_TABLE[byte])
        return struct.pack(f"<{len(pcm_data)}h", *pcm_data)

    def _calculate_energy(self, pcm_data: bytes) -> float:
        """Calculate the energy (loudness) of PCM audio."""
        if len(pcm_data) < 2:
            return 0

        samples = struct.unpack(f"<{len(pcm_data) // 2}h", pcm_data)
        if not samples:
            return 0

        # Calculate RMS energy
        sum_squares = sum(s * s for s in samples)
        return (sum_squares / len(samples)) ** 0.5

    async def send_audio(self, audio_data: bytes):
        """
        Receive audio data for transcription.

        Args:
            audio_data: Raw audio bytes (mulaw encoded, 8kHz)
        """
        if not self.is_connected:
            return

        # Convert mulaw to PCM for energy analysis
        pcm_data = self._mulaw_to_pcm(audio_data)
        energy = self._calculate_energy(pcm_data)

        # Add to buffer (store original mulaw for smaller buffer size)
        self.audio_buffer.extend(audio_data)

        # Check if this is speech or silence
        if energy > self.silence_threshold:
            self.speech_started = True
            self.silence_samples = 0
        else:
            self.silence_samples += len(audio_data)

    async def _process_buffer(self):
        """Process the audio buffer and get transcription."""
        if not self.audio_buffer or not self.on_transcript:
            return

        # Check minimum duration
        duration_ms = len(self.audio_buffer) * 1000 / self.sample_rate
        if duration_ms < self.min_audio_duration_ms:
            self.audio_buffer = bytearray()
            self.speech_started = False
            self.silence_samples = 0
            return

        # Copy and clear buffer
        audio_to_process = bytes(self.audio_buffer)
        self.audio_buffer = bytearray()
        self.speech_started = False
        self.silence_samples = 0

        try:
            # Convert mulaw to PCM
            pcm_data = self._mulaw_to_pcm(audio_to_process)

            # Create WAV file in memory
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)  # 16-bit
                wav_file.setframerate(self.sample_rate)
                wav_file.writeframes(pcm_data)

            wav_buffer.seek(0)
            wav_buffer.name = "audio.wav"

            # Send to Whisper API
            logger.debug(f"Sending {len(audio_to_process)} bytes to Whisper")

            response = await self.client.audio.transcriptions.create(
                model="whisper-1",
                file=wav_buffer,
                language="en",
                response_format="text",
            )

            transcript = response.strip()

            if transcript:
                logger.debug(f"Whisper transcript: {transcript}")
                await self.on_transcript(transcript, True)

        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")

    async def close(self):
        """Close the Whisper STT service."""
        self.is_connected = False

        # Cancel monitor task
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass

        # Process any remaining audio
        if self.audio_buffer and self.speech_started:
            await self._process_buffer()

        self.audio_buffer = bytearray()
        logger.info("Whisper STT closed")
