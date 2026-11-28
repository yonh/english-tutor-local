"""TTS: kokoro-onnx speech synthesis."""

import os
import re

import numpy as np


def sanitize_for_speech(text):
    """Strip emojis and other unspeakable characters from LLM output."""
    text = re.sub(r"[^\w\s,.;:!?'\"()\-\u00e0-\u00ff]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


class Mouth:
    SAMPLE_RATE = 24000

    def __init__(self, voice="af_heart", speed=1.0):
        from kokoro_onnx import Kokoro

        self.kokoro = Kokoro(
            os.path.join(MODELS_DIR, "kokoro-v1.0.onnx"),
            os.path.join(MODELS_DIR, "voices-v1.0.bin"),
        )
        self.voice = voice
        self.speed = speed

    def synthesize(self, text):
        """Return PCM16 bytes at 24kHz for the given text."""
        text = sanitize_for_speech(text)
        if not text:
            return b""
        samples, rate = self.kokoro.create(text, voice=self.voice, speed=self.speed, lang="en-us")
        samples = np.asarray(samples, dtype=np.float32)
        samples = np.clip(samples, -1.0, 1.0)
        pcm = (samples * 32767).astype(np.int16)
        return pcm.tobytes()
