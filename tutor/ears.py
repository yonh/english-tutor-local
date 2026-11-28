"""ASR: faster-whisper transcription."""

import numpy as np


class Ears:
    def __init__(self, model_size="small"):
        from faster_whisper import WhisperModel

        try:
            self.model = WhisperModel(model_size, device="mps", compute_type="float16")
        except Exception:
            self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, pcm16_bytes, sample_rate=16000):
        """Transcribe 16-bit PCM bytes. Returns (text, language)."""
        audio = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        segments, info = self.model.transcribe(
            audio, beam_size=1, best_of=1,
            vad_filter=False,
            without_timestamps=True,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return text, info.language
