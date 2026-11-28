"""Offline English tutor voice service.

Pipeline: browser mic -> PCM16/16kHz over WebSocket -> silero VAD ->
faster-whisper ASR -> Qwen3-4B (MLX) streaming -> kokoro TTS per sentence ->
PCM16/24kHz audio chunks back to browser. Supports barge-in.
"""

import asyncio
import json
import logging
import time

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("tutor")

SAMPLE_RATE_IN = 16000
VAD_WINDOW = 512  # samples per silero frame at 16kHz (32ms)
SPEECH_THRESH = 0.5
END_OF_SPEECH_MS = 700  # silence duration to close an utterance
MIN_UTTERANCE_MS = 300

app = FastAPI()

# ---- lazy singletons ----
_brain = None
_ears = None
_mouth = None
_vad = None


def get_vad():
    global _vad
    if _vad is None:
        from silero_vad import load_silero_vad
        _vad = load_silero_vad(onnx=False)
    return _vad


def get_ears():
    global _ears
    if _ears is None:
        from tutor.ears import Ears
        log.info("loading whisper...")
        _ears = Ears()
        log.info("whisper ready")
    return _ears


def get_brain():
    global _brain
    if _brain is None:
        from tutor.brain import TutorBrain
        log.info("loading LLM...")
        _brain = TutorBrain()
        log.info("LLM ready")
    return _brain


def get_mouth():
    global _mouth
    if _mouth is None:
        from tutor.mouth import Mouth
        log.info("loading kokoro...")
        _mouth = Mouth()
        log.info("kokoro ready")
    return _mouth


class UtteranceDetector:
    """State machine over silero VAD probabilities."""

    def __init__(self):
        self.in_speech = False
        self.silence_ms = 0.0
        self.speech_ms = 0.0
        self.buf = bytearray()

    def feed_frame(self, pcm_bytes, prob):
        """Returns 'end' when an utterance just ended, else None."""
        if prob > SPEECH_THRESH:
            self.in_speech = True
            self.silence_ms = 0.0
            self.speech_ms += 32
            self.buf.extend(pcm_bytes)
            return None
        if self.in_speech:
            self.silence_ms += 32
            self.buf.extend(pcm_bytes)  # keep trailing silence for ASR context
            if self.silence_ms >= END_OF_SPEECH_MS:
                self.in_speech = False
                self.silence_ms = 0.0
                dur = self.speech_ms
                self.speech_ms = 0.0
                if dur >= MIN_UTTERANCE_MS:
                    return "end"
                self.buf.clear()
        return None

    def take_audio(self):
        data = bytes(self.buf)
        self.buf.clear()
        return data

    def is_speaking(self):
        return self.in_speech


async def run_pipeline(ws, pcm_bytes, state):
    """Full turn: ASR -> LLM stream -> TTS -> audio out. Cancellable for barge-in."""
    loop = asyncio.get_running_loop()
    try:
        t0 = time.monotonic()
        # --- ASR ---
        text, lang = await loop.run_in_executor(None, get_ears().transcribe, pcm_bytes)
        text = text.strip()
        if not text:
            log.info("empty transcription, skipping")
            return
        log.info("ASR [%.2fs] (%s): %s", time.monotonic() - t0, lang, text)
        await ws.send_text(json.dumps({"type": "user_text", "text": text}))

        # --- LLM streaming, sentences to TTS as early as possible ---
        from tutor.brain import SentenceStreamer

        brain = get_brain()
        mouth = get_mouth()
        streamer = SentenceStreamer()
        reply_parts = []
        first_audio_at = [None]

        def gen_sentences(q):
            try:
                for chunk in brain.stream_reply(text):
                    for sent in streamer.feed(chunk):
                        loop.call_soon_threadsafe(q.put_nowait, sent)
                for sent in streamer.flush():
                    loop.call_soon_threadsafe(q.put_nowait, sent)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        q = asyncio.Queue()
        gen_thread = loop.run_in_executor(None, gen_sentences, q)

        await ws.send_text(json.dumps({"type": "reply_start"}))
        t_llm = time.monotonic()

        while True:
            sent = await q.get()
            if sent is None:
                break
            reply_parts.append(sent)
            log.info("TTS sentence: %s", sent)
            audio = await loop.run_in_executor(None, mouth.synthesize, sent)
            if first_audio_at[0] is None:
                first_audio_at[0] = time.monotonic()
                log.info("latency: utterance->first audio %.2fs", first_audio_at[0] - t0)
            # stream audio in ~100ms chunks (24kHz PCM16 mono: 4800 bytes per 100ms)
            chunk = 4800
            for i in range(0, len(audio), chunk):
                if state["interrupted"]:
                    return
                await ws.send_bytes(audio[i:i + chunk])
                # pace slightly faster than realtime to build a small jitter buffer client-side
                await asyncio.sleep(0.02)

        full_reply = " ".join(reply_parts)
        log.info("LLM total [%.2fs]: %s", time.monotonic() - t_llm, full_reply)
        await ws.send_text(json.dumps({"type": "reply_end", "text": full_reply}))
    except asyncio.CancelledError:
        log.info("pipeline cancelled (barge-in)")
        raise
    except Exception:
        log.exception("pipeline error")
        try:
            await ws.send_text(json.dumps({"type": "error", "text": "server error"}))
        except Exception:
            pass


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    log.info("client connected")
    vad = get_vad()
    det = UtteranceDetector()
    pending = bytearray()  # bytes not yet forming a full 512-sample window
    state = {"interrupted": False, "speaking": False}
    pipeline_task = None

    async def cancel_pipeline():
        nonlocal pipeline_task
        if pipeline_task and not pipeline_task.done():
            state["interrupted"] = True
            pipeline_task.cancel()
            try:
                await pipeline_task
            except (asyncio.CancelledError, Exception):
                pass
            try:
                await ws.send_text(json.dumps({"type": "interrupt"}))
            except Exception:
                pass
        pipeline_task = None

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "reset":
                    get_brain().reset()
                    await cancel_pipeline()
                    state["interrupted"] = False
                continue
            raw = msg.get("bytes")
            if not raw:
                continue
            pending.extend(raw)

            while len(pending) >= VAD_WINDOW * 2:  # 16-bit samples -> 2 bytes
                frame = bytes(pending[: VAD_WINDOW * 2])
                del pending[: VAD_WINDOW * 2]
                audio = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
                prob = float(vad(torch.from_numpy(audio), SAMPLE_RATE_IN).item())

                # barge-in: user speaks while pipeline is producing audio
                if prob > SPEECH_THRESH and pipeline_task and not pipeline_task.done():
                    log.info("barge-in detected")
                    await cancel_pipeline()
                    det = UtteranceDetector()  # fresh utterance starts now
                    det.in_speech = True
                    det.buf.extend(frame)
                    continue

                event = det.feed_frame(frame, prob)
                if event == "end":
                    pcm = det.take_audio()
                    if pipeline_task is None or pipeline_task.done():
                        state["interrupted"] = False
                        pipeline_task = asyncio.create_task(run_pipeline(ws, pcm, state))
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("ws error")
    finally:
        await cancel_pipeline()
        log.info("client disconnected")


@app.get("/")
async def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/health")
async def health():
    return {"ok": True}


def main():
    # warm up models before serving
    get_vad()
    get_ears()
    get_mouth()
    get_brain()
    log.info("all models loaded, serving on http://127.0.0.1:8765")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")


if __name__ == "__main__":
    main()
