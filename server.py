"""Offline English tutor voice service.

Pipeline: browser mic -> PCM16/16kHz over WebSocket -> silero VAD ->
faster-whisper ASR -> Qwen3-4B (MLX) streaming -> kokoro TTS per sentence ->
PCM16/24kHz audio chunks back to browser. Supports barge-in, named sessions,
prompt-file-driven summaries and review mode.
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
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("tutor")

SAMPLE_RATE_IN = 16000
VAD_WINDOW = 512  # samples per silero frame at 16kHz (32ms)
SPEECH_THRESH = 0.5
END_OF_SPEECH_MS = 700
MIN_UTTERANCE_MS = 300

app = FastAPI()

# ---- lazy singletons ----
_brain = None
_ears = None
_mouth = None


def new_vad():
    """Silero's recurrent state belongs to one socket, not the process."""
    from silero_vad import load_silero_vad
    return load_silero_vad(onnx=False)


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


# ================= session REST API =================

from tutor import sessions as store
from tutor import summarize as summ


class NewSession(BaseModel):
    name: str | None = None


class Rename(BaseModel):
    name: str


class SummaryReq(BaseModel):
    prompt_name: str


@app.get("/api/sessions")
def api_list_sessions():
    return store.list_sessions()


@app.post("/api/sessions")
def api_create_session(body: NewSession):
    sess = store.create_session(body.name)
    return {"id": sess["id"], "name": sess["name"]}


@app.get("/api/sessions/{sid}")
def api_get_session(sid: str):
    sess = store.load_session(sid)
    if not sess:
        return {"error": "not found"}, 404
    return sess


@app.delete("/api/sessions/{sid}")
def api_delete_session(sid: str):
    return {"ok": store.delete_session(sid)}


@app.post("/api/sessions/{sid}/rename")
def api_rename_session(sid: str, body: Rename):
    sess = store.rename_session(sid, body.name)
    return {"ok": bool(sess)}


@app.get("/api/prompts")
def api_list_prompts():
    return summ.list_prompts()


@app.post("/api/sessions/{sid}/summary")
async def api_make_summary(sid: str, body: SummaryReq):
    sess = store.load_session(sid)
    if not sess:
        return {"error": "session not found"}
    transcript = store.transcript_of(sess, max_messages=60)
    if not transcript.strip():
        return {"error": "会话还没有内容，先聊几句吧"}
    loop = asyncio.get_running_loop()
    try:
        text = await loop.run_in_executor(
            None, summ.summarize, get_brain(), transcript, body.prompt_name
        )
    except FileNotFoundError as e:
        return {"error": str(e)}
    store.append_summary(sid, body.prompt_name, text)
    return {"prompt_name": body.prompt_name, "text": text}


# ================= voice pipeline =================

class UtteranceDetector:
    def __init__(self):
        self.in_speech = False
        self.silence_ms = 0.0
        self.speech_ms = 0.0
        self.buf = bytearray()

    def feed_frame(self, pcm_bytes, prob):
        if prob > SPEECH_THRESH:
            self.in_speech = True
            self.silence_ms = 0.0
            self.speech_ms += 32
            self.buf.extend(pcm_bytes)
            return None
        if self.in_speech:
            self.silence_ms += 32
            self.buf.extend(pcm_bytes)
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


def past_summaries_text(session_id):
    """Collect summaries from ALL sessions except the current one (and current too)."""
    parts = []
    for meta in store.list_sessions():
        sess = store.load_session(meta["id"])
        if not sess:
            continue
        for s in sess.get("summaries", [])[-2:]:
            parts.append(f"[{sess['name']} · {s['prompt_name']}]\n{s['text']}")
    return "\n\n".join(parts[-4:]) if parts else None


async def run_pipeline(ws, pcm_bytes, state):
    loop = asyncio.get_running_loop()
    sid = state.get("session_id")
    try:
        t0 = time.monotonic()
        text, lang = await loop.run_in_executor(None, get_ears().transcribe, pcm_bytes)
        text = text.strip()
        if not text:
            log.info("empty transcription, skipping")
            return
        log.info("ASR [%.2fs] (%s): %s", time.monotonic() - t0, lang, text)
        await ws.send_text(json.dumps({"type": "user_text", "text": text}))

        from tutor.brain import SentenceStreamer

        brain = get_brain()
        mouth = get_mouth()
        streamer = SentenceStreamer()
        reply_parts = []
        first_audio_at = [None]
        mode = state.get("mode", "chat")
        past = past_summaries_text(sid) if mode == "review" else None

        def gen_sentences(q):
            try:
                for chunk in brain.stream_reply(sid or "default", text, mode=mode, past_summaries=past):
                    for sent in streamer.feed(chunk):
                        loop.call_soon_threadsafe(q.put_nowait, sent)
                for sent in streamer.flush():
                    loop.call_soon_threadsafe(q.put_nowait, sent)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        q = asyncio.Queue()
        loop.run_in_executor(None, gen_sentences, q)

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
            chunk = 4800
            for i in range(0, len(audio), chunk):
                if state["interrupted"]:
                    return
                await ws.send_bytes(audio[i:i + chunk])
                await asyncio.sleep(0.02)

        full_reply = " ".join(reply_parts)
        log.info("LLM total [%.2fs]: %s", time.monotonic() - t_llm, full_reply)
        await ws.send_text(json.dumps({"type": "reply_end", "text": full_reply}))

        # persist turn to session
        if sid:
            store.append_message(sid, "user", text)
            store.append_message(sid, "assistant", full_reply)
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
    vad = None
    capture_active = True  # Legacy clients send PCM without capture controls.
    det = UtteranceDetector()
    pending = bytearray()
    state = {"interrupted": False, "session_id": None, "mode": "chat"}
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
                t = data.get("type")
                if t == "bind":
                    # client binds this connection to a session + mode
                    state["session_id"] = data.get("session_id")
                    state["mode"] = data.get("mode", "chat")
                    log.info("bound to session %s mode %s", state["session_id"], state["mode"])
                elif t == "capture_end":
                    # Drop only unfinished microphone input, not the lesson or
                    # an already accepted turn that is still generating.
                    capture_active = False
                    pending.clear()
                    det = UtteranceDetector()
                    if vad is not None:
                        vad.reset_states()
                elif t == "capture_start":
                    capture_active = True
                elif t == "reset":
                    if state["session_id"]:
                        get_brain().reset(state["session_id"])
                    await cancel_pipeline()
                    state["interrupted"] = False
                continue
            raw = msg.get("bytes")
            if not capture_active or not raw:
                continue
            pending.extend(raw)

            while len(pending) >= VAD_WINDOW * 2:
                frame = bytes(pending[: VAD_WINDOW * 2])
                del pending[: VAD_WINDOW * 2]
                audio = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
                if vad is None:
                    vad = new_vad()
                prob = float(vad(torch.from_numpy(audio), SAMPLE_RATE_IN).item())

                if prob > SPEECH_THRESH and pipeline_task and not pipeline_task.done():
                    log.info("barge-in detected")
                    await cancel_pipeline()
                    det = UtteranceDetector()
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
    get_ears()
    get_mouth()
    get_brain()
    log.info("speech and language models ready (VAD loads per connection on first frame), serving on http://127.0.0.1:8765")
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")


if __name__ == "__main__":
    main()
