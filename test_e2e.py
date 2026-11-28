"""End-to-end test: simulate a user speaking (TTS-generated audio) over the real
WebSocket protocol and verify the full pipeline responds correctly.

Usage: .venv/bin/python test_e2e.py   (server must be running on 127.0.0.1:8765)
"""

import asyncio
import json
import sys
import time

import numpy as np
import websockets
from scipy.signal import resample_poly

WS = "ws://127.0.0.1:8765/ws"


def synth_user_speech(text):
    """Generate speech audio at 16kHz PCM16 using kokoro (24k -> 16k)."""
    from tutor.mouth import Mouth
    mouth = Mouth()
    audio24 = mouth.synthesize(text)
    pcm = np.frombuffer(audio24, dtype=np.int16)
    pcm16 = resample_poly(pcm, 2, 3).astype(np.int16)
    return pcm16.tobytes()


async def stream_utterance(ws, pcm_bytes, realtime=True):
    """Send audio in 32ms frames, optionally paced like real speech."""
    frame = 512 * 2
    for i in range(0, len(pcm_bytes), frame):
        await ws.send(pcm_bytes[i:i + frame])
        if realtime:
            await asyncio.sleep(0.032)
    # trailing silence so VAD closes the utterance (needs >= 700ms)
    silence = b"\x00\x00" * 512
    for _ in range(30):
        await ws.send(silence)
        if realtime:
            await asyncio.sleep(0.032)


async def collect_turn(ws, timeout=30):
    """Collect messages for one full tutor turn. Returns dict with results."""
    res = {"user_text": None, "reply_text": None, "audio_bytes": 0, "t_first_audio": None,
           "t_reply_end": None, "t_start": time.monotonic(), "interrupted": False}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            msg = await asyncio.wait_for(ws.recv(), timeout=max(0.1, deadline - time.monotonic()))
        except asyncio.TimeoutError:
            break
        if isinstance(msg, bytes):
            if res["t_first_audio"] is None:
                res["t_first_audio"] = time.monotonic() - res["t_start"]
            res["audio_bytes"] += len(msg)
        else:
            m = json.loads(msg)
            if m["type"] == "user_text":
                res["user_text"] = m["text"]
            elif m["type"] == "reply_end":
                res["reply_text"] = m["text"]
                res["t_reply_end"] = time.monotonic() - res["t_start"]
                break
            elif m["type"] == "interrupt":
                res["interrupted"] = True
    return res


async def main():
    failures = []

    print("== generating simulated user speech ==")
    u1 = synth_user_speech("Hi Emma, can we talk about my favorite food?")
    u2 = synth_user_speech("I very like hotpot because it is delicous.")
    print(f"utterance durations: {len(u1)/2/16000:.1f}s, {len(u2)/2/16000:.1f}s")

    async with websockets.connect(WS, max_size=None) as ws:
        # ---- Turn 1 ----
        print("\n== turn 1: normal conversation ==")
        t0 = time.monotonic()
        send = asyncio.create_task(stream_utterance(ws, u1))
        collect = asyncio.create_task(collect_turn(ws, timeout=40))
        await send
        r = await collect
        speech_dur = len(u1) / 2 / 16000
        print(f"user_text: {r['user_text']!r}")
        print(f"reply: {r['reply_text']!r}")
        print(f"audio: {r['audio_bytes']/2/24000:.1f}s, first-audio latency after speech-end: "
              f"{(r['t_first_audio'] or 0) - speech_dur - 0.96:.2f}s" if r["t_first_audio"] else "NO AUDIO")

        if not r["user_text"] or "emma" not in r["user_text"].lower():
            failures.append("turn1: ASR transcription wrong: %r" % r["user_text"])
        if not r["reply_text"]:
            failures.append("turn1: no reply")
        if r["audio_bytes"] < 24000:  # less than 0.5s audio
            failures.append("turn1: too little audio")

        # ---- Turn 2: error correction ----
        print("\n== turn 2: grammar mistake correction ==")
        send = asyncio.create_task(stream_utterance(ws, u2))
        collect = asyncio.create_task(collect_turn(ws, timeout=40))
        await send
        r2 = await collect
        print(f"user_text: {r2['user_text']!r}")
        print(f"reply: {r2['reply_text']!r}")
        if not r2["user_text"]:
            failures.append("turn2: no transcription")
        if not r2["reply_text"]:
            failures.append("turn2: no reply")

    print()
    if failures:
        print("FAILURES:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("ALL E2E CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
