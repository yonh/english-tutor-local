"""Test barge-in and Chinese code-switching.

Usage: .venv/bin/python test_bargein.py  (server must be running)
"""

import asyncio
import json
import sys
import time

import websockets

from test_e2e import synth_user_speech, stream_utterance, WS


async def main():
    failures = []

    async with websockets.connect(WS, max_size=None) as ws:
        # --- turn 1: normal utterance, then interrupt mid-reply ---
        print("== barge-in test ==")
        u1 = synth_user_speech("Emma, tell me a long story about your weekend please, with many details.")
        await stream_utterance(ws, u1)

        # collect until audio starts flowing
        audio_started = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < 25:
            msg = await asyncio.wait_for(ws.recv(), timeout=25)
            if isinstance(msg, bytes):
                audio_started = time.monotonic()
                break
        if not audio_started:
            failures.append("barge-in: reply audio never started")
            print("FAIL: no audio started")
        else:
            print(f"reply audio started at +{audio_started - t0:.1f}s, waiting 1s then interrupting...")
            await asyncio.sleep(1.0)
            # user starts talking again — should trigger interrupt
            u2 = synth_user_speech("Stop stop stop. Actually, let us talk about something else.")
            interrupted = False
            send_task = asyncio.create_task(stream_utterance(ws, u2))
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline and not interrupted:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=deadline - time.monotonic())
                except asyncio.TimeoutError:
                    break
                if isinstance(msg, str):
                    m = json.loads(msg)
                    if m["type"] == "interrupt":
                        interrupted = True
            await send_task
            print("interrupt received:", interrupted)
            if not interrupted:
                failures.append("barge-in: no interrupt message")

            # after interrupt, a new reply for u2 should eventually arrive
            got_new_reply = False
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=deadline - time.monotonic())
                except asyncio.TimeoutError:
                    break
                if isinstance(msg, str):
                    m = json.loads(msg)
                    if m["type"] == "reply_end":
                        print("new reply after barge-in:", m["text"][:100])
                        got_new_reply = True
                        break
            if not got_new_reply:
                failures.append("barge-in: no new reply after interruption")

    # --- Chinese code-switching ---
    print("\n== chinese mixing test (ASR + brain, no TTS for chinese) ==")
    # whisper may transcribe chinese; we test brain handling directly
    from tutor.brain import TutorBrain
    brain = TutorBrain()
    out = ""
    for c in brain.stream_reply("Emma，'加油' 用英语怎么说？"):
        out += c
    print("reply to chinese question:", out)
    if not out.strip():
        failures.append("chinese: empty reply")
    if any("\u4e00" <= ch <= "\u9fff" for ch in out):
        failures.append("chinese: reply contains Chinese (should be English)")

    print()
    if failures:
        print("FAILURES:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("BARGE-IN + CHINESE CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
