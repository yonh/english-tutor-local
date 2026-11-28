"""Test sessions, summaries and review mode.

Usage: .venv/bin/python test_sessions.py  (server must be running)
"""

import asyncio
import json
import sys
import time
import urllib.request

import websockets

from test_e2e import synth_user_speech, stream_utterance, collect_turn, WS

BASE = "http://127.0.0.1:8765"


def api(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


async def main():
    failures = []

    # ---- API: prompts ----
    print("== prompts api ==")
    prompts = api("GET", "/api/prompts")
    names = [p["name"] for p in prompts]
    print("prompt templates:", names)
    if "纠错总结" not in names or "生词本" not in names or "对话回顾" not in names:
        failures.append(f"missing builtin prompts: {names}")

    # ---- API: create session ----
    print("\n== create named session ==")
    sess = api("POST", "/api/sessions", {"name": "测试会话-食物"})
    sid = sess["id"]
    print("created:", sess)
    if sess["name"] != "测试会话-食物":
        failures.append("session name not applied")

    # ---- voice turn bound to session ----
    print("\n== voice turn in session ==")
    u1 = synth_user_speech("I very like hotpot because it is delicous.")
    async with websockets.connect(WS, max_size=None) as ws:
        await ws.send(json.dumps({"type": "bind", "session_id": sid, "mode": "chat"}))
        send = asyncio.create_task(stream_utterance(ws, u1))
        collect = asyncio.create_task(collect_turn(ws, timeout=40))
        await send
        r = await collect
    print("user:", r["user_text"])
    print("reply:", (r["reply_text"] or "")[:120])
    if not r["reply_text"]:
        failures.append("no reply in session turn")

    # ---- persistence ----
    print("\n== session persistence ==")
    loaded = api("GET", f"/api/sessions/{sid}")
    print(f"persisted messages: {len(loaded['messages'])}")
    if len(loaded["messages"]) < 2:
        failures.append("turn not persisted to session")

    # ---- summary generation ----
    print("\n== summary generation (纠错总结) ==")
    t0 = time.time()
    res = api("POST", f"/api/sessions/{sid}/summary", {"prompt_name": "纠错总结"})
    print(f"[{time.time()-t0:.1f}s]")
    if "error" in res:
        failures.append("summary error: " + res["error"])
    else:
        print(res["text"][:400])
        low = res["text"].lower()
        if "delicious" not in low:
            failures.append("summary did not catch the 'delicous' spelling error")

    # ---- custom prompt template without code change ----
    print("\n== custom prompt file ==")
    import os
    custom = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts", "测试角度.md")
    with open(custom, "w", encoding="utf-8") as f:
        f.write("# 测试角度\n\n请用一句话中文概括这段对话的主题，不要输出别的。\n\n对话记录：\n{transcript}\n")
    try:
        prompts2 = api("GET", "/api/prompts")
        if "测试角度" not in [p["name"] for p in prompts2]:
            failures.append("custom prompt file not picked up")
        else:
            res2 = api("POST", f"/api/sessions/{sid}/summary", {"prompt_name": "测试角度"})
            print("custom summary:", res2.get("text", res2.get("error", "?"))[:150])
            if "error" in res2:
                failures.append("custom summary error")
    finally:
        os.remove(custom)

    # ---- review mode ----
    print("\n== review mode ==")
    u2 = synth_user_speech("Hi Emma, I am ready for review.")
    async with websockets.connect(WS, max_size=None) as ws:
        await ws.send(json.dumps({"type": "bind", "session_id": sid, "mode": "review"}))
        send = asyncio.create_task(stream_utterance(ws, u2))
        collect = asyncio.create_task(collect_turn(ws, timeout=45))
        await send
        r3 = await collect
    print("review reply:", (r3["reply_text"] or "")[:200])
    if not r3["reply_text"]:
        failures.append("no reply in review mode")

    # ---- cleanup ----
    api("DELETE", f"/api/sessions/{sid}")
    left = [s for s in api("GET", "/api/sessions") if s["id"] == sid]
    if left:
        failures.append("session delete failed")

    print()
    if failures:
        print("FAILURES:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("SESSIONS + SUMMARY + REVIEW CHECKS PASSED")


if __name__ == "__main__":
    asyncio.run(main())
