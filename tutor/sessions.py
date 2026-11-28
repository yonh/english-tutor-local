"""Session storage: named conversations persisted as JSON files."""

import json
import os
import time
import uuid

SESSIONS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sessions")


def _path(session_id):
    safe = "".join(c for c in session_id if c.isalnum() or c in "-_")
    return os.path.join(SESSIONS_DIR, safe + ".json")


def create_session(name=None):
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    sid = uuid.uuid4().hex[:12]
    now = time.time()
    sess = {
        "id": sid,
        "name": name or time.strftime("对话 %m-%d %H:%M", time.localtime(now)),
        "created_at": now,
        "updated_at": now,
        "messages": [],   # [{"role": "user"|"assistant", "text": str, "ts": float}]
        "summaries": [],  # [{"prompt_name": str, "text": str, "ts": float}]
    }
    save_session(sess)
    return sess


def save_session(sess):
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    sess["updated_at"] = time.time()
    with open(_path(sess["id"]), "w", encoding="utf-8") as f:
        json.dump(sess, f, ensure_ascii=False, indent=1)


def load_session(session_id):
    p = _path(session_id)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def list_sessions():
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    out = []
    for fn in os.listdir(SESSIONS_DIR):
        if not fn.endswith(".json"):
            continue
        try:
            with open(os.path.join(SESSIONS_DIR, fn), encoding="utf-8") as f:
                s = json.load(f)
            out.append({
                "id": s["id"], "name": s["name"],
                "created_at": s["created_at"], "updated_at": s["updated_at"],
                "message_count": len(s.get("messages", [])),
                "summary_count": len(s.get("summaries", [])),
            })
        except Exception:
            continue
    out.sort(key=lambda x: x["updated_at"], reverse=True)
    return out


def delete_session(session_id):
    p = _path(session_id)
    if os.path.exists(p):
        os.remove(p)
        return True
    return False


def rename_session(session_id, name):
    sess = load_session(session_id)
    if not sess:
        return None
    sess["name"] = name
    save_session(sess)
    return sess


def append_message(session_id, role, text):
    sess = load_session(session_id)
    if not sess:
        return None
    sess["messages"].append({"role": role, "text": text, "ts": time.time()})
    save_session(sess)
    return sess


def append_summary(session_id, prompt_name, text):
    sess = load_session(session_id)
    if not sess:
        return None
    sess["summaries"].append({"prompt_name": prompt_name, "text": text, "ts": time.time()})
    save_session(sess)
    return sess


def transcript_of(sess, max_messages=None):
    msgs = sess.get("messages", [])
    if max_messages:
        msgs = msgs[-max_messages:]
    lines = []
    for m in msgs:
        who = "Student" if m["role"] == "user" else "Emma"
        lines.append(f"{who}: {m['text']}")
    return "\n".join(lines)
