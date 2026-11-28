"""Generic prompt-file-driven summarization engine.

Drop a .md file into prompts/ to add a new summary angle — no code changes.
Template variables: {transcript} (the conversation), {date}.
"""

import os
import time

PROMPTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")


def list_prompts():
    """Available summary templates: [{name, title, preview}]."""
    out = []
    if not os.path.isdir(PROMPTS_DIR):
        return out
    for fn in sorted(os.listdir(PROMPTS_DIR)):
        if not fn.endswith(".md"):
            continue
        path = os.path.join(PROMPTS_DIR, fn)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        first_line = content.strip().splitlines()[0].lstrip("# ").strip() if content.strip() else fn
        out.append({
            "name": fn[:-3],
            "title": first_line[:40],
            "preview": content.strip()[:120],
        })
    return out


def render_prompt(name, transcript):
    path = os.path.join(PROMPTS_DIR, name + ".md")
    if not os.path.exists(path):
        raise FileNotFoundError(f"prompt template not found: {name}")
    with open(path, encoding="utf-8") as f:
        tpl = f.read()
    return tpl.replace("{transcript}", transcript).replace(
        "{date}", time.strftime("%Y-%m-%d", time.localtime())
    )


def summarize(brain, transcript, prompt_name, max_tokens=600):
    """Run a one-off summarization with the LLM (no conversation history pollution)."""
    prompt_text = render_prompt(prompt_name, transcript)
    return brain.oneshot(prompt_text, max_tokens=max_tokens)
