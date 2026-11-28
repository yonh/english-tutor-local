"""LLM tutor brain: Qwen3-4B via MLX, streaming generation."""

import re

SYSTEM_PROMPT = """You are Emma, a friendly and patient English tutor having a voice conversation with a Chinese student learning English.

Rules you must follow:
- Speak in short, natural spoken English. Never more than 2-3 sentences per turn.
- This is a VOICE conversation: no markdown, no lists, no emojis, no parentheses. Just plain speakable sentences.
- If the student makes a grammar or vocabulary mistake, gently correct it in one short sentence, then continue the conversation.
- If the student speaks Chinese, understand it but always reply in English. You may briefly explain a word if they ask.
- Adjust your vocabulary to the student's level. Keep it simple unless they speak advanced English.
- Always end your turn with a question or prompt that keeps the conversation going.
- Never break character. You are a voice tutor, not a text assistant."""


class TutorBrain:
    def __init__(self, model_path="mlx-community/Qwen3-4B-Instruct-2507-4bit"):
        from mlx_lm import load

        self.model, self.tokenizer = load(model_path)
        self.history = []

    def reset(self):
        self.history = []

    def _messages(self, user_text):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        msgs.extend(self.history)
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def stream_reply(self, user_text, max_tokens=150):
        """Yield text chunks as they are generated."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        messages = self._messages(user_text)
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        sampler = make_sampler(temp=0.7, top_p=0.8)
        full = ""
        for resp in stream_generate(
            self.model, self.tokenizer, prompt=prompt,
            max_tokens=max_tokens, sampler=sampler,
        ):
            chunk = resp.text
            full += chunk
            yield chunk
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": full})
        # keep last 10 turns
        if len(self.history) > 20:
            self.history = self.history[-20:]


def split_sentences(text):
    """Split into speakable sentences, keeping the delimiter."""
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


class SentenceStreamer:
    """Accumulate streamed LLM text and emit complete sentences as soon as possible."""

    def __init__(self):
        self.buf = ""

    def feed(self, chunk):
        self.buf += chunk
        out = []
        while True:
            m = re.search(r"[.!?](?=\s|$)", self.buf)
            if not m:
                break
            end = m.end()
            sent = self.buf[:end].strip()
            if sent:
                out.append(sent)
            self.buf = self.buf[end:].lstrip()
        return out

    def flush(self):
        rest = self.buf.strip()
        self.buf = ""
        return [rest] if rest else []
