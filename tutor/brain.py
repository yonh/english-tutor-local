"""LLM tutor brain: Qwen3-4B via MLX, streaming generation, per-session history."""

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

REVIEW_PROMPT = """You are Emma, a friendly and patient English tutor having a voice conversation with a Chinese student learning English. This is a REVIEW session: your job is to help the student review and consolidate what they learned in past conversations.

Here are summaries of the student's past sessions:
{past_summaries}

Rules you must follow:
- Speak in short, natural spoken English. Never more than 2-3 sentences per turn.
- This is a VOICE conversation: no markdown, no lists, no emojis, no parentheses.
- Start by briefly greeting and telling the student what you will review today.
- Quiz the student on their past mistakes and vocabulary from the summaries: ask them to say sentences using the correct forms, ask what words mean, get them to re-express ideas they struggled with.
- When they get something right, praise briefly and move to the next item. When wrong, correct gently and ask them to repeat the correct version.
- Cover 2-4 review items in depth rather than rushing through many.
- Always end your turn with a question or prompt.
- Never break character."""


class TutorBrain:
    def __init__(self, model_path="mlx-community/Qwen3-4B-Instruct-2507-4bit"):
        from mlx_lm import load

        self.model, self.tokenizer = load(model_path)
        self.histories = {}  # session_id -> messages list

    def reset(self, session_id):
        self.histories.pop(session_id, None)

    def _system_prompt(self, mode, past_summaries=None):
        if mode == "review":
            return REVIEW_PROMPT.replace(
                "{past_summaries}", past_summaries or "(no past summaries available)"
            )
        return SYSTEM_PROMPT

    def _build_prompt(self, session_id, user_text, mode="chat", past_summaries=None):
        history = self.histories.get(session_id, [])
        msgs = [{"role": "system", "content": self._system_prompt(mode, past_summaries)}]
        msgs.extend(history)
        msgs.append({"role": "user", "content": user_text})
        return self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )

    def stream_reply(self, session_id, user_text, mode="chat", past_summaries=None, max_tokens=150):
        """Yield text chunks as they are generated."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self._build_prompt(session_id, user_text, mode, past_summaries)
        sampler = make_sampler(temp=0.7, top_p=0.8)
        full = ""
        for resp in stream_generate(
            self.model, self.tokenizer, prompt=prompt,
            max_tokens=max_tokens, sampler=sampler,
        ):
            full += resp.text
            yield resp.text
        history = self.histories.setdefault(session_id, [])
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": full})
        if len(history) > 20:
            del history[:-20]

    def oneshot(self, prompt_text, max_tokens=600):
        """Single stateless completion (used for summaries). Returns full text."""
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        msgs = [{"role": "user", "content": prompt_text}]
        prompt = self.tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True
        )
        sampler = make_sampler(temp=0.3, top_p=0.9)
        return generate(
            self.model, self.tokenizer, prompt=prompt,
            max_tokens=max_tokens, sampler=sampler, verbose=False,
        )


def split_sentences(text):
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
