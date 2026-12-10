"""Run the actual WebSocket handler with fake PCM, Silero and recognition."""
import ast
import asyncio
import json
import logging
from pathlib import Path
import unittest
from types import SimpleNamespace

SOURCE = Path(__file__).resolve().parents[1] / "server.py"


class Frame:
    def __init__(self, raw):
        self.raw = raw

    def astype(self, _):
        return self

    def __truediv__(self, _):
        return self


class SampleAPI:
    int16 = float32 = None

    @staticmethod
    def frombuffer(raw, dtype):
        return Frame(raw)

    @staticmethod
    def from_numpy(frame):
        return frame


class Socket:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.events = []

    async def accept(self):
        pass

    async def receive(self):
        await asyncio.sleep(0)
        return next(self.messages, {"type": "websocket.disconnect"})

    async def send_text(self, payload):
        self.events.append(json.loads(payload)["type"])


def control(kind, **fields):
    return {"text": json.dumps(dict(type=kind, **fields))}


def pcm(n, prob=90, marker=31, samples=512):
    return [{"bytes": bytes([prob, marker]) * samples} for _ in range(n)]


def pause():
    return [control("capture_end"), control("capture_start")]


def harness():
    models, turns = [], []

    class Model:
        def __init__(self):
            self.frames = []
            self.resets = 0

        def __call__(self, frame, rate):
            self.frames.append(frame.raw)
            return Probability(frame.raw[0] / 100)

        def reset_states(self):
            self.resets += 1

    class Probability(float):
        def item(self):
            return float(self)

    def new_vad():
        model = Model()
        models.append(model)
        return model

    async def pipeline(wire, data, state):
        turns.append((wire, data, state["session_id"], state["mode"]))
        await wire.send_text('{"type":"reply_end"}')

    tree = ast.parse(SOURCE.read_text())
    names = {"VAD_WINDOW", "SPEECH_THRESH", "END_OF_SPEECH_MS",
             "MIN_UTTERANCE_MS", "SAMPLE_RATE_IN"}
    nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in node.targets
        ):
            nodes.append(node)
        elif getattr(node, "name", None) in {"UtteranceDetector", "ws_endpoint"}:
            node.decorator_list = []
            nodes.append(node)
    scope = dict(asyncio=asyncio, json=json, log=logging.getLogger(__name__),
                 np=SampleAPI, torch=SampleAPI, new_vad=new_vad,
                 get_vad=new_vad,  # Baseline can run as a negative control.
                 WebSocket=Socket, WebSocketDisconnect=ConnectionError,
                 run_pipeline=pipeline)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), "exec"), scope)
    return scope["ws_endpoint"], models, turns


class Startup(unittest.TestCase):
    def test_main_starts_listener_without_warming_shared_vad(self):
        main = next(node for node in ast.parse(SOURCE.read_text()).body
                    if getattr(node, "name", None) == "main")
        seen, app = [], object()

        def run(instance, **options):
            self.assertIs(instance, app)
            seen.append(options)

        scope = dict(app=app, uvicorn=SimpleNamespace(run=run),
                     log=logging.getLogger(__name__),
                     get_ears=lambda: seen.append("asr"),
                     get_mouth=lambda: seen.append("tts"),
                     get_brain=lambda: seen.append("llm"))
        # Neither VAD factory is injected: any eager VAD call must fail here.
        exec(compile(ast.Module(body=[main], type_ignores=[]), str(SOURCE), "exec"), scope)
        scope["main"]()
        self.assertEqual(seen, ["asr", "tts", "llm", {
            "host": "127.0.0.1", "port": 8765, "log_level": "warning",
        }])


class CaptureBoundary(unittest.IsolatedAsyncioTestCase):
    async def test_partial_pcm_does_not_cross_capture(self):
        handle, models, _ = harness()
        fresh = pcm(1, marker=2, samples=128) + pcm(1, marker=3, samples=384)
        await handle(Socket(pcm(1, marker=1, samples=384) + pause() + fresh))
        self.assertEqual(models[0].frames, [b"".join(m["bytes"] for m in fresh)])

    async def test_short_fragments_are_not_combined(self):
        handle, models, turns = harness()
        await handle(Socket(pcm(5) + pause() + pcm(5) + pcm(22, prob=10)))
        self.assertEqual(turns, [])
        self.assertEqual(models[0].resets, 1)

    async def test_completed_turns_keep_the_bound_lesson_and_mode(self):
        handle, models, turns = harness()
        before = pcm(10, marker=1) + pcm(22, prob=10)
        after = pcm(10, marker=2) + pcm(22, prob=10)
        wire = Socket([control("bind", session_id="lesson-A", mode="review")]
                      + before + pcm(1, samples=384) + pause() + after)
        await handle(wire)
        self.assertEqual(turns, [(wire, b"".join(m["bytes"] for m in group),
                                  "lesson-A", "review") for group in (before, after)])
        self.assertEqual(wire.events, ["reply_end", "reply_end"])
        self.assertEqual(models[0].resets, 1)

    async def test_ignores_pcm_while_mic_off(self):
        handle, models, turns = harness()
        await handle(Socket([control("capture_end")] + pcm(32) + [control("capture_start")]))
        self.assertEqual(models, [])
        self.assertEqual(turns, [])

    async def test_sockets_have_independent_model_state(self):
        handle, models, _ = harness()
        await asyncio.gather(
            handle(Socket(pcm(1, marker=11) + [control("capture_end")])),
            handle(Socket(pcm(2, marker=22))),
        )
        observed = sorted((len(model.frames), model.frames[0][1], model.resets)
                          for model in models)
        self.assertEqual(observed, [(1, 11, 1), (2, 22, 0)])

    async def test_legacy_client_still_submits_turns(self):
        handle, _, turns = harness()
        await handle(Socket(pcm(10) + pcm(22, prob=10)))
        self.assertEqual(len(turns), 1)


if __name__ == "__main__":
    unittest.main()
