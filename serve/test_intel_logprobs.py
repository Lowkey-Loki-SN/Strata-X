"""The Intel (SYCL) server's logprobs (sycl/serve/server_intel.py's install_logprobs).

Since the role-only chunk goes out right before the first data chunk (upstream #2391's port), the first tokens' LP lines
are already queued when it is yielded.  They belong to the data chunk that follows: on the role chunk, whose delta has an
empty "content", a thinking token's logprobs were listed under "content" and missing from "reasoning_content".

The wrapper's sampling_keys takes serve/server.py's arguments as they are: the GEN line is built with
sampling_keys(sampling, full_vocab) since 2026-10-19, and the one-argument wrapper failed every generation request with a
TypeError.

    python -m unittest serve.test_intel_logprobs
"""
import collections
import importlib.util
import queue
import sys
import threading
import unittest
from pathlib import Path

import serve.server as S
from serve.frontend import Event

ROOT = Path(__file__).resolve().parents[1]
MISSING = object()


def load_intel():
    """sycl/serve/server_intel.py as a module: it installs nothing on import; the folders it puts on sys.path are taken
    off again (its own imports are done by then)."""
    path = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location("server_intel_under_test",
                                                      ROOT / "sycl" / "serve" / "server_intel.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = path


class FakeEngine:
    def __init__(self):
        self.lp_lines = collections.deque()


class FakeSvc:
    """Service.run's shape; ("lp", token, line) items are the reader thread queueing a token's LP line, which it does
    before the event made of that token is yielded."""

    def __init__(self, script):
        self.engine, self.tok, self.stop_ids, self.script = FakeEngine(), S.ByteTokenizer(), {0}, script

    def model_for(self, req):
        return "m"

    def run(self, ids, thinking, tools, max_new, req, cancel, force=None):
        for item in self.script:
            if item[0] == "lp":
                self.engine.lp_lines.append(item[1:])
            else:
                yield item


DONE = ("done", {"finish": "stop", "completion_tokens": 2, "prompt_tokens": 3})
THINK_THEN_ANSWER = [("ping", None), ("lp", 97, "LP -0.25 97:-0.25"), ("event", Event("reasoning", "a")),
                     ("lp", 98, "LP -0.5 98:-0.5"), ("event", Event("content", "b")), DONE]


class Installed(unittest.TestCase):
    """install_logprobs() for each test, and serve.server's patched names put back after it."""

    def setUp(self):
        saved = {name: getattr(S, name) for name in ("openai_chunks", "openai_collect")}
        saved_eng = {name: vars(S.StrataEngine).get(name, MISSING) for name in ("_pump", "sampling_keys", "generate")}
        self.saved_eng = saved_eng

        def restore():                                   # install_logprobs() patches serve.server for the process
            for name, value in saved.items():
                setattr(S, name, value)
            for name, value in saved_eng.items():
                if value is MISSING:
                    if name in vars(S.StrataEngine):
                        delattr(S.StrataEngine, name)
                else:
                    setattr(S.StrataEngine, name, value)
        self.addCleanup(restore)
        load_intel().install_logprobs()


class LogprobsBesideTheRoleChunk(Installed):
    def chunks(self, script):
        return S.openai_chunks(FakeSvc(script), {"logprobs": True}, [1, 2, 3], True, None, 16, None)

    def test_a_thinking_token_is_listed_under_reasoning_content(self):
        out = S.openai_collect(self.chunks(THINK_THEN_ANSWER))
        lp = out["choices"][0]["logprobs"]
        self.assertEqual([e["token"] for e in lp["reasoning_content"]], ["a"])
        self.assertEqual([e["token"] for e in lp["content"]], ["b"])

    def test_the_streamed_role_chunk_carries_none(self):
        data = [c for c in self.chunks(THINK_THEN_ANSWER) if c is not None]
        self.assertIn("role", data[0]["choices"][0]["delta"])
        self.assertNotIn("logprobs", data[0]["choices"][0])
        self.assertEqual([e["token"] for e in data[1]["choices"][0]["logprobs"]["reasoning_content"]], ["a"])
        self.assertEqual([e["token"] for e in data[2]["choices"][0]["logprobs"]["content"]], ["b"])

    def test_an_empty_answer_gives_them_to_the_finish_chunk(self):
        data = [c for c in self.chunks([("ping", None), ("lp", 97, "LP -0.25 97:-0.25"), DONE]) if c is not None]
        self.assertEqual(len(data), 2)
        self.assertNotIn("logprobs", data[0]["choices"][0])
        self.assertEqual([e["token"] for e in data[1]["choices"][0]["logprobs"]["content"]], ["a"])

    def test_without_logprobs_nothing_changes(self):
        svc = FakeSvc(THINK_THEN_ANSWER)
        data = [c for c in S.openai_chunks(svc, {}, [1, 2, 3], True, None, 16, None) if c is not None]
        self.assertTrue(all("logprobs" not in c["choices"][0] for c in data))


class GenProc:
    """The engine process for one request: takes the GEN line, answers one token and DONE."""

    def __init__(self, eng):
        self.eng, self.stdin, self.sent = eng, self, []

    def write(self, line):
        self.sent.append(line)
        if line.startswith(("GEN ", "GENI ")):
            self.eng.lines.put("T 97\n")
            self.eng.lines.put("DONE 1 3 1.0 1.0 stop\n")

    def flush(self):
        pass

    def poll(self):
        return None


class GenLine(Installed):
    def test_the_gen_line_keys_take_the_engine_s_arguments(self):
        # serve/server.py builds the GEN line with self.sampling_keys(sampling, self.full_vocab) since 2026-10-19
        # (DeepSeek-V4.1's whole-vocabulary sampling); the wrapper took one argument, so every generation request
        # raised TypeError
        original = self.saved_eng["sampling_keys"].__func__
        eng = S.StrataEngine.__new__(S.StrataEngine)     # the method as the engine's own calls reach it
        for sampling in ({}, {"temperature": 0.6, "top_k": 0}):
            for full_vocab in (False, True):
                with self.subTest(sampling=sampling, full_vocab=full_vocab):
                    self.assertEqual(eng.sampling_keys(sampling, full_vocab), original(sampling, full_vocab))
        self.assertEqual(eng.sampling_keys({"logprobs": True, "top_logprobs": 3}, False),
                         original({"logprobs": True, "top_logprobs": 3}, False) + " logprobs=3")

    def test_a_request_writes_the_logprobs_key_on_its_gen_line(self):
        # through StrataEngine.generate itself, so a GEN line built some other way one day cannot leave the wrapper
        # uncalled unnoticed (as the TypeError above went unnoticed: --engine mock builds no GEN line)
        original = self.saved_eng["sampling_keys"].__func__
        for sampling, suffix in (({"logprobs": True, "top_logprobs": 3}, " logprobs=3"), ({"temperature": 0.6}, "")):
            with self.subTest(sampling=sampling):
                eng = S.StrataEngine("strata", [], lazy=True)
                eng.lines, eng.ended = queue.Queue(), False
                eng.proc = GenProc(eng)
                self.assertEqual(list(eng.generate([1, 2, 3], 4, dict(sampling), threading.Event())), [97])
                gen = [x for x in eng.proc.sent if x.startswith("GEN ")]
                self.assertEqual(gen, [f"GEN 4{original(sampling, eng.full_vocab)}{suffix} 1,2,3\n"])


if __name__ == "__main__":
    unittest.main()
