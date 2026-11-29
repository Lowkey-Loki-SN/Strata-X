"""Smaller serve-side robustness fixes ported from upstream Strata (most tests fail on the server before them; a few guard
what stays - a client that left, a begun answer, a bad body, a 400):

  * upstream 3f6960f1 (#3443): ConvCacheLog.poll ran outside any lock - concurrent /metrics calls counted parks twice or
    raised on a negative read length;
  * upstream c330caf4 (#2496) / 0d922698 (#4792): an engine program that cannot be started answered no request at all
    (a bare OSError reads as a client that left), kept the start narrator talking and its log handle open; the failed
    start's cleanup used self.proc, which another thread's close() can clear;
  * upstream b3c63386 (decode half): one byte that is not UTF-8 on the engine's stdout ended the reader;
  * upstream e626616e4 (#4757): an exception the request handler does not expect is a 500 with its name, not a dropped
    connection; a client that left is still re-raised, a begun answer is not replaced, a bad body stays do_POST's.

    python -m unittest serve.test_serve_robustness
"""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import json
import urllib.error
import urllib.request

import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, ConvCacheLog, Service, StrataEngine, serve

ROOT = Path(__file__).resolve().parent.parent


class ConvCachePoll(unittest.TestCase):
    """A second poll that moved `pos` between the first one's size check and its read left a negative read length."""
    PARK = ("strata serve: conversation cache: parked 5000 tokens in 12.0 ms; parked=1 bytes=104857600 evictions=0 "
            "snapshot_bytes=104857600 reused_kv_bytes=0\n")

    def test_a_poll_that_overlaps_another_one_does_not_raise(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text(self.PARK, encoding="utf-8")
            c = ConvCacheLog()
            c.poll(str(log), 0)
            with open(log, "a", encoding="utf-8") as f:
                f.write(self.PARK)
            first_sized, first_may_go = threading.Event(), threading.Event()
            real_size = os.path.getsize
            calls = []

            def slow_first(path):
                size = real_size(path)
                if not calls and path == str(log):
                    calls.append(1)
                    first_sized.set()
                    first_may_go.wait(2.0)             # the first poll has its size; a second poll runs meanwhile
                return size
            errors = []

            def first():
                try:
                    c.poll(str(log), 0)
                except BaseException as e:             # noqa: BLE001
                    errors.append(e)
            with mock.patch("serve.server.os.path.getsize", slow_first):
                t = threading.Thread(target=first, daemon=True)
                t.start()
                self.assertTrue(first_sized.wait(5))
                with open(log, "a", encoding="utf-8") as f:
                    f.write(self.PARK * 2)
                second = threading.Thread(target=lambda: c.poll(str(log), 0), daemon=True)
                second.start()
                second.join(0.5)                       # (with the lock it waits for the first one)
                first_may_go.set()
                t.join(5)
                second.join(5)
            self.assertEqual(errors, [])
            self.assertEqual(c.poll(str(log), 0)["parks"], 4, "every parked line counted once")


class EngineStart(unittest.TestCase):
    def test_a_program_that_cannot_be_started_is_engine_died_and_gives_its_log_back(self):
        with tempfile.TemporaryDirectory() as d:
            log = str(Path(d) / "engine.log")
            eng = StrataEngine.__new__(StrataEngine)
            with mock.patch.object(server, "narrate_start", lambda *a, **k: None):
                with self.assertRaises(server.EngineDied) as cm:
                    eng.__init__(str(Path(d) / "no-such-engine"), [], log=log)
            self.assertIn("the engine could not be started", str(cm.exception))
            self.assertTrue(eng.log.closed, "the log handle goes back")

    def test_a_byte_that_is_not_utf8_does_not_end_the_reader(self):
        fake = ("import sys\n"
                "sys.stdout.buffer.write(b'INFO note=\\xff\\xfe\\n'); sys.stdout.flush()\n"
                "print('READY 4096 stop', flush=True)\n"
                "for line in sys.stdin:\n"
                "    if line.startswith('QUIT'):\n"
                "        break\n")
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "fake_strata.py"
            script.write_text(fake, encoding="utf-8")
            real = server.subprocess.Popen
            with mock.patch.object(server.subprocess, "Popen",
                                   lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                    mock.patch.object(server, "ENGINE_READY_S", 20.0):
                eng = StrataEngine("strata", [])
            try:
                self.assertEqual(eng.max_context, 4096, "READY was read after the stray byte")
            finally:
                eng.close()


    def test_restart_does_not_retry_a_program_that_cannot_start(self):
        # restart() caught the start's EngineDied, waited on a process that was never made (self.proc None: an
        # AttributeError that reached the client as a 400 "malformed request"), and tried again twice
        with tempfile.TemporaryDirectory() as d:
            eng = StrataEngine(str(Path(d) / "no-such-engine"), [], lazy=True)
            tries = []
            real_init = StrataEngine.__init__

            def counted(self_, *a, **k):
                tries.append(1)
                return real_init(self_, *a, **k)
            with mock.patch.object(StrataEngine, "__init__", counted), mock.patch.object(StrataEngine, "RESTART_RETRY_S", 0):
                with self.assertRaises(server.EngineDied) as cm:
                    eng.restart()
            self.assertIn("could not be started", str(cm.exception))
            self.assertEqual(len(tries), 1, "not tried again")


class UnstartableOverHttp(unittest.TestCase):
    """A request, and POST /load, against an engine whose program cannot be started: a 503 with the reason."""

    def test_a_request_and_a_load_get_a_503_with_the_reason(self):
        with tempfile.TemporaryDirectory() as d:
            eng = StrataEngine(str(Path(d) / "no-such-engine"), [], lazy=True)
            tok = ByteTokenizer()
            svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                for path, body in (("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                              "max_tokens": 4}), ("/load", {})):
                    with self.subTest(path):
                        req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                                     headers={"Content-Type": "application/json"})
                        with self.assertRaises(urllib.error.HTTPError) as cm:
                            urllib.request.urlopen(req, timeout=30)
                        self.assertEqual(cm.exception.code, 503)
                        self.assertIn("could not be started", cm.exception.read().decode())
            finally:
                httpd.shutdown()
                httpd.server_close()


def handler(raise_this, answer_started=False):
    svc = SimpleNamespace(begin_request=lambda path, req: None, drop_embeddings=lambda: None, model="m",
                          reserve_inference=lambda: True, release_inference=lambda: None)
    H = server.make_handler(svc)
    h = H.__new__(H)
    h.path = "/v1/chat/completions"
    h.record, h.watch_done, h.answer_started = None, None, answer_started
    h._authorized = lambda: True
    h._foreign_page = lambda: False
    h._body = lambda: b'{"messages": []}'
    h.sent = []
    h._json = lambda code, body, headers=None: h.sent.append((code, body))

    def openai(req):
        raise raise_this
    h._openai = openai
    return h


class InternalError(unittest.TestCase):
    def test_an_unexpected_oserror_is_a_500(self):
        h = handler(FileNotFoundError(2, "No such file", "x.sve"))
        h._post()
        self.assertEqual(len(h.sent), 1)
        code, body = h.sent[0]
        self.assertEqual(code, 500)
        self.assertIn("FileNotFoundError", body["error"]["message"])

    def test_any_other_exception_is_a_500(self):
        h = handler(RuntimeError("boom"))
        h._post()
        self.assertEqual(h.sent[0][0], 500)
        self.assertIn("boom", h.sent[0][1]["error"]["message"])

    def test_a_client_that_left_is_still_raised(self):
        h = handler(ConnectionResetError())
        with self.assertRaises(ConnectionResetError):
            h._post()
        self.assertEqual(h.sent, [])

    def test_a_begun_answer_is_not_replaced(self):
        h = handler(RuntimeError("late"), answer_started=True)
        with self.assertRaises(RuntimeError):
            h._post()
        self.assertEqual(h.sent, [])

    def test_a_bad_body_is_left_to_do_post(self):
        h = handler(server.BadBody(413, "too big"))
        with self.assertRaises(server.BadBody):
            h._post()
        self.assertEqual(h.sent, [])

    def test_a_value_error_keeps_its_400(self):
        h = handler(ValueError("bad"))
        h._post()
        self.assertEqual(h.sent[0][0], 400)


if __name__ == "__main__":
    unittest.main()
