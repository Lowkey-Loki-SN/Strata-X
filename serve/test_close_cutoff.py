"""A request the engine cuts off for a reason outside the request fails; it does not end as a reply (upstream #6055,
b1cdaa389 - adapted).

The engine ends a running request with DONE ... cancel when it reads a STOP.  The request itself sends its STOP only after it
stopped reading (its client left, or the server's own end of the reply), so a cancel read while the request still reads its
lines came from outside it: the server closing the engine (a restart, an unload, its own stop), or a signal the engine takes
as QUIT (Ctrl+C and SIGTERM reach strata-x directly).  That used to end as a successful reply with the tokens so far and
finish_reason "length", which a client cannot tell from one that ran out of tokens, so it did not send it again.  It fails now
(503, or the stream's error event); a reply that finished, and a request whose client left, are unchanged.

    python -m unittest serve.test_close_cutoff
"""
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request

from serve import test_parallel as tp

LONG = "LONGREPLY please"          # the fake engine's long reply: 50 tokens at 20 ms


class CutOff(unittest.TestCase):
    # test_parallel's fake engine and service, without ParallelService's own tests
    start = tp.ParallelService.start
    tearDown = tp.ParallelService.tearDown

    def post(self, text, stream=False, max_tokens=64):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none",
                "stream": stream}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")

    def cut_while_answering(self, stream, cut):
        result = {}
        t = threading.Thread(target=lambda: result.update(zip(("status", "body"), self.post(LONG, stream))))
        t.start()
        time.sleep(0.4)                                  # inside the reply (~1 s of tokens)
        self.assertTrue(t.is_alive(), f"the request ended before the cut: {result}")
        cut()
        t.join(60)
        self.assertFalse(t.is_alive())
        return result["status"], result["body"]

    def assert_failed(self, status, body, stream):
        self.assertNotIn('"finish_reason": "length"', body.replace('"finish_reason":"length"', '"finish_reason": "length"'))
        if stream:
            self.assertEqual(status, 200)
            self.assertIn('"error"', body)
            self.assertIn("stopped from outside the request", body)
            self.assertTrue(body.rstrip().endswith("data: [DONE]"), body[-200:])
        else:
            self.assertEqual(status, 503, body)
            self.assertIn("stopped from outside the request", json.loads(body)["error"]["message"])

    def test_a_stop_from_outside_the_request_fails_it(self):
        self.start(0)
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.assert_failed(*self.cut_while_answering(stream, lambda: self.engine._send("STOP")), stream=stream)
        status, body = self.post("hello")                # the engine is still in step: the next request is a reply
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["choices"][0]["finish_reason"], "stop")

    def test_the_server_closing_the_engine_never_reads_as_a_bad_request(self):
        # close() sends QUIT and closes the engine's stdin.  strata-x ends the running request on QUIT (DONE ... cancel:
        # the cut-off above, a 503); this fake engine takes QUIT only after the running reply, so here the reply
        # finishes - and the STOP the request writes at its end into the closed stdin (a ValueError) used to end it as a
        # 400 "I/O operation on closed file", a malformed request
        self.start(0)
        status, body = self.cut_while_answering(False, self.engine.close)
        self.assertIn(status, (200, 503), body)
        if status == 200:
            self.assertEqual(json.loads(body)["choices"][0]["finish_reason"], "stop", body)

    def test_a_write_to_a_closed_engine_is_a_cut_off(self):
        import serve.server as server
        self.start(0)
        self.engine.proc.stdin.close()                    # what close() leaves for a request still writing
        with self.assertRaises(server.EngineCutOff):
            self.engine._send("STOP")

    def test_a_reply_that_finished_is_a_reply(self):
        self.start(0)
        status, body = self.post("hello")
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["choices"][0]["finish_reason"], "stop")

    def test_a_client_that_leaves_is_no_error(self):
        # the client's own hang-up: the server stops the engine itself, and the next request is served as before
        self.start(0)
        s = socket.create_connection(("127.0.0.1", self.httpd.server_address[1]), timeout=30)
        body = json.dumps({"messages": [{"role": "user", "content": LONG}], "max_tokens": 64, "reasoning_effort": "none",
                           "stream": True}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
        s.settimeout(10.0)
        self.assertTrue(s.recv(256).startswith(b"HTTP/1.0 200"))
        time.sleep(0.3)
        s.close()
        status, body = self.post("hello")
        self.assertEqual(status, 200, body)
        self.assertEqual(json.loads(body)["choices"][0]["finish_reason"], "stop")


if __name__ == "__main__":
    unittest.main()
