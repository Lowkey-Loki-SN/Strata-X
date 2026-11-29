"""A client that has stopped does not own a handler thread, and does not own the engine's single turn (upstream #4759,
99b1b27b1, and #4271, c08fd2ec - ported).

The handler's connection has a deadline (PEER_STALL_S, STRATA_PEER_STALL_S): the longest one socket operation may take - a
read that gets nothing, or one write the client does not take in; a stream's writes have their own (STREAM_WRITE_TIMEOUT_S,
STRATA_STREAM_WRITE_TIMEOUT_S), the shorter of the two.  Peers that used to hold on for good:

  * one that connects and sends nothing at all - not even a request line;
  * one that asks for a streamed answer and then never reads it, which blocks the write while the generator is suspended
    inside the turn that holds the engine.

A client that is still working is not cut off: this is a deadline for one socket operation (a read that gets nothing, or
one frame's write), not a bound on a request; waiting for the engine is no socket operation, and a client that reads at
any normal speed never reaches it (a very slow link can, for one large frame).

    python -m unittest serve.test_connection_deadline -v
"""
import json
import socket
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parent.parent
STALL = 1.0                                     # the deadline under test: the tests must not wait for the default
LONG = "the quick brown fox jumps over the lazy dog. " * 4000   # a script whose SSE encoding outruns the socket buffers


def wire(body) -> bytes:
    b = json.dumps(body).encode()
    return (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            b"Content-Length: " + str(len(b)).encode() + b"\r\n\r\n" + b)


class PeerStall(unittest.TestCase):
    def server(self, script: str, stall=STALL):
        """A server whose handler was built with the short deadline.  PEER_STALL_S is read where the handler class is
        made, so it has to be patched around serve() rather than around the requests."""
        with mock.patch.object(server, "PEER_STALL_S", stall):
            tok = ByteTokenizer()
            svc = Service(MockEngine(tok, script, max_context=65536), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd, svc

    def test_a_client_that_says_nothing_is_let_go(self):
        httpd, _ = self.server("hello there")
        s = socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=30)
        try:
            s.settimeout(20.0)
            t0 = time.monotonic()
            try:
                first = s.recv(1)              # nothing to read: the server ends the connection instead of waiting
            except socket.timeout:
                self.fail("the connection was still held: the handler thread is parked on a client that said nothing")
            took = time.monotonic() - t0
            self.assertEqual(first, b"", "the connection is ended, nothing is sent to a client that made no request")
            self.assertGreaterEqual(took, STALL * 0.5, "the deadline, not a race")
            self.assertLess(took, 10, "it has to be let go at the deadline")
        finally:
            s.close()

    def test_a_stream_nobody_reads_does_not_hold_the_turn(self):
        httpd, svc = self.server(LONG)
        port = httpd.server_address[1]
        slow = socket.create_connection(("127.0.0.1", port), timeout=30)
        other = None
        try:
            slow.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20000, "stream": True}))
            slow.settimeout(10.0)
            self.assertTrue(slow.recv(256).startswith(b"HTTP/1.0 200"), "the stream has to open")
            # from here the client reads nothing, so the server's write blocks with the turn held
            time.sleep(0.5)
            other = socket.create_connection(("127.0.0.1", port), timeout=30)
            other.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}))
            # the turn comes back once the stalled write times out and the request is cancelled - seconds, more on a
            # busy machine (16-17 s were seen beside a running model server); without the deadline it never does
            other.settimeout(90.0)
            t0 = time.monotonic()
            answer = other.recv(256)
            took = time.monotonic() - t0
            self.assertTrue(answer.startswith(b"HTTP/1.0 200"), answer)
            self.assertLess(took, 60, "the second client waited for the turn a stalled stream was holding")
            # the outcome, not just the time: the stalled stream was cut off (a reply that finished on its own - loopback
            # buffers that hold the whole stream - would pass the timing alone)
            self.assertEqual(svc.history[0]["finish"], "disconnect")
            self.assertLess(svc.history[0]["output_tokens"], 20000)
        finally:
            # closing them releases the server side whatever state it is in, so a failing run cannot park a thread
            slow.close()
            if other is not None:
                other.close()

    def test_a_slow_but_reading_client_is_served(self):
        # the deadline is per socket operation, so reading a little at a time is not a stall: this one reads the whole
        # stream, slowly, and has to get all of it
        httpd, _ = self.server("the quick brown fox jumps over the lazy dog. " * 100)
        s = socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=30)
        try:
            s.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 20000, "stream": True}))
            s.settimeout(30.0)
            seen = b""
            while b"data: [DONE]" not in seen:
                piece = s.recv(8192)
                if not piece:
                    break
                seen += piece
                time.sleep(0.02)               # a reader slower than the writer, but always reading
            self.assertIn(b"data: [DONE]", seen)
        finally:
            s.close()

    def test_the_deadline_can_be_switched_off(self):
        # 0 (None after _timeout_env) means the old behaviour: wait for ever
        httpd, _ = self.server("hello there", stall=None)
        self.assertIsNone(httpd.RequestHandlerClass.timeout)
        s = socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=30)
        try:
            s.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}))
            s.settimeout(20.0)
            self.assertTrue(s.recv(256).startswith(b"HTTP/1.0 200"))
        finally:
            s.close()

    def test_a_long_silent_request_is_answered_in_full(self):
        # waiting for the engine is no socket operation: a reply whose tokens come more than a deadline apart - a long
        # prompt read (DeepSeek-V4.1's can take minutes) with nothing written meanwhile - is answered in full, streamed
        # or not, and the hang-up watcher (select, then a peek) does not take the quiet for a client that left
        tok = ByteTokenizer()
        with mock.patch.object(server, "PEER_STALL_S", STALL):
            svc = Service(MockEngine(tok, "ab", max_context=65536, delay_s=1.5 * STALL), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        for stream in (False, True):
            with self.subTest(stream=stream):
                s = socket.create_connection(("127.0.0.1", httpd.server_address[1]), timeout=30)
                try:
                    s.sendall(wire({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16, "stream": stream,
                                    "reasoning_effort": "none"}))
                    s.settimeout(30.0)
                    data = b""
                    while True:
                        piece = s.recv(65536)
                        if not piece:
                            break
                        data += piece
                finally:
                    s.close()
                self.assertTrue(data.startswith(b"HTTP/1.0 200"), data[:200])
                body = data.partition(b"\r\n\r\n")[2]
                if stream:                       # the whole text (a watcher's misfire would end it early, as "stop")
                    self.assertIn(b"data: [DONE]", body)
                    self.assertNotIn(b'"error"', body)
                    text = "".join(json.loads(f[6:])["choices"][0]["delta"].get("content") or ""
                                   for f in body.decode().split("\n\n") if f.startswith("data: {") and '"choices"' in f
                                   and json.loads(f[6:])["choices"])
                    self.assertEqual(text, "ab")
                else:
                    self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "ab")


class StalledStream(unittest.TestCase):
    """#4271: a streaming client that stops reading, without closing its connection, must not hold the engine's turn for
    ever: the write that makes no progress ends the request as a disconnect and the turn is given back - with the
    connection deadline off, the stream's own write timeout alone."""

    def test_a_client_that_stops_reading_gives_the_turn_back(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, " ".join(str(i) for i in range(80000)), max_context=2_000_000)   # (not one repeated token)
        with mock.patch.object(server, "PEER_STALL_S", None):
            svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
        stuck = socket.socket()
        try:
            with mock.patch.object(server, "STREAM_WRITE_TIMEOUT_S", 0.5):
                stuck.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
                stuck.connect(("127.0.0.1", httpd.server_address[1]))
                stuck.sendall(wire({"messages": [{"role": "user", "content": "go"}], "stream": True, "max_tokens": 400000,
                                    "reasoning_effort": "none"}))
                # ... and it never reads.  Wait until the server is writing into a full buffer, then until it lets go.
                end = time.monotonic() + 3
                while time.monotonic() < end and not svc.fifo.locked():
                    time.sleep(0.01)
                self.assertTrue(svc.fifo.locked(), "the stuck client's request holds the engine's turn")
                end = time.monotonic() + 60                 # (the buffers fill first: seconds more on a busy machine)
                while time.monotonic() < end and svc.fifo.locked():
                    time.sleep(0.05)
                self.assertFalse(svc.fifo.locked(), "the turn is still held by a client that does not read")
        finally:
            stuck.close()
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
