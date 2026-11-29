"""The Intel (SYCL) server's model menu (sycl/serve/server_intel.py's install_switcher): POST /switcher swaps models.

The swap stops this server, so it is held to /load's rule: JSON from Strata's own page only.  Without an API key, a page
of any site could POST {"mode": ...} there as text/plain, which a browser sends without asking the server first (no CORS
preflight); the menu's own request is JSON from this page.

    python -m unittest serve.test_intel_switcher
"""
import http.client
import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path

import serve.server as S
from serve.frontend import ChatTemplate
from serve.test_intel_logprobs import load_intel

ROOT = Path(__file__).resolve().parents[1]


STATE = {"mode": "a", "up": True, "starting": None, "choices": {"a": "A", "b": "B"}}


class FakeSwitcher(http.server.BaseHTTPRequestHandler):
    """The host's model-swapping RPC: records each request's body, answers `reply` (its state) - or `raw` bytes."""
    asked: list = []
    reply = STATE
    raw = None

    def do_POST(self):
        FakeSwitcher.asked.append(json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}"))
        body = FakeSwitcher.raw if FakeSwitcher.raw is not None else json.dumps(FakeSwitcher.reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class Switcher(unittest.TestCase):
    def setUp(self):
        FakeSwitcher.asked, FakeSwitcher.reply, FakeSwitcher.raw = [], STATE, None
        rpc = http.server.HTTPServer(("127.0.0.1", 0), FakeSwitcher)
        threading.Thread(target=rpc.serve_forever, daemon=True).start()
        self.addCleanup(rpc.server_close)
        self.addCleanup(rpc.shutdown)
        saved = S.make_handler
        self.addCleanup(setattr, S, "make_handler", saved)       # install_switcher() patches serve.server
        self.start(f"http://127.0.0.1:{rpc.server_address[1]}/")

    def start(self, url):
        """A server whose run config names `url` as its model_switcher (a later call wraps the earlier one)."""
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        config = Path(d.name) / "strata-test.json"
        config.write_text(json.dumps({"model_switcher": url}), encoding="utf-8")
        load_intel().install_switcher(["--config", str(config), "--port", "8080"])
        tok = S.ByteTokenizer()
        svc = S.Service(S.MockEngine(tok, "</think>\n\nok", max_context=4096), tok,
                        ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = S.serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.svc, self.port = svc, httpd.server_address[1]

    def request(self, method, body=None, headers=None, chunked=False):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        try:
            c.request(method, "/switcher", body=iter([body]) if chunked else body, headers=headers or {},
                      encode_chunked=chunked)
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"{}")
        finally:
            c.close()

    def test_a_page_of_another_site_cannot_switch(self):
        swap = json.dumps({"mode": "b"})
        for headers, code in (({"Origin": "http://example.com", "Content-Type": "text/plain"}, 415),
                              ({"Content-Type": "text/plain"}, 415),
                              ({"Origin": "http://example.com", "Content-Type": "application/json"}, 403)):
            with self.subTest(headers=headers):
                status, _ = self.request("POST", swap, headers)
                self.assertEqual(status, code)
        self.assertEqual(FakeSwitcher.asked, [], "the host was asked to swap")

    def test_the_menu_s_own_request_switches(self):
        json_type = {"Content-Type": "application/json"}
        own = {**json_type, "Origin": f"http://127.0.0.1:{self.port}"}        # a browser's same-origin POST
        for headers, chunked in ((json_type, False), (own, False), (json_type, True)):
            with self.subTest(headers=headers, chunked=chunked):
                FakeSwitcher.asked = []
                status, body = self.request("POST", json.dumps({"mode": "b"}).encode(), headers, chunked)
                self.assertEqual(status, 200, body)
                self.assertEqual(FakeSwitcher.asked, [{"mode": "b"}])
                self.assertEqual(body["choices"], {"a": "A", "b": "B"})

    def test_a_trusted_origin_switches(self):
        self.svc.trusted_origins = ["https://strata.example.com"]               # the web app behind a proxy
        status, body = self.request("POST", json.dumps({"mode": "b"}),
                                    {"Content-Type": "application/json", "Origin": "https://strata.example.com"})
        self.assertEqual(status, 200, body)
        self.assertEqual(FakeSwitcher.asked, [{"mode": "b"}])

    def test_the_api_key_is_checked_first(self):
        self.svc.api_key = "secret"
        swap, json_type = json.dumps({"mode": "b"}), {"Content-Type": "application/json"}
        status, _ = self.request("POST", swap, json_type)
        self.assertEqual(status, 401)
        status, _ = self.request("POST", swap, {"Content-Type": "text/plain"})   # 401, not the page check's 415
        self.assertEqual(status, 401)
        self.assertEqual(FakeSwitcher.asked, [])
        status, body = self.request("POST", swap, {**json_type, "Authorization": "Bearer secret"})
        self.assertEqual(status, 200, body)
        self.assertEqual(FakeSwitcher.asked, [{"mode": "b"}])

    def test_a_body_that_is_not_a_json_object_is_a_400(self):
        for raw in (b"{not json", b'{"mode": "\xff"}', b"[" * 20000, b"[1]", b'"b"', b"null"):
            with self.subTest(raw=raw[:16]):
                status, body = self.request("POST", raw, {"Content-Type": "application/json"})
                self.assertEqual(status, 400, body)
        self.assertEqual(FakeSwitcher.asked, [])

    def test_an_answer_the_menu_cannot_read_is_an_error_not_a_dropped_connection(self):
        for reply in ([1], {"choices": [1]}, {"choices": {"a": "A"}, "urls": {"a": "http://127.0.0.1:99999/"}},
                      b"{not json", b"[" * 20000):
            with self.subTest(reply=reply if isinstance(reply, (list, dict)) else reply[:16]):
                FakeSwitcher.reply, FakeSwitcher.raw = (STATE, reply) if isinstance(reply, bytes) else (reply, None)
                status, body = self.request("GET")
                self.assertEqual(status, 200, body)
                self.assertIn("not understood", body["error"])

    def test_choice_names_are_text(self):
        FakeSwitcher.reply = {"mode": "a", "choices": {"a": 1, "b": None}}        # the menu calls .replace on them
        status, body = self.request("GET")
        self.assertEqual((status, body["choices"]), (200, {"a": "1", "b": "None"}))

    def test_a_url_the_server_cannot_use_is_an_error_not_a_dropped_connection(self):
        for url in ("http://127.0.0.1:80a/", "nonsense"):
            with self.subTest(url=url):
                self.start(url)
                status, body = self.request("GET")
                self.assertEqual(status, 200, body)
                self.assertIn("did not answer", body["error"])

    def test_reading_the_menu_is_unchanged(self):
        status, body = self.request("GET")
        self.assertEqual(status, 200, body)
        self.assertEqual(FakeSwitcher.asked, [{}])


if __name__ == "__main__":
    unittest.main()
