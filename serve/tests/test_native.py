"""Native session HTTP API: create, infer, save, load, drop, geometry, size mismatch, window overflow."""
import json
import queue
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]


class NativeApi(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "hello\nUser:tail")
        self.httpd = serve(Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")),
                           port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def call(self, method, path, body=None, content_type="application/json"):
        data = None if body is None else (body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode())
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": content_type} if data is not None else {})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = r.read()
                return r.status, r.headers.get("Content-Type"), raw
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers.get("Content-Type"), e.read()

    def test_geometry_and_session_round_trip(self):
        status, _, raw = self.call("GET", "/v1/native/geometry?model=mock")
        self.assertEqual(status, 200)
        geo = json.loads(raw)
        self.assertEqual(geo["kv_bytes_per_token"], 16)
        self.assertGreater(geo["running_bytes"], 0)
        self.assertGreater(geo["training_ctx"], 0)

        status, _, raw = self.call("POST", "/v1/native/sessions", {"model": "mock", "n_ctx": 256})
        self.assertEqual(status, 200)
        created = json.loads(raw)
        sid = created["session_id"]
        self.assertEqual(created["n_ctx"], 256)

        status, _, raw = self.call("POST", f"/v1/native/sessions/{sid}/infer",
                                   {"prompt": "ask", "max_tokens": 32, "stop": "\nUser:", "temperature": 0})
        self.assertEqual(status, 200)
        reply = json.loads(raw)
        self.assertIn("text", reply)
        self.assertTrue(reply["text"].endswith("\nUser:"))
        self.assertEqual(reply["text"].count("\nUser:"), 1)
        self.assertGreaterEqual(reply["prompt_tokens"], 1)
        self.assertGreaterEqual(reply["completion_tokens"], 1)

        status, ctype, blob = self.call("GET", f"/v1/native/sessions/{sid}/state")
        self.assertEqual(status, 200)
        self.assertIn("octet-stream", ctype)
        self.assertTrue(blob.startswith(b"BSLTKV01"))

        status, _, _ = self.call("PUT", f"/v1/native/sessions/{sid}/state", blob,
                                 content_type="application/octet-stream")
        self.assertEqual(status, 204)

        status, _, raw = self.call("PUT", f"/v1/native/sessions/{sid}/state", b"XXXX",
                                   content_type="application/octet-stream")
        self.assertEqual(status, 409)
        self.assertIn(b"size mismatch", raw)

        status, _, raw = self.call("PUT", f"/v1/native/sessions/{sid}/state", b"BSLTKV01",
                                   content_type="application/octet-stream")
        self.assertEqual(status, 409)
        self.assertIn(b"size mismatch", raw)

        status, _, _ = self.call("DELETE", f"/v1/native/sessions/{sid}")
        self.assertEqual(status, 204)

    def test_window_exceeded_and_stop_omitted(self):
        status, _, raw = self.call("POST", "/v1/native/sessions", {"model": "mock", "n_ctx": 8})
        sid = json.loads(raw)["session_id"]
        status, _, raw = self.call("POST", f"/v1/native/sessions/{sid}/infer",
                                   {"prompt": "too-long-prompt", "max_tokens": 8, "temperature": 0})
        self.assertEqual(status, 400)
        self.assertIn(b"WINDOW_EXCEEDED", raw)

        status, _, raw = self.call("POST", "/v1/native/sessions", {"model": "mock", "n_ctx": 256})
        sid = json.loads(raw)["session_id"]
        status, _, raw = self.call("POST", f"/v1/native/sessions/{sid}/infer",
                                   {"prompt": "ask", "max_tokens": 4})
        self.assertEqual(status, 200)
        self.assertIn("text", json.loads(raw))


class NativeInferStop(unittest.TestCase):
    """ProcessEngine native infer includes the stop string once, even if more tokens arrive before STOP lands."""

    def test_stop_string_is_not_duplicated_when_tokens_follow(self):
        tok = ByteTokenizer()
        engine = ProcessEngine("missing-executable", [], lazy=True)
        engine.ended = False
        written = []
        engine.alive = lambda: True
        engine._died = lambda: RuntimeError("dead")
        lines = queue.Queue()
        stdin = SimpleNamespace(write=written.append, flush=lambda: None)
        engine._run = SimpleNamespace(proc=SimpleNamespace(stdin=stdin), wlock=threading.Lock(), lines=lines,
                                      native_q=queue.Queue())
        for piece in ("hello", "\nUser:", "tail"):
            for t in tok.encode(piece):
                lines.put(f"T {t}")
        lines.put("DONE 3 1 0 0 stop")
        reply = engine._native_infer_run("NSESSION INFER s1 8 temp=0 1", [1], 8, "\nUser:", tok)
        self.assertEqual(reply["text"], "hello\nUser:")
        self.assertEqual(reply["text"].count("\nUser:"), 1)
        self.assertEqual(reply["completion_tokens"],
                         len(tok.encode("hello")) + len(tok.encode("\nUser:")) + len(tok.encode("tail")))
