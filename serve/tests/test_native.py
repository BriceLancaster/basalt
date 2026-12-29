"""Native session HTTP API: create, infer, save, load, drop, geometry, size mismatch, window overflow."""
import json
import os
import queue
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import handler_native
from serve.engine import modelfile
from serve.engine.errors import NativeRefused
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
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        patch = mock.patch.object(modelfile, "cache_root", lambda: Path(home.name))
        patch.start()
        self.addCleanup(patch.stop)
        self.folder = Path(home.name) / "native-sessions"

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
        self.assertGreater(geo["slots"], 0)
        self.assertGreater(geo["window"], 0)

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


    def test_sessions_are_listed_with_their_owner(self):
        self.assertEqual(self.call("GET", "/v1/native/sessions")[2], b'{"sessions": []}')
        ids = [json.loads(self.call("POST", "/v1/native/sessions", {"n_ctx": 256, **who})[2])["session_id"]
               for who in ({"owner": "pager:41-9"}, {})]
        self.call("POST", f"/v1/native/sessions/{ids[0]}/infer", {"prompt": "ask", "max_tokens": 4})
        first, second = json.loads(self.call("GET", "/v1/native/sessions")[2])["sessions"]
        self.assertEqual((first["session_id"], first["owner"], first["n_ctx"]), (ids[0], "pager:41-9", 256))
        self.assertGreater(first["tokens"], 0)
        self.assertEqual((second["session_id"], second["owner"], second["tokens"]), (ids[1], None, 0))
        for owner in ("", "two words", "a,b", "a=b", "line\n", "x" * 65, 7):
            status, _, raw = self.call("POST", "/v1/native/sessions", {"owner": owner})
            self.assertEqual((status, json.loads(raw)["error"]["code"]), (400, "invalid_request"), owner)

    def test_each_refusal_has_a_code(self):
        def refused(*call, **kw):
            status, _, raw = self.call(*call, **kw)
            return status, json.loads(raw)["error"]["code"]

        gone = "/v1/native/sessions/gone"
        for call in (("GET", f"{gone}/state"), ("PUT", f"{gone}/state", b"BSLTKV01{}"), ("DELETE", gone),
                     ("POST", f"{gone}/infer", {"prompt": "ask"})):
            self.assertEqual(refused(*call), (404, "session_not_found"), call)
        sid = json.loads(self.call("POST", "/v1/native/sessions", {"n_ctx": 8})[2])["session_id"]
        path = f"/v1/native/sessions/{sid}"
        self.assertEqual(refused("POST", f"{path}/infer", {"prompt": "too long"}), (400, "window_exceeded"))
        self.assertEqual(refused("POST", f"{path}/infer", {"prompt": 1}), (400, "invalid_request"))
        self.assertEqual(refused("PUT", f"{path}/state", b"XXXX"), (409, "size_mismatch"))
        self.call("POST", "/v1/native/sessions", {})
        self.assertEqual(refused("POST", "/v1/native/sessions", {}), (429, "no_free_slot"))


    def test_an_export_and_an_import_take_the_same_size(self):
        sid = json.loads(self.call("POST", "/v1/native/sessions", {"n_ctx": 256})[2])["session_id"]
        self.call("POST", f"/v1/native/sessions/{sid}/infer", {"prompt": "ask", "max_tokens": 4})
        path = f"/v1/native/sessions/{sid}/state"
        blob = self.call("GET", path)[2]
        with mock.patch.object(handler_native, "NATIVE_STATE_MAX", len(blob)), \
                mock.patch.object(handler_native, "COPY_BYTES", 7):
            self.assertEqual(self.call("GET", path)[2], blob)
            self.assertEqual(self.call("PUT", path, blob, content_type="application/octet-stream")[0], 204)
        with mock.patch.object(handler_native, "NATIVE_STATE_MAX", len(blob) - 1):
            for call in (("GET", path), ("PUT", path, blob)):
                status, _, raw = self.call(*call)
                self.assertEqual((status, json.loads(raw)["error"]["code"]), (413, "state_too_large"), call[0])
        self.assertEqual(self.call("GET", path)[2], blob)     # the session is as it was

    def test_the_packs_opening_token_leads_an_empty_sessions_first_prompt_only(self):
        tok = ByteTokenizer()
        svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        start = svc.text_start = "<|endoftext|>"
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"
        for first in ("Notes:", start + "Notes:"):
            with self.subTest(first=first):
                sid = json.loads(self.call("POST", "/v1/native/sessions", {"n_ctx": 256})[2])["session_id"]
                for prompt in (first, " more"):
                    self.assertEqual(self.call("POST", f"/v1/native/sessions/{sid}/infer",
                                               {"prompt": prompt, "max_tokens": 8})[0], 200)
                held = tok.decode(self.engine.native_sessions[sid]["ids"])
                self.assertTrue(held.startswith(start + "Notes:"), held)
                self.assertEqual(held.count(start), 1, held)

    def test_no_image_is_left_on_disk(self):
        sid = json.loads(self.call("POST", "/v1/native/sessions", {"n_ctx": 256})[2])["session_id"]
        path = f"/v1/native/sessions/{sid}/state"
        blob = self.call("GET", path)[2]
        self.call("PUT", path, blob)
        self.call("PUT", path, b"XXXX")
        self.call("GET", "/v1/native/sessions/gone/state")
        self.call("POST", "/v1/native/sessions/gone/save", {"file": "a.kv"})
        self.httpd.shutdown()
        self.assertEqual(os.listdir(self.folder), [])

    def test_a_stopped_servers_unfinished_image_leaves(self):
        self.folder.mkdir()
        left, fresh, named = (self.folder / n for n in ("basalt-ns-left", "basalt-ns-fresh", "a.kv"))
        for f in (left, fresh, named):
            f.write_bytes(b"x")
        for f in (left, named):
            os.utime(f, (1, 1))
        with handler_native.state_file():
            pass
        self.assertEqual(sorted(os.listdir(self.folder)), ["a.kv", "basalt-ns-fresh"])

    def test_an_image_stays_in_the_file_a_save_names(self):
        self.assertEqual(json.loads(self.call("GET", "/v1/native/geometry?model=mock")[2])["state_dir"], str(self.folder))
        one, two = (json.loads(self.call("POST", "/v1/native/sessions", {"n_ctx": 256})[2])["session_id"] for _ in range(2))
        self.call("POST", f"/v1/native/sessions/{one}/infer", {"prompt": "ask", "max_tokens": 4})
        file = {"file": "a1.0f.kvimg"}
        status, _, raw = self.call("POST", f"/v1/native/sessions/{one}/save", file)
        blob = (self.folder / "a1.0f.kvimg").read_bytes()
        self.assertEqual((status, json.loads(raw)), (200, {**file, "bytes": len(blob)}))
        self.assertEqual(self.call("GET", f"/v1/native/sessions/{one}/state")[2], blob)
        self.assertEqual(self.call("POST", f"/v1/native/sessions/{two}/load", file)[0], 200)
        held = self.engine.native_sessions
        self.assertEqual(held[two]["ids"], held[one]["ids"])
        self.assertEqual(os.listdir(self.folder), ["a1.0f.kvimg"])     # a load leaves it, for another try
        # a save that fails leaves the file as it was
        refusal = NativeRefused("the disk is short for the session image", "disk_short")
        with mock.patch.object(self.engine, "native_save", side_effect=refusal):
            status, _, raw = self.call("POST", f"/v1/native/sessions/{one}/save", file)
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (507, "disk_short"))
        self.assertEqual((self.folder / "a1.0f.kvimg").read_bytes(), blob)

    def test_a_file_is_a_name_in_the_folder(self):
        sid = json.loads(self.call("POST", "/v1/native/sessions", {"n_ctx": 256})[2])["session_id"]
        for name in ("../a", "/tmp/a", "a/b", "a\\b", ".a", "", "basalt-ns-x", "a\n", "x" * 201, None, 7):
            for op in ("save", "load"):
                status, _, raw = self.call("POST", f"/v1/native/sessions/{sid}/{op}", {"file": name})
                self.assertEqual((status, json.loads(raw)["error"]["code"]), (400, "invalid_request"), (op, name))
        status, _, raw = self.call("POST", f"/v1/native/sessions/{sid}/load", {"file": "missing.kv"})
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (400, "invalid_request"))

    def test_an_import_larger_than_the_free_disk_is_refused(self):
        sid = json.loads(self.call("POST", "/v1/native/sessions", {"n_ctx": 256})[2])["session_id"]
        path = f"/v1/native/sessions/{sid}/state"
        blob = self.call("GET", path)[2]
        with mock.patch.object(handler_native.shutil, "disk_usage",
                               lambda _: SimpleNamespace(free=handler_native.DISK_ROOM + len(blob) - 1)):
            status, _, raw = self.call("PUT", path, blob, content_type="application/octet-stream")
        self.assertEqual((status, json.loads(raw)["error"]["code"]), (507, "disk_short"))
        self.assertEqual(self.call("PUT", path, blob, content_type="application/octet-stream")[0], 204)


class NativeLines(unittest.TestCase):
    """ProcessEngine reads the engine's answers to the session commands."""

    def engine(self, answer):
        engine = ProcessEngine("missing-executable", [], lazy=True)
        engine.sent = []
        engine._native_reply = lambda command: engine.sent.append(command) or answer
        return engine

    def test_list(self):
        engine = self.engine("NSESSION OK LIST id=s1,n_ctx=4096,tokens=207,owner=pager:41-9 id=s2,n_ctx=8,tokens=0,owner=")
        self.assertEqual(engine.native_list(), [
            {"session_id": "s1", "n_ctx": 4096, "tokens": 207, "owner": "pager:41-9"},
            {"session_id": "s2", "n_ctx": 8, "tokens": 0, "owner": None}])
        self.assertEqual(self.engine("NSESSION OK LIST").native_list(), [])

    def test_create_names_its_owner(self):
        engine = self.engine("NSESSION OK CREATE s1 n_ctx=64 kv_bytes=0 running_bytes=8")
        engine.native_create(None, 64, "pager:41-9")
        engine.native_create(None, 64)
        self.assertTrue(engine.sent[0].endswith(" 64 pager:41-9"), engine.sent)
        self.assertTrue(engine.sent[1].endswith(" 64"), engine.sent)

    def test_a_refusal_keeps_its_code(self):
        for line, code, message in (
                ("NSESSION ERR code=session_not_found unknown native session", "session_not_found",
                 "unknown native session"),
                ("NSESSION ERR unknown native session", "engine_error", "unknown native session")):
            with self.assertRaises(NativeRefused) as e:
                self.engine(line).native_drop("s1")
            self.assertEqual((e.exception.code, str(e.exception)), (code, message))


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
