"""Native session HTTP API: create, infer, save, load, drop, geometry, size mismatch, window overflow."""
import http.client
import json
import os
import queue
import tempfile
import threading
import time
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
        self.assertEqual(geo["infer"], ["sampling", "stream", "tokens"])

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


class NativeReplies(unittest.TestCase):
    """Streaming, stopping and undoing a reply over HTTP, with an engine that waits between tokens."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "one two three")
        self.svc = Service(self.engine, self.tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.port = self.httpd.server_address[1]
        self.sid = self.post("/v1/native/sessions", {"n_ctx": 256})[1]["session_id"]

    def open(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(c.close)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        return c, c.getresponse()

    def post(self, path, body):
        raw = (answer := self.open(path, body)[1]).read()
        return answer.status, json.loads(raw) if raw else None

    def infer(self, **body):
        return self.post(f"/v1/native/sessions/{self.sid}/infer", {"prompt": "ask", "max_tokens": 64, **body})

    def held(self):
        return self.tok.decode(self.engine.native_sessions[self.sid]["ids"])

    @staticmethod
    def events(response):
        return [json.loads(line[6:]) for line in response.read().decode().splitlines() if line.startswith("data: ")]

    def wait_for(self, what):
        deadline = time.monotonic() + 5
        while not what():
            self.assertLess(time.monotonic(), deadline, "it never happened")
            time.sleep(0.005)

    def test_a_stream_has_the_whole_reply_in_pieces(self):
        whole = self.infer(return_tokens=True)[1]
        self.assertEqual(self.engine.native_sessions[self.sid]["ids"], whole["tokens"])
        _, r = self.open(f"/v1/native/sessions/{self.sid}/infer",
                         {"prompt": "ask", "max_tokens": 64, "stream": True, "return_tokens": True})
        self.assertIn("text/event-stream", r.headers["Content-Type"])
        *pieces, last = self.events(r)
        self.assertGreater(len(pieces), 1)
        self.assertEqual("".join(p["text"] for p in pieces), whole.pop("text"))
        self.assertEqual(last, {"done": True, **whole})

    def test_a_refusal_before_the_stream_keeps_its_status(self):
        for body, code in (({"max_tokens": 300}, "window_exceeded"), ({"prompt": ""}, "invalid_request"),
                           ({"prompt": [1, -1]}, "invalid_request"), ({"top_p": 3}, "invalid_request")):
            with self.subTest(body=body):
                status, answer = self.infer(stream=True, **body)
                self.assertEqual((status, answer["error"]["code"]), (400, code))
        self.assertEqual(self.post("/v1/native/sessions/gone/infer", {"prompt": "x", "stream": True})[0], 404)

    def test_a_stop_ends_the_reply_and_undoes_it(self):
        self.infer()
        before = self.held()
        self.engine.delay = 0.05
        for stream in (True, False):
            with self.subTest(stream=stream):
                c, box = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10), []
                self.addCleanup(c.close)
                c.request("POST", f"/v1/native/sessions/{self.sid}/infer",
                          json.dumps({"prompt": "more", "max_tokens": 64, "stream": stream}),
                          {"Content-Type": "application/json"})
                self.wait_for(lambda: len(self.held()) > len(before) + 5)
                self.assertEqual(self.post(f"/v1/native/sessions/{self.sid}/stop", {})[0], 204)
                answer = c.getresponse()
                box = self.events(answer)[-1] if stream else json.loads(answer.read())
                self.assertTrue(box["stopped"])
                self.assertNotIn("tokens", box)
                self.assertEqual(self.held(), before)
        self.assertEqual(self.svc.native_replies, [])
        self.assertEqual(self.post(f"/v1/native/sessions/{self.sid}/stop", {})[0], 204)     # nothing to stop

    def test_a_client_that_leaves_ends_its_reply_and_undoes_it(self):
        self.infer()
        before = self.held()
        self.engine.delay = 0.05
        for stream in (True, False):
            with self.subTest(stream=stream):
                c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
                c.request("POST", f"/v1/native/sessions/{self.sid}/infer",
                          json.dumps({"prompt": "more", "max_tokens": 64, "stream": stream}),
                          {"Content-Type": "application/json"})
                self.wait_for(lambda: len(self.held()) > len(before) + 5)
                c.close()
                self.wait_for(lambda: not self.svc.native_replies)
                self.assertEqual(self.held(), before)

    def test_a_reply_stopped_in_the_queue_never_runs(self):
        with self.svc.native_turn(threading.Event()):
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            self.addCleanup(c.close)
            c.request("POST", f"/v1/native/sessions/{self.sid}/infer", json.dumps({"prompt": "ask"}),
                      {"Content-Type": "application/json"})
            self.wait_for(lambda: self.svc.native_replies)
            self.post(f"/v1/native/sessions/{self.sid}/stop", {})
        answer = json.loads(c.getresponse().read())
        self.assertEqual((answer["stopped"], answer["completion_tokens"], self.held()), (True, 0, ""))

    def test_token_ids_go_in_and_come_out(self):
        first = self.infer(return_tokens=True)[1]["tokens"]
        self.post("/v1/native/sessions", {"n_ctx": 256})
        sid = [s for s in self.engine.native_sessions if s != self.sid][0]
        self.assertEqual(self.post(f"/v1/native/sessions/{sid}/tokens", {"tokens": first})[0], 204)
        self.assertEqual(self.engine.native_sessions[sid]["ids"], first)
        self.assertEqual(self.post(f"/v1/native/sessions/{sid}/tokens", {"tokens": "x"})[0], 400)
        text = self.infer(prompt=self.tok.encode("ask"), return_tokens=True)[1]
        self.assertEqual(text["tokens"], first)

    def test_sampling_options_reach_the_engine(self):
        self.infer(temperature=0.7, top_p=0.9, top_k=20, seed=5)
        self.assertEqual(ProcessEngine.sampling_keys(self.engine.native_sampling),
                         " temperature=0.7 top_p=0.9 top_k=20 seed=5")
        self.infer(temperature=0)
        self.assertEqual(ProcessEngine.sampling_keys(self.engine.native_sampling), "")


class NativeReplyLines(unittest.TestCase):
    """ProcessEngine reads a native reply's lines, and settles it with KEEP or UNDO."""

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = engine = ProcessEngine("missing-executable", [], lazy=True)
        engine.ended = False
        self.written = []
        engine.alive = lambda: True
        engine._died = lambda: RuntimeError("dead")
        self.lines = queue.Queue()
        stdin = SimpleNamespace(write=self.wrote, flush=lambda: None)
        engine._run = SimpleNamespace(proc=SimpleNamespace(stdin=stdin), wlock=threading.Lock(), lines=self.lines,
                                      native_q=queue.Queue())
        self.settled = []
        engine._native_reply = lambda command: self.settled.append(command) or "NSESSION OK KEEP s1 1 104 105"

    def wrote(self, text):
        self.written.append(text)
        if text == "STOP\n":
            self.lines.put("DONE 1 1 0 0 stop")

    def say(self, *pieces):
        for piece in pieces:
            for t in self.tok.encode(piece):
                self.lines.put(f"T {t}")

    def infer(self, stop=None, cancel=None):
        return self.engine.native_infer("s1", [1], 8, stop, {"temperature": 0.5}, cancel or threading.Event(), self.tok)

    def test_the_stop_string_comes_once_when_tokens_follow_it(self):
        self.say("hello", "\nUser:", "tail")
        *pieces, (_, done) = self.infer(stop="\nUser:")
        self.assertEqual("".join(p for _, p in pieces), "hello\nUser:")
        self.assertEqual(done["completion_tokens"], len("hello\nUser:tail"))
        self.assertEqual(self.written[0], "NSESSION INFER s1 8 temperature=0.5 1\n")
        self.assertEqual(self.written.count("STOP\n"), 1)
        self.assertEqual((self.settled, done["tokens"]), (["NSESSION KEEP s1"], [1, 104, 105]))

    def test_text_that_only_looked_like_the_stop_string_is_kept(self):
        self.say("hello\nUs")
        self.lines.put("DONE 1 1 0 0 stop")
        self.assertEqual("".join(p for kind, p in self.infer(stop="\nUser:") if kind == "piece"), "hello\nUs")

    def test_a_cancelled_reply_is_undone(self):
        cancel = threading.Event()
        self.say("hello")
        events = self.infer(cancel=cancel)
        next(events)
        cancel.set()
        (_, done), = events
        self.assertTrue(done["stopped"])
        self.assertEqual(self.settled, ["NSESSION UNDO s1"])

    def test_a_reply_nobody_reads_to_its_end_is_undone(self):
        self.say("hello")
        events = self.infer()
        next(events)
        events.close()
        self.assertIn("STOP\n", self.written)
        self.assertEqual(self.settled, ["NSESSION UNDO s1"])

    def test_a_long_silence_shows_signs_of_life(self):
        self.engine.NATIVE_BEAT_S = 0.01
        self.assertEqual(next(self.infer()), ("ping", None))

    def test_a_refusal_has_nothing_to_undo(self):
        self.lines.put("ERR WINDOW_EXCEEDED context_overflow prompt=9 max_new=8 context=8: WINDOW_EXCEEDED")
        with self.assertRaises(NativeRefused):
            next(self.infer())
        self.assertEqual((self.settled, self.written[1:]), ([], []))
