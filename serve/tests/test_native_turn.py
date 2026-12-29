"""Native session commands beside chats: each waits for the engine to itself, and each reply holds only its own tokens."""
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from serve.engine.errors import ClientGone
from serve.tests import test_parallel

# The fake batch engine with the NSESSION commands. The log line of each says how many slots were decoding then. An
# INFER runs as the GEN it is in the engine; the session "gone" is unknown.
GEN = '    if line.startswith(("GEN ", "BGEN ", "SGEN ")):\n'
NATIVE = '''    if line.startswith("NSESSION "):
        f = line.split()
        log.write(f"{f[1]} native 0 {len(active)}\\n"); log.flush()
        if f[2] == "gone":
            print("NSESSION ERR unknown native session", flush=True)
            continue
        if f[1] == "SAVE":
            open(f[3], "w").write("state")
        if f[1] != "INFER":
            print(f"NSESSION OK {f[1]} {f[2]}", flush=True)
            continue
        line = f"GEN {f[3]} " + ",".join(x for x in f[4:] if "=" not in x)
'''
assert GEN in test_parallel.FAKE_BATCH
FAKE_NATIVE = test_parallel.FAKE_BATCH.replace(GEN, NATIVE + GEN).replace("fit >= 2", "fit >= 1")

SHORT, LONG = "ok, done.", "ok, " + "la " * 15 + "done."
# solo: one request at a time without slots; one slot and three slots, each decoding in its slots
ENGINES = {"solo": {"slots": 1, "fit": 0}, "one slot": {"slots": 1, "slot_cache": True, "continuous": True},
           "three slots": {"slots": 3, "slot_cache": True, "continuous": True}, "three slots, solo runs": {"slots": 3}}


class NativeTurn(test_parallel.ParallelCase):
    def start(self, **kw):
        with mock.patch.object(test_parallel, "FAKE_BATCH", FAKE_NATIVE):
            super().start(**kw)

    def on_each_engine(self, check, but=()):
        for name, kw in ENGINES.items():
            if name in but:
                continue
            with self.subTest(name):
                self.start(**kw)
                try:
                    check()
                finally:
                    super().tearDown()
                    self.httpd = self.engine = self.tmp = None

    def native(self, method, path, body=None, raw=False):
        data = body if raw else None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + "/v1/native/sessions" + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read()

    def infer(self, text, sid=None):
        sid = sid or json.loads(self.native("POST", "", {"n_ctx": 256}))["session_id"]
        return json.loads(self.native("POST", f"/{sid}/infer", {"prompt": text, "max_tokens": 64, "stop": "done."}))["text"]

    def content(self, text):
        return self.chat(text)["choices"][0]["message"]["content"]

    def log_lines(self):
        return [x.split() for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def wait_log(self, *kinds):
        deadline = time.monotonic() + 10
        while not any(f[0] in kinds for f in self.log_lines()):
            self.assertLess(time.monotonic(), deadline, self.log_lines())
            time.sleep(0.005)

    def test_a_native_reply_and_a_chat_keep_their_own_tokens(self):
        def check():
            with ThreadPoolExecutor(max_workers=2) as pool:
                chat = pool.submit(self.content, "LONGREPLY please")
                self.wait_log("GEN", "BGEN")
                self.assertEqual(self.infer("short"), SHORT)
                self.assertEqual(chat.result(30), LONG)
        self.on_each_engine(check)

    def test_a_chat_that_arrives_during_a_native_reply_waits_for_it(self):
        def check():
            with ThreadPoolExecutor(max_workers=2) as pool:
                native = pool.submit(self.infer, "LONGREPLY please")
                self.wait_log("INFER")
                self.assertEqual(self.content("short"), SHORT)
                self.assertEqual(native.result(30), LONG)
        self.on_each_engine(check)

    def test_many_at_once(self):
        def check():
            with ThreadPoolExecutor(max_workers=8) as pool:
                jobs = [(want, pool.submit(f, text)) for f in (self.content, self.infer) for _ in range(2)
                        for text, want in (("LONGREPLY please", LONG), ("short", SHORT))]
                for want, job in jobs:
                    self.assertEqual(job.result(30), want)
            self.assertFalse(any(getattr(self.engine, "slot_busy", [])))
        self.on_each_engine(check)

    def test_no_command_that_touches_session_state_runs_beside_a_decoding_slot(self):
        self.start(slots=3, slot_cache=True, continuous=True)
        sid = json.loads(self.native("POST", "", {"n_ctx": 256}))["session_id"]
        for run in (lambda: self.infer("short"), lambda: self.native("GET", f"/{sid}/state"),
                    lambda: self.native("PUT", f"/{sid}/state", b"state", raw=True)):
            with ThreadPoolExecutor(max_workers=1) as pool:
                before = sum(f[0] == "BGEN" for f in self.log_lines())
                chat = pool.submit(self.content, "LONGREPLY please")
                while sum(f[0] == "BGEN" for f in self.log_lines()) == before:
                    time.sleep(0.005)
                run()
                self.assertEqual(chat.result(30), LONG)
        ran = [(f[0], f[3]) for f in self.log_lines() if f[1] == "native"]
        self.assertEqual(ran, [("CREATE", "0"), ("CREATE", "0"), ("INFER", "0"), ("KEEP", "0"),
                               ("SAVE", "0"), ("LOAD", "0")])

    def test_a_refused_infer_answers_at_once_and_frees_the_engine(self):
        def check():
            started = time.monotonic()
            with self.assertRaises(urllib.error.HTTPError) as cm:
                self.infer("short", sid="gone")
            with cm.exception as e:
                self.assertIn(b"unknown native session", e.read())
            self.assertLess(time.monotonic() - started, 10)
            self.assertEqual(self.content("short"), SHORT)
        self.on_each_engine(check)

    def test_an_infer_that_fails_midway_leaves_no_tokens_behind(self):
        def check():
            with mock.patch("serve.engine.process_control.Detokenizer") as detok:
                detok.return_value.push.side_effect = RuntimeError("boom")
                with self.assertRaises(RuntimeError), self.svc.native_turn(threading.Event()):
                    list(self.engine.native_infer("s1", self.svc.tok.encode("LONGREPLY please"), 64, None, {},
                                                  threading.Event(), self.svc.tok))
            self.assertEqual([f[0] for f in self.log_lines() if f[1] == "native"][-1], "UNDO")
            self.assertEqual(self.content("short"), SHORT)
        self.on_each_engine(check)

    def test_a_native_request_whose_client_left_gives_up_its_place(self):
        def check():
            with ThreadPoolExecutor(max_workers=1) as pool:
                chat = pool.submit(self.content, "LONGREPLY please")
                self.wait_log("GEN", "BGEN")
                left = threading.Event()
                left.set()
                with self.assertRaises(ClientGone), self.svc.native_turn(left):
                    self.fail("it ran")
                self.assertEqual(chat.result(30), LONG)
            self.assertEqual(self.content("short"), SHORT)
        self.on_each_engine(check)

    def test_a_client_that_hangs_up_while_queued_is_not_served(self):
        def check():
            sid = json.loads(self.native("POST", "", {"n_ctx": 256}))["session_id"]
            with ThreadPoolExecutor(max_workers=1) as pool:
                chat = pool.submit(self.content, "LONGREPLY please")
                self.wait_log("GEN", "BGEN")
                body = json.dumps({"prompt": "short", "max_tokens": 64}).encode()
                with socket.create_connection(self.httpd.server_address[:2], timeout=10) as s:
                    s.sendall(f"POST /v1/native/sessions/{sid}/infer HTTP/1.0\r\nContent-Type: application/json\r\n"
                              f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
                    time.sleep(0.05)
                self.assertEqual(chat.result(30), LONG)
            self.assertEqual(self.infer("short"), SHORT)          # behind the one that left
            self.assertEqual(sum(f[0] == "INFER" for f in self.log_lines()), 1, self.log_lines())
        self.on_each_engine(check, but=("three slots, solo runs",))     # a solo run makes way at once: nothing queues


if __name__ == "__main__":
    unittest.main()
