"""The Engine protocol and MockEngine, a scripted engine that needs no GPU."""
from __future__ import annotations

import threading
import time
from typing import Iterator, Protocol

from serve.engine.errors import KvRoomRefused, NativeRefused
from serve.engine.process_lines import PreemptClock
from serve.engine.slots import AdmissionQueue
from serve.prompt import PromptText
from serve.util.text import IM_END


class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event, embeddings=None,
                 session: str | None = None, stamps: dict | None = None) -> Iterator[int]: ...


class MockEngine:
    """Replays scripted completions as token ids plus the end-of-turn token; a list gives one script per request, the last repeating.
    `kv_room(ids)`, when given, plays the KV pool for a request: "admit" refuses its prompt (as ERR context_kv_room),
    "grow" ends it after its first token with finish `room` (no room for the conversation to grow), None runs it.
    `preempt(n)` plays the engine's INFO line for `n` slots preempted."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 batch: int = 0, route=None, kv_room=None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # batch >= 2: that many requests generate at once, the rest wait their turn (first come, first served)
        self.batch = batch if batch >= 2 else 0
        self.cv, self.admission, self.busy = threading.Condition(), AdmissionQueue(), 0
        self.route = route                              # prompt ids -> index of the script to answer with
        self.kv_room = kv_room
        self.preempts = PreemptClock()
        self.peak = 0                                   # most requests generating at once
        self.requests: list[tuple[list[int], dict]] = []    # (prompt, sampling) of each request, in arrival order
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []
        self.native_sessions: dict[str, dict] = {}
        self._native_seq = 0

    def queue_depth(self) -> int:
        with self.cv:
            return len(self.admission)

    def preempt(self, n: int) -> None:
        """`n` slots preempted from now on (an INFO running=... preempted=n line); each rise counts preemptions."""
        info = getattr(self, "info", {})               # the engine's INFO facts: none until it says one
        rise = max(0, n - int(info.get("preempted") or 0))
        self.info = {**info, "preempted": n, "preemptions": int(info.get("preemptions") or 0) + rise}
        self.preempts.note(n)

    # one script: a session picks no slot
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stamps=None):
        if not self.batch:
            if stamps is not None:
                stamps.setdefault("admitted", time.time())
            yield from self._run(ids, max_new, sampling, cancel, embeddings)
            return
        with self.cv:
            ticket = self.admission.join()
            try:
                while not (self.busy < self.batch and self.admission.may_go(ticket)):
                    self.cv.wait(timeout=0.05)
                    if cancel.is_set():
                        return
                self.busy += 1
                self.peak = max(self.peak, self.busy)
                if stamps is not None:
                    stamps.setdefault("admitted", time.time())
            finally:
                self.admission.leave(ticket)
                self.cv.notify_all()
        try:
            yield from self._run(ids, max_new, sampling, cancel, embeddings)
        finally:
            with self.cv:
                self.busy -= 1
                self.cv.notify_all()

    def _run(self, ids, max_new, sampling, cancel, embeddings=None):
        if isinstance(ids, PromptText):
            ids = ids.ids()          # the raw APIs' prompt: the engine tokenizes
        self.requests.append((list(ids), dict(sampling or {})))
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        script = self.script
        if self.route:
            script = self.scripts[self.route(list(ids))]
        elif len(self.scripts) > 1:
            script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        self.script = script
        room = self.kv_room(list(ids)) if self.kv_room else None
        if room == "admit":
            raise KvRoomRefused(f"request exceeds the context window: prompt ({len(ids)} tokens) exceeds the context "
                                "the KV pool has room for (mock); requests are never truncated")
        if room == "grow":
            if max_new > 0 and not cancel.is_set():
                yield script[0]
            self.last = {"generated": 1, "prompt_tokens": len(ids), "prompt_ms": 0.0, "decode_ms": 0.0,
                         "finish": "room"}
            return
        for t in script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t

    NATIVE_SLOTS = 2

    def native_geometry(self, model=None):
        return {"arch": "mock", "training_ctx": self.max_context, "attention_layers": 1, "gdn_layers": 0,
                "kv_heads": 1, "head_dim": 8, "kv_format": "int8", "kv_bytes_per_token": 16,
                "running_bytes": 32, "weights_vram_bytes": 1024, "weights_ram_bytes": 2048,
                "slots": self.NATIVE_SLOTS, "window": self.max_context}

    def native_create(self, model, n_ctx, owner=None):
        if len(self.native_sessions) >= self.NATIVE_SLOTS:
            raise NativeRefused("no free native slot", "no_free_slot")
        self._native_seq += 1
        sid = f"s{self._native_seq}"
        n_ctx = int(n_ctx or self.max_context)
        self.native_sessions[sid] = {"n_ctx": n_ctx, "ids": [], "owner": owner}
        return {"session_id": sid, "n_ctx": n_ctx, "kv_bytes": 0, "running_bytes": 32}

    def native_list(self) -> list[dict]:
        return [{"session_id": sid, "n_ctx": s["n_ctx"], "tokens": len(s["ids"]), "owner": s["owner"]}
                for sid, s in self.native_sessions.items()]

    def native_drop(self, sid):
        if sid not in self.native_sessions:
            raise NativeRefused("unknown native session", "session_not_found")
        del self.native_sessions[sid]

    def native_save(self, sid, path: str):
        slot = self.native_sessions.get(sid)
        if slot is None:
            raise NativeRefused("unknown native session", "session_not_found")
        import json
        payload = json.dumps({"ids": slot["ids"], "n_ctx": slot["n_ctx"]}).encode()
        with open(path, "wb") as f:
            f.write(b"BSLTKV01" + payload)

    def native_load(self, sid, path: str):
        slot = self.native_sessions.get(sid)
        if slot is None:
            raise NativeRefused("unknown native session", "session_not_found")
        with open(path, "rb") as f:
            blob = f.read()
        if not blob.startswith(b"BSLTKV01") or len(blob) < 9:
            raise NativeRefused("size mismatch: truncated", "size_mismatch")
        import json
        try:
            data = json.loads(blob[8:])
        except ValueError:
            raise NativeRefused("size mismatch: truncated", "size_mismatch") from None
        if data.get("n_ctx") != slot["n_ctx"]:
            raise NativeRefused("size mismatch: n_ctx", "size_mismatch")
        slot["ids"] = list(data.get("ids") or [])

    def native_tokens(self, sid, ids):
        slot = self.native_sessions.get(sid)
        if slot is None:
            raise NativeRefused("unknown native session", "session_not_found")
        slot["ids"] = list(ids)

    def native_infer(self, sid, ids, max_tokens, stop, sampling, cancel, tok):
        slot = self.native_sessions.get(sid)
        if slot is None:
            raise NativeRefused("unknown native session", "session_not_found")
        if len(slot["ids"]) + len(ids) + int(max_tokens) > slot["n_ctx"]:
            raise NativeRefused("WINDOW_EXCEEDED: context overflow", "window_exceeded")
        from serve.util.text import Detokenizer, StopMatcher
        detok, stops = Detokenizer(tok), StopMatcher([stop] if stop else [])
        added, stop_sent, stands = list(ids), False, False
        self.native_sampling = sampling
        slot["ids"] = slot["ids"] + added
        try:
            for t in self._run(ids, int(max_tokens), sampling, cancel):
                if t is None:
                    continue
                added.append(t)
                slot["ids"].append(t)
                piece = stops.push(detok.push(t))
                if stops.hit is not None and not stop_sent:
                    piece += stops.hit
                    stop_sent = True
                    # Keep reading the rest of the script, as the engine can emit more tokens before STOP lands.
                if piece:
                    yield "piece", piece
            stands = not cancel.is_set()
            if stands and (rest := stops.flush()):
                yield "piece", rest
        finally:
            if not stands:
                del slot["ids"][len(slot["ids"]) - len(added):]
        facts = {"prompt_tokens": len(ids), "completion_tokens": len(added) - len(ids), "stopped": not stands}
        yield "done", {**facts, "tokens": added} if stands else facts
