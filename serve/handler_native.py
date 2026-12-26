"""Native session routes: pager-owned KV export and import under /v1/native."""
from __future__ import annotations

import contextlib
import re
from urllib.parse import parse_qs, urlsplit

from serve.engine.errors import ClientGone, EngineDied, EngineError, NativeRefused
from serve.handler_body import BadBody
from serve.prompt import ContextOverflow

WINDOW_EXCEEDED = "WINDOW_EXCEEDED"
SIZE_MISMATCH = "size mismatch"
NATIVE_STATE_MAX = 2 << 30
OWNER = re.compile(r"[A-Za-z0-9._:-]{1,64}")
# The status of each `error.code`. `state_not_held` is no 404 or 503: the session is there, and its next reply brings the
# state back.
STATUS = {"invalid_request": 400, "bad_request": 400, "window_exceeded": 400, "model_not_found": 404,
          "session_not_found": 404, "session_exists": 409, "size_mismatch": 409, "no_free_slot": 429,
          "state_not_held": 500, "engine_error": 500, "not_supported": 501, "engine_unavailable": 503}


class NativeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class NativeRoutes:
    """Handler methods for `/v1/native/*` and the page's static files."""

    def _static(self, path: str) -> None:
        import os
        from serve.handler import ROOT
        if path.startswith("/fonts/"):
            name = path[len("/fonts/"):]
            f = ROOT / "serve" / "web" / "fonts" / name
            if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                self._json(404, {"error": {"message": "not found"}})
                return
            body, ctype, cache = f.read_bytes(), "font/woff2", "max-age=86400"
        else:
            name = path[len("/web/"):]
            types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                     ".svg": "image/svg+xml", ".png": "image/png", ".webp": "image/webp"}
            f = ROOT / "serve" / "web" / name
            ext = os.path.splitext(name)[1]
            if "/" in name or "\\" in name or ext not in types or not f.is_file():
                self._json(404, {"error": {"message": "not found"}})
                return
            body, ctype, cache = f.read_bytes(), types[ext], "no-cache"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_PUT(self):
        from serve.handler import request_path
        path = request_path(self.path)
        if path.startswith("/v1/native/sessions/") and path.endswith("/state"):
            if not self._authorized():
                return
            return self._native_put_state(path)
        self._json(404, {"error": {"message": "not found"}})

    def do_DELETE(self):
        from serve.handler import request_path
        path = request_path(self.path)
        parts = path.split("/")
        if len(parts) == 5 and parts[1] == "v1" and parts[2] == "native" and parts[3] == "sessions" and parts[4]:
            if not self._authorized():
                return
            return self._native_drop(parts[4])
        self._json(404, {"error": {"message": "not found"}})

    def _native_get(self, path: str):
        try:
            if path == "/v1/native/geometry":
                q = parse_qs(urlsplit(self.path).query)
                model = (q.get("model") or [None])[0]
                return self._json(200, self._native_engine(model).native_geometry(model))
            if path == "/v1/native/sessions":
                return self._json(200, {"sessions": self._native_engine().native_list()})
            parts = path.split("/")
            if len(parts) == 6 and parts[3] == "sessions" and parts[5] == "state":
                with self._native_turn() as engine:
                    blob = engine.native_save(parts[4])
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return
            self._json(404, {"error": {"message": "not found"}})
        except ClientGone:                               # it left while queued
            pass
        except Exception as e:
            self._native_fail(e)

    def _native_post(self, path: str, req: dict):
        try:
            if path == "/v1/native/sessions":
                model = req.get("model")
                n_ctx = req.get("n_ctx", 8192)
                if not isinstance(n_ctx, int) or isinstance(n_ctx, bool) or n_ctx < 1:
                    raise NativeError("invalid_request", "n_ctx: a positive integer")
                owner = req.get("owner")
                if owner is not None and not (isinstance(owner, str) and OWNER.fullmatch(owner)):
                    raise NativeError("invalid_request", "owner: 1 to 64 letters, digits, '.', '_', ':' or '-'")
                with self._native_turn(model) as engine:
                    created = engine.native_create(model, n_ctx, owner)
                return self._json(200, created)
            parts = path.split("/")
            if len(parts) == 6 and parts[3] == "sessions" and parts[5] == "infer":
                return self._json(200, self._native_infer(parts[4], req))
            self._json(404, {"error": {"message": "not found"}})
        except ClientGone:                               # it left while queued
            pass
        except (NativeError, ContextOverflow, ValueError, EngineError, EngineDied) as e:
            self._native_fail(e)

    def _native_drop(self, sid: str):
        try:
            self._native_engine().native_drop(sid)
            self.send_response(204)
            self.end_headers()
        except Exception as e:
            self._native_fail(e)

    def _native_put_state(self, path: str):
        sid = path.split("/")[4]
        try:
            body = self._native_bytes()
        except BadBody as e:
            if e.status in (400, 413):
                return self._native_fail(NativeError("size_mismatch", f"{SIZE_MISMATCH}: truncated"))
            return self._json(e.status, {"error": {"code": "invalid_request", "message": str(e)}})
        try:
            with self._native_turn() as engine:
                engine.native_load(sid, body)
            self.send_response(204)
            self.end_headers()
        except ClientGone:                               # it left while queued
            pass
        except Exception as e:
            self._native_fail(e)

    def _native_bytes(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise BadBody(400, "invalid Content-Length") from None
        if length < 0:
            raise BadBody(400, "invalid Content-Length")
        if length > NATIVE_STATE_MAX:
            raise BadBody(413, "the request body is larger than the native state limit")
        body = self._read(length)
        if len(body) != length:
            raise BadBody(400, "the request body ended before Content-Length bytes arrived")
        return body

    def _native_infer(self, sid: str, req: dict) -> dict:
        prompt = req.get("prompt")
        if not isinstance(prompt, str):
            raise NativeError("invalid_request", "prompt: a string")
        max_tokens = req.get("max_tokens", 128)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise NativeError("invalid_request", "max_tokens: a positive integer")
        stop = req.get("stop")
        if stop is not None and not isinstance(stop, str):
            raise NativeError("invalid_request", "stop: a string, or omitted")
        temperature = req.get("temperature", 0)
        with self._native_turn() as engine:
            return engine.native_infer(sid, prompt, max_tokens, stop, temperature, tok=self.svc.tok)

    @contextlib.contextmanager
    def _native_turn(self, model=None):
        """The engine to this command, in line with the chats; ClientGone when its client leaves while it waits."""
        engine = self._native_engine(model)
        try:
            with self.svc.native_turn(self._client_cancel()):
                yield engine
        finally:
            self.watch_done.set()

    def _native_service(self, model=None):
        router = getattr(self.server, "router", None)
        if router is None:
            raise NativeError("engine_unavailable", "no model is loaded")
        svc = router.shown() if not model else (router.service_for(model) or router.shown())
        if svc is None:
            raise NativeError("model_not_found", "model not found")
        self.svc = svc
        return svc

    def _native_engine(self, model=None):
        engine = getattr(self._native_service(model), "engine", None)
        if engine is None or not hasattr(engine, "native_create"):
            raise NativeError("not_supported", "this engine has no native session API")
        return engine

    def _native_fail(self, e: Exception):
        """The answer to a failed request: `error.code` names the reason, and STATUS gives its status."""
        msg = str(e)
        if isinstance(e, (NativeError, NativeRefused)):
            code = e.code
        elif isinstance(e, EngineDied):
            code = "engine_unavailable"
        else:
            code = "window_exceeded" if isinstance(e, ContextOverflow) else "engine_error"
        if code == "engine_error" and (WINDOW_EXCEEDED in msg or "context_overflow" in msg or "exceed" in msg.lower()):
            code = "window_exceeded"
        if code == "window_exceeded" and not msg.startswith(f"{WINDOW_EXCEEDED}: "):
            msg = f"{WINDOW_EXCEEDED}: {msg}"
        status = STATUS.get(code, 500)
        self._json(status, {"error": {"type": "server_error" if status >= 500 else "invalid_request_error",
                                      "code": code, "message": msg}})
