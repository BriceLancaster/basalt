"""Native session routes: pager-owned KV export and import under /v1/native."""
from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import tempfile
import time
from errno import ENOSPC
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from serve.engine.errors import ClientGone, EngineDied, EngineError, NativeRefused
from serve.handler_body import BadBody
from serve.prompt import ContextOverflow

WINDOW_EXCEEDED = "WINDOW_EXCEEDED"
SIZE_MISMATCH = "size mismatch"
NATIVE_STATE_MAX = 32 << 30                     # one session image, exported or imported
COPY_BYTES = 1 << 20
DISK_ROOM = 256 << 20                           # left free beside an image
TEMP_PREFIX = "basalt-ns-"
TEMP_MAX_AGE_S = 3600.0                         # an unfinished image this old is one that a stopped server left
STATE_NAME = re.compile(r"(?!basalt-ns-)[A-Za-z0-9_-][A-Za-z0-9._-]{0,199}")
OWNER = re.compile(r"[A-Za-z0-9._:-]{1,64}")
# The status of each `error.code`. `state_not_held` is no 404 or 503: the session is there, and its next reply brings the
# state back.
STATUS = {"invalid_request": 400, "bad_request": 400, "window_exceeded": 400, "model_not_found": 404,
          "session_not_found": 404, "session_exists": 409, "size_mismatch": 409, "state_too_large": 413,
          "no_free_slot": 429, "state_not_held": 500, "engine_error": 500, "not_supported": 501,
          "engine_unavailable": 503, "ram_short": 507, "disk_short": 507}


class NativeError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# What `.../infer` does beyond a whole greedy reply to a text. An older server ignores the fields instead of refusing them.
INFER_CAN = ["sampling", "stream", "tokens"]


class NativeReply:
    """A reply that was asked for and is not finished: what ends it, and whether `POST .../stop` did."""

    def __init__(self, sid: str, cancel):
        self.sid, self.cancel, self.stop_asked = sid, cancel, False


def token_ids(value) -> bool:
    return (isinstance(value, list) and bool(value)
            and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in value))


def check_state_size(size: int) -> None:
    """Refuses an image past NATIVE_STATE_MAX, on its way out as on its way in: what is exported can be imported."""
    if size > NATIVE_STATE_MAX:
        raise NativeError("state_too_large", f"the session image takes {size} bytes, more than the {NATIVE_STATE_MAX} "
                                             "an export or import may hold")


def state_dir() -> Path:
    """The folder of the session images: in the model cache folder, which is on a disk where the system's temporary folder may
    be RAM. The temporary folder stands in when that one cannot be made."""
    from serve.engine.modelfile import cache_root
    folder = cache_root() / "native-sessions"
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError:
        return Path(tempfile.gettempdir())
    return folder


@contextlib.contextmanager
def state_file():
    """The path of an empty file for one session image, removed at the end where it still is."""
    folder = state_dir()
    for old in folder.glob(TEMP_PREFIX + "*"):
        with contextlib.suppress(OSError):
            if time.time() - old.stat().st_mtime > TEMP_MAX_AGE_S:
                old.unlink()
    fd, path = tempfile.mkstemp(prefix=TEMP_PREFIX, dir=folder)
    os.close(fd)
    try:
        yield path
    finally:
        with contextlib.suppress(OSError):
            os.remove(path)


def named_state(req: dict) -> Path:
    """The file in state_dir() that a request names."""
    name = req.get("file")
    if not isinstance(name, str) or not STATE_NAME.fullmatch(name):
        raise NativeError("invalid_request", "file: a name of letters, digits, '.', '_' or '-', with no folder")
    return state_dir() / name


class NativeRoutes:
    """Handler methods for `/v1/native/*` and the page's static files."""

    def _static(self, path: str) -> None:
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
                geometry = self._native_engine(model).native_geometry(model)
                return self._json(200, {**geometry, "state_dir": str(state_dir()), "infer": INFER_CAN})
            if path == "/v1/native/sessions":
                return self._json(200, {"sessions": self._native_engine().native_list()})
            parts = path.split("/")
            if len(parts) == 6 and parts[3] == "sessions" and parts[5] == "state":
                return self._native_get_state(parts[4])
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
            if len(parts) == 6 and parts[3] == "sessions" and parts[5] in ("save", "load"):
                return self._json(200, (self._native_save_file if parts[5] == "save" else self._native_load_file)(parts[4], req))
            if len(parts) == 6 and parts[3] == "sessions" and parts[5] == "infer":
                return self._native_infer(parts[4], req)
            if len(parts) == 6 and parts[3] == "sessions" and parts[5] in ("stop", "tokens"):
                if parts[5] == "stop":
                    self._native_stop(parts[4])
                else:
                    self._native_set_tokens(parts[4], req)
                self.send_response(204)
                return self.end_headers()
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

    def _native_get_state(self, sid: str):
        with state_file() as path:
            with self._native_turn() as engine:
                engine.native_save(sid, path)
            size = os.path.getsize(path)
            check_state_size(size)
            with open(path, "rb") as f:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                shutil.copyfileobj(f, self.wfile, COPY_BYTES)

    def _native_save_file(self, sid: str, req: dict) -> dict:
        """A session's image into the file the request names, which holds the whole new image or what it held before."""
        name = named_state(req)
        try:
            with state_file() as path:
                with self._native_turn() as engine:
                    engine.native_save(sid, path)
                size = os.path.getsize(path)
                check_state_size(size)
                os.replace(path, name)
        except OSError as e:
            raise NativeError("disk_short" if e.errno == ENOSPC else "engine_error", str(e)) from None
        return {"file": name.name, "bytes": size}

    def _native_load_file(self, sid: str, req: dict) -> dict:
        """The image in the file the request names into a session; the file stays."""
        name = named_state(req)
        try:
            size = name.stat().st_size
        except OSError:
            raise NativeError("invalid_request", f"file: no {name.name} in {name.parent}") from None
        check_state_size(size)
        with self._native_turn() as engine:
            engine.native_load(sid, str(name))
        return {"file": name.name, "bytes": size}

    def _native_put_state(self, path: str):
        sid = path.split("/")[4]
        try:
            with state_file() as image:
                self._native_body_to(image)
                with self._native_turn() as engine:
                    engine.native_load(sid, image)
            self.send_response(204)
            self.end_headers()
        except BadBody as e:
            if e.status == 400:
                return self._native_fail(NativeError("size_mismatch", f"{SIZE_MISMATCH}: truncated"))
            self._json(e.status, {"error": {"code": "invalid_request", "message": str(e)}})
        except ClientGone:                               # it left while queued
            pass
        except Exception as e:
            self._native_fail(e)

    def _native_body_to(self, path: str) -> None:
        """The request body into the file at `path`."""
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise BadBody(400, "invalid Content-Length") from None
        if length < 0:
            raise BadBody(400, "invalid Content-Length")
        free = shutil.disk_usage(os.path.dirname(path)).free
        if length > NATIVE_STATE_MAX or length + DISK_ROOM > free:
            self._drain_body()
        check_state_size(length)
        if length + DISK_ROOM > free:
            raise NativeError("disk_short", f"the disk is short for the session image: it takes {length} bytes, and {free} "
                                            "are free")
        with open(path, "wb") as f:
            while length > 0:
                piece = self._read(min(length, COPY_BYTES))
                if not piece:
                    raise BadBody(400, "the request body ended before Content-Length bytes arrived")
                f.write(piece)
                length -= len(piece)

    def _native_infer(self, sid: str, req: dict) -> None:
        """Continues a session, answered whole or, with `stream`, as server-sent events. A reply whose client leaves, or that
        `POST .../stop` ends, is undone."""
        svc = self._native_service()
        prompt, max_tokens, stop = req.get("prompt"), req.get("max_tokens", 128), req.get("stop")
        if not isinstance(prompt, str) and not token_ids(prompt):
            raise NativeError("invalid_request", "prompt: a string or a list of token ids")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise NativeError("invalid_request", "max_tokens: a positive integer")
        if stop is not None and not isinstance(stop, str):
            raise NativeError("invalid_request", "stop: a string, or omitted")
        try:
            sampling = self._sampling_from_raw(req, kobold=False)
        except ValueError as e:
            raise NativeError("invalid_request", str(e)) from None
        reply = NativeReply(sid, self._client_cancel())
        svc.native_replies.append(reply)
        stream, with_tokens, text = bool(req.get("stream")), bool(req.get("return_tokens")), []
        try:
            with self._native_turn() as engine:
                if isinstance(prompt, str):
                    if prompt and svc.text_start and any(s["session_id"] == sid and not s["tokens"]
                                                         for s in engine.native_list()):
                        prompt = svc.raw_text(prompt)
                    prompt = svc.tok.encode(prompt, parse_special=True)
                if not prompt:
                    raise NativeError("invalid_request", "prompt: it has no tokens")
                with contextlib.closing(engine.native_infer(sid, prompt, max_tokens, stop, sampling, reply.cancel,
                                                            svc.tok)) as events:
                    for kind, x in events:
                        if kind == "piece" and not stream:
                            text.append(x)
                        elif kind == "piece":
                            self._native_event({"text": x})
                        elif kind == "ping" and stream:
                            self._native_event(None)
                        elif kind == "done":
                            done = x
        except ClientGone:                               # it left, or was stopped, while it waited for its turn
            if not reply.stop_asked:
                raise
            done = {"prompt_tokens": 0, "completion_tokens": 0, "stopped": True}
        except OSError:                                  # it left while it was written to
            raise ClientGone from None
        except Exception as e:
            if not self.sse_open:
                raise
            return self._native_event(self._native_error(e)[1])
        finally:
            svc.native_replies.remove(reply)
        if not with_tokens:
            done.pop("tokens", None)
        if stream:
            return self._native_event({"done": True, **done})
        self._json(200, {"text": "" if done["stopped"] else "".join(text), **done})

    def _native_event(self, event: dict | None) -> None:
        """One event of a streamed reply, None for a sign of life. The first sends the headers: a request refused before it
        has a plain answer with its own status."""
        self._sse()
        self.wfile.write(b": keep-alive\n\n" if event is None else b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.flush()

    def _native_stop(self, sid: str) -> None:
        for reply in list(self._native_service().native_replies):
            if reply.sid == sid:
                reply.stop_asked = True
                reply.cancel.set()

    def _native_set_tokens(self, sid: str, req: dict) -> None:
        ids = req.get("tokens")
        if ids != [] and not token_ids(ids):
            raise NativeError("invalid_request", "tokens: a list of token ids")
        with self._native_turn() as engine:
            engine.native_tokens(sid, ids)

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
        self._json(*self._native_error(e))

    def _native_error(self, e: Exception) -> tuple[int, dict]:
        """The answer to a failed request: `error.code` names the reason, and STATUS gives its status."""
        msg = str(e)
        if isinstance(e, (NativeError, NativeRefused)):
            code = e.code
        elif isinstance(e, EngineDied):
            code = "engine_unavailable"
        elif isinstance(e, OSError) and e.errno == ENOSPC:
            code = "disk_short"
        else:
            code = "window_exceeded" if isinstance(e, ContextOverflow) else "engine_error"
        if code == "engine_error" and (WINDOW_EXCEEDED in msg or "context_overflow" in msg or "exceed" in msg.lower()):
            code = "window_exceeded"
        if code == "window_exceeded" and not msg.startswith(f"{WINDOW_EXCEEDED}: "):
            msg = f"{WINDOW_EXCEEDED}: {msg}"
        status = STATUS.get(code, 500)
        return status, {"error": {"type": "server_error" if status >= 500 else "invalid_request_error",
                                  "code": code, "message": msg}}
