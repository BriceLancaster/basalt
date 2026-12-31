# The API reference

The server answers its own API's OpenAPI 3.1 document at `/openapi.json`, and renders it at `/docs` (Swagger UI)
and `/redoc` (ReDoc). The pages ask a CDN for their UI and this process for the document, by a relative URL: a
server behind a proxy prefix serves all three, and an offline server still serves `/openapi.json` (the two pages
then have no UI to draw). The browser checks the scripts and stylesheet against the SHA-384 hashes in
`serve/api/openapi.py`. When updating a UI version, refresh its hashes from the matching npm package and
check that both pages still render.

- The document names the generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/messages` and
  `/v1/messages/count_tokens`, `/v1/responses`), the model list (`/v1/models`, `/v1/models/{model}`), the
  tokenizer (`/tokenize`, `/detokenize`), the server's own figures (`/health`, `/metrics`, `/props`, `/slots`,
  `/status`, `/v1/status`) and the controls (`/v1/load`, `/v1/unload`, `/sleep`, `/wake`, `/pause`, `/v1/vram`,
  `/v1/trace`, `/v1/cache/clear`, `/v1/answer_now`), with the llama.cpp and KoboldCpp compatibility routes
  (`/apply-template`, `/api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/tokencount`).
- On `/v1/responses`, replayed `compaction` or `context_compaction` snapshots leave one
  `[Compacted context unavailable]` notice in the system prompt. Send readable conversation items too.
  A snapshot alone returns HTTP 400.
- A `system` or `developer` message after the first keeps its role and its place on Muse Glimmer and Mistral 5 Nano,
  whose prompt formats take a system turn anywhere. On the other models it is sent as a user message in its place, and so
  is one that holds a picture.
- On `/v1/messages` and `/v1/messages/count_tokens`, tools with `defer_loading: true` stay out of the prompt
  prefix. A client-side search returns `{"type": "tool_reference", "tool_name": "read_file"}` blocks inside
  `tool_result.content`. Keep the deferred definitions in `tools` on later turns so each search result can
  include the matching schemas. Expanded references together may take up to 64 MiB per request.
  The grammar and reply parser use the full tool list.
- `/v1/messages/count_tokens` counts visual tokens using the same encoder and image access rules as
  `/v1/messages`. A count with images can load the model and reads the images. A text-only count needs
  no model load. Neither generates a reply.
- `POST /pause` refuses new inference and load requests with 503 and `Retry-After`. Existing requests continue, and health
  and status remain available. Send `{"unload": true}` to release loaded models too. If the response says `"unload": "busy"`,
  retry after requests drain. A successful server-wide `POST /wake` resumes admission.
- To serialize requests for one conversation on a batched engine, send `x-session-conversations: 1` alongside
  a stable session identifier such as `x-opencode-session-id`. This also applies to raw completions and Kobold
  generation. Give independent workers distinct identifiers to let them run concurrently.
- A session identifier also pins Muse Glimmer's `Current date:` line: the date of the session's first render is
  kept for the session, so the prompt prefix survives midnight. An explicit `chat_template_kwargs.current_date`
  wins and becomes the pin; a request with no session identity uses the current date each render.
- Streaming is described per route: `stream: true` answers `text/event-stream`, each API in its own event shape.
- Authentication follows the server's `--api-key`: `Authorization: Bearer KEY` or `x-api-key`. The document and
  the two pages need no key; they carry none of the server's state.
- Basalt's fields beyond OpenAI's (the reasoning effort tiers, `thinking`, `repetition_penalty`,
  `penalty_last_n`, `session_id`) are named in each request's schema and kept where the model takes them.
- The three routes answer on both listeners of `--web-port`, as `/health` does: the API's documentation belongs
  to the API's port.
- `/v1/native/sessions` creates an isolated session (`POST` with `model` and `n_ctx`). `POST .../infer` continues
  that session from its own tokens, without the conversation cache; an empty session's first prompt gets the pack's
  opening token, as [raw completions](configuration/sampling.md) do. `GET` and `PUT .../state` export and import
  the opaque `BSLTKV01` image, 32 GiB at most either way. `DELETE` drops the session. `GET /v1/native/geometry?model=` reports measured
  geometry: `kv_bytes_per_token`, how many sessions fit at once (`slots`) and the largest `n_ctx` (`window`). Its
  `infer` names what `.../infer` can do: `sampling`, `stream`, `tokens`.
- `.../infer` takes `prompt` (a string, or a list of token ids), `max_tokens`, `stop` and the
  [sampling fields](configuration/sampling.md) of `/v1/completions`; without a `temperature` it is greedy. It answers
  `text`, `prompt_tokens`, `completion_tokens` and `stopped`, and with `return_tokens` the ids the session gained as `tokens`.
- With `stream` a reply comes as server-sent events: `{"text": ...}` for each piece, then `{"done": true, ...}` with the
  other fields, or `{"error": ...}`. A request refused before the first piece has a plain answer with its own status.
- `POST .../stop` ends the session's running or waiting reply, and so does a client that leaves. The session is then as it
  was before that request, and the answer says `"stopped": true`.
- `POST .../tokens` with `{"tokens": [...]}` replaces what a session holds, for example with the ids that replies
  returned. The next `infer` reads them.
- An image belongs to the model it was exported from, named by the SHA-256 of each section that the `.basalt` file's
  table records: it imports after the file was moved, renamed or split, and not into another model. The KV format, the
  `n_ctx` and the image's format version must match too. Its bytes are checked against their checksums as they are read.
- `POST .../save` and `.../load` with `{"file": "NAME"}` do the same with a file in the geometry's `state_dir`, a folder in the
  model cache folder: a client on the same machine keeps its images there, and nothing is copied over HTTP. A save replaces
  the file once the new image is whole; a load leaves it. Removing the files is the client's work.
- Where the model's cells can be read in place (Flash-Next and Qwen4-35B-A3B on one card), a save and a load keep 16 MiB of
  them in RAM at a time. Another model's are copied to RAM once.
- `GET /v1/native/sessions` lists the sessions the engine holds, each with its `n_ctx`, its `tokens` and its `owner`:
  the label its `POST` gave, 1 to 64 letters, digits, `.`, `_`, `:` or `-`, or null.
- A native error has an `error.code`: `invalid_request` and `window_exceeded` (400, the message includes
  `WINDOW_EXCEEDED`), `session_not_found` and `model_not_found` (404), `size_mismatch` for a refused import (409),
  `state_too_large` for an image past the limit (413), `ram_short` and `disk_short` when a save or a load does not fit (507;
  the session and the image stay as they were),
  `no_free_slot` (429), `state_not_held` and `engine_error` (500), `engine_unavailable` (503).
- Creating, continuing, exporting and importing a session wait in line with the chats, until the engine runs nothing
  else; a client that leaves while it waits gives up its place.
  A chat may run in a session's slot in between. The engine then keeps the session's state in RAM and continues or
  exports from there. With RAM short the next `infer` reads the session's tokens again, and an export before it fails.

`serve/tests/test_openapi.py` holds the routes the document must name, so a route added without a word in the
document fails a test.
