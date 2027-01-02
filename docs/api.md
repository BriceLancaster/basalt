# The API reference

The server answers its own API's OpenAPI 3.1 document at `/openapi.json`, and renders it at `/docs` (Swagger UI)
and `/redoc` (ReDoc). The pages ask a CDN for their UI and this process for the document, by a relative URL: a
server behind a proxy prefix serves all three, and an offline server still serves `/openapi.json` (the two pages
then have no UI to draw). The browser checks the scripts and stylesheet against the SHA-384 hashes in
`serve/api/openapi.py`. When updating a UI version, refresh its hashes from the matching npm package and
check that both pages still render.

- The document names the generation routes (`/v1/chat/completions`, `/v1/completions`, `/v1/completions/stream`,
  `/v1/messages` and `/v1/messages/count_tokens`, `/v1/responses`), the model list (`/v1/models`, `/v1/models/{model}`), the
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
- On `/v1/messages`, set `"is_error": true` on a failed `tool_result`. The model sees `[tool error]`
  before the result, including any pictures. Omitting the flag or setting it to `false` leaves the result unchanged.
- On `/v1/messages` and `/v1/messages/count_tokens`, tools with `defer_loading: true` stay out of the prompt
  prefix. A client-side search returns `{"type": "tool_reference", "tool_name": "read_file"}` blocks inside
  `tool_result.content`. Keep the deferred definitions in `tools` on later turns so each search result can
  include the matching schemas. Expanded references together may take up to 64 MiB per request.
  The grammar and reply parser use the full tool list.
- A [video part](running.md#video) can set `timestamp_offset` to the clip's start time in seconds (finite,
  nonnegative, default 0). With `"timestamp_offset": 450`, a group at 3 seconds is labelled 453 seconds in the
  prompt. Sampling and cached video embeddings are unchanged.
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
- `POST /v1/completions/stream` is a streaming-input session: its NDJSON body's first line is the request
  object, and every line after is one input chunk (`{"prompt": text}` or `{"prompt_tokens": [ids]}`, optionally
  with `"sampling"` overrides or a `"max_tokens"` cap). The body is read as it arrives - chunked or by
  `Content-Length` - and each chunk continues the session's context while the session generates; the body's
  end ends the input. A chunk's sampling overrides apply to that chunk alone. The same sampler limits
  and `--more-samplers` setting as on `/v1/completions` apply. A bad override ends the session before
  that chunk generates, with HTTP 400 before the answer starts or an error event after it starts.
  Each chunk uses the first non-null cap in this order: the chunk's `max_tokens`,
  its `sampling.max_new`, then the request's cap. The cap must be an integer of at least -1. With no
  cap, or with a cap of 0 or -1, the reply can use the space left after all inputs and previous replies.
  The answer streams as SSE (`{"chunk": i, "text": ...}` per piece, `{"chunk": i, "done": ...}`
  at each chunk's end, `{"done": ...}` for the session); `"stream": false` answers the whole session as one
  JSON object. A session runs raw, as `/v1/completions` does: no chat template, no tool parsing. A token-id
  session (`prompt_tokens`) takes no string `stop`: a stop can cut a token, and the session continues with
  token ids, which cannot represent that prefix exactly - such a request is refused. The model's own end
  tokens still end each chunk, and text sessions take string stops as `/v1/completions` does.

  ```bash
  { printf '%s\n' '{"max_tokens": 64}'
    printf '%s\n' '{"prompt": "The capital of France is"}'
    printf '%s\n' '{"prompt": " and its largest city is"}'
  } | curl -N -X POST http://127.0.0.1:8080/v1/completions/stream \
        -H 'Content-Type: application/x-ndjson' -H "Authorization: Bearer $KEY" --data-binary @-
  # data: {"chunk": 0, "text": "..."} per piece, {"chunk": 0, "done": {...}} at the chunk's end,
  # {"done": {...}} for the session, data: [DONE] last. curl sends stdin whole (Content-Length);
  # the chunks continue the session either way. A client that streams the body (chunked) instead
  # feeds the session while it runs - the route reads both encodings alike.
  ```
- When `max_tokens` cuts off a tool call, the server leaves partial streamed arguments open. Check the finish reason
  before running a tool. The arguments may already be valid JSON when the stream ends before the call's closing marker.
  A truncated reply ends with `length` (`max_tokens` on `/v1/messages`, `incomplete` on `/v1/responses`).
  A non-streaming reply omits the unfinished call.
- Authentication follows the server's `--api-key`: `Authorization: Bearer KEY` or `x-api-key`. The document and
  the two pages need no key; they carry none of the server's state.
- On `/v1/chat/completions`, `/v1/responses`, `/v1/messages` and `/v1/messages/count_tokens`, an image part may
  name a `uuid`. On Responses use `input_image` in a message or in a function or custom tool's output.
  Send its data or URL on the first request. Later requests may send `{"type":"image_url","image_url":null,"uuid":"frame-1"}`.
  This also works for an image in a tool result's content.
  With an API key the references belong to that key. Without a key, save the response's
  `X-Basalt-Image-Session` header and send it on later requests. Knowing an image UUID alone grants no access.
  The server retains up to 64 images and 64 MiB per loaded service in an LRU. A retained UUID always names its
  original pixels, including when a client resends different data; give a changed frame a new UUID.
  One request may resolve at most 64 MiB of UUID image bytes, counting each repeated reference.
  Eviction or a server restart makes a reference return HTTP 400 with `Cache miss for image at index N but data
  is not provided.` Resend the image data in that case. Image file and URL access checks apply on upload.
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
