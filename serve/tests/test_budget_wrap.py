"""A thinking budget on the text path: the pass that reaches it ends on the budget's token, so the next pass extends what
the engine holds (the engine decodes whole windows and cannot take back a token it has written)."""
import http.client
import json
import threading
import unittest
from pathlib import Path

from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.models.mistral5 import ARGS, CALL, EOS, THINK, THINK_END, Mistral5
from serve.prompt import CTX_SLACK, PromptText
from serve.service_core import WRAP_SOFT_MAX
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
CTX = 2048                                  # small: a run to the context is one pass of a few thousand tokens


class WindowEngine(MockEngine):
    """Tokenizes text prompts like the engine (one token per byte; `clip` cuts the cap to the context's room), thinks
    THOUGHT and answers, and writes WINDOW tokens at a time: a window is decoded before its first token is out, so a
    consumer that stops mid-window leaves the engine holding the whole window. `stop_soon` ends the pass at a window's
    end with its tokens out. Each pass records (prompt, what the engine holds after it)."""
    THOUGHT = "Weighing each option in turn. " * 40
    ANSWER = "The answer is 4."
    WINDOW = 7
    takes_text = True

    def __init__(self, tok, soft=True):
        super().__init__(tok, "x", max_context=CTX)
        self.passes = []
        self.continuations = []
        self.soft = soft

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        if isinstance(ids, PromptText):
            n = len(ids.ids())
            self.counted = n
            if ids.clip:
                max_new = min(max_new, CTX - CTX_SLACK - n)
            elif max_new > CTX - CTX_SLACK - n:
                raise ValueError(ids.explain(f"context_overflow prompt={n} max_new={max_new} context={CTX}: too long"))
            ids.set_counted(n, max_new)
            yield None
            ids = ids.ids()
        else:
            self.continuations.append(ProcessEngine.sampling_keys(sampling or {}).split())
        prompt = list(ids)
        text = self.tok.decode(prompt)
        if text.endswith("</think>\n\n"):
            out = self.ANSWER
        else:
            said = text.split("<think>\n")[-1] if "<think>\n" in text else ""
            full = self.THOUGHT + "</think>\n\n" + self.ANSWER
            out = full[len(said):] if full.startswith(said) else full
        toks = (self.tok.encode(out) + self.tok.encode("<|im_end|>", parse_special=True))[:max_new]
        record = [prompt, list(prompt)]
        self.passes.append(record)
        soft = stop_soon if self.soft else None
        for w in range(0, len(toks), self.WINDOW):
            window = toks[w:w + self.WINDOW]
            record[1] = prompt + toks[:w + len(window)]        # decoded before any of it is out
            for t in window:
                if cancel.is_set():
                    return
                yield t
            if soft is not None and soft.is_set():
                return


class HardEngine(WindowEngine):
    """The same engine without `stop_soon`."""
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        yield from WindowEngine.generate(self, ids, max_new, sampling, cancel, embeddings, session)


class BudgetWrap(unittest.TestCase):
    def start(self, engine):
        tok = ByteTokenizer()
        self.engine = engine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def chat(self, stream=False, **kw):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=20)
        try:
            body = {"model": "basalt", "messages": [{"role": "user", "content": "two plus two?"}], "stream": stream, **kw}
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            text = r.read().decode()
            return r.status, (text if stream and r.status == 200 else json.loads(text))
        finally:
            c.close()

    def assert_extends(self):
        """Every pass after the first starts with all the engine held after the one before (gap >= 0)."""
        passes = self.engine.passes
        self.assertGreaterEqual(len(passes), 2, "the budget closed the thinking in a second pass")
        for (_, held), (prompt, _) in zip(passes, passes[1:]):
            self.assertGreaterEqual(len(prompt) - len(held), 0, "the next prompt is shorter than the engine's state")
            self.assertEqual(prompt[:len(held)], held, "the next prompt extends what the engine holds")

    def thinking(self, msg):
        """The model's thinking, without the server's closing text: the bare close's newline or the wrap-up sentence."""
        said = msg["reasoning_content"]
        wrap, close = self.svc.dialect.reasoning_wrap_up, self.svc.dialect.reasoning_close
        if wrap and wrap.endswith(close):
            kept = wrap[:-len(close)] + "\n"          # the sentence, plus the close's newline the reply keeps
            if said.endswith(kept):
                return said[:-len(kept)]
        return said[:-1] if said.endswith("\n") else said

    def test_the_first_pass_stops_on_the_budget_token(self):
        self.start(WindowEngine)
        budget = 150 - self.svc.wrap_up_cost()                  # answer room auto: half the cap less the wrap-up
        self.assertNotEqual(budget % WindowEngine.WINDOW, 0)    # not a window multiple
        code, b = self.chat(max_tokens=300)
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(self.thinking(msg), WindowEngine.THOUGHT[:budget])
        self.assertEqual(msg["content"], WindowEngine.ANSWER)
        self.assertEqual(len(self.engine.passes[0][1]) - len(self.engine.passes[0][0]), budget, "the pass was capped")
        self.assertTrue(self.engine.continuations)
        self.assertTrue(all("clip=1" not in keys for keys in self.engine.continuations))
        self.assert_extends()

    def test_bare_close_does_not_inject_a_sentence_or_reserve_its_tokens(self):
        self.start(WindowEngine)
        self.svc.reasoning_wrap_up_mode = "bare"
        self.assertEqual(self.svc.wrap_up_cost(), 0)
        code, reply = self.chat(max_tokens=300)
        self.assertEqual(code, 200, reply)
        message = reply["choices"][0]["message"]
        self.assertEqual(self.thinking(message), WindowEngine.THOUGHT[:150])
        self.assertEqual(message["content"], WindowEngine.ANSWER)
        next_prompt = self.svc.tok.decode(self.engine.passes[-1][0])
        self.assertIn("</think>", next_prompt)
        self.assertNotIn("I have thought about this long enough", next_prompt)
        self.assert_extends()

    def test_a_clipped_cap_stops_soon_and_keeps_the_window(self):
        # no max_tokens: the engine clips the cap to the context's room, the budget follows the clipped cap, and the
        # pass the budget does not cap stops at the end of its window with every written token kept
        self.start(WindowEngine)
        self.engine.THOUGHT = WindowEngine.THOUGHT * 5
        code, b = self.chat()
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(msg["content"], WindowEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")
        self.assertTrue(self.engine.continuations)
        self.assertTrue(all("clip=1" in keys for keys in self.engine.continuations))
        self.assert_extends()

    def test_a_cap_over_the_context_is_a_400_before_any_token(self):
        # the first pass asks the engine for the thinking budget only, which fits; the whole cap does not
        self.start(WindowEngine)
        for stream in (False, True):
            with self.subTest(stream=stream):
                code, b = self.chat(stream=stream, max_tokens=CTX - 200)
                self.assertEqual(code, 400, b)
                self.assertIn("exceeds the context window", b["error"]["message"])
                self.assertEqual(self.engine.passes, [], "no token was decoded")

    def clipped_budget(self):
        return self.svc.answer_budget({}, CTX - CTX_SLACK - self.engine.counted, None)

    def test_a_small_answer_room_is_not_spent_on_the_window(self):
        # a fixed answer room smaller than what a soft stop may keep: the wrap stops at the budget
        self.start(WindowEngine)
        self.engine.THOUGHT = WindowEngine.THOUGHT * 5
        self.engine.WINDOW = 50
        self.svc.answer_room = 40
        code, b = self.chat()
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        self.assertEqual(self.thinking(msg), self.engine.THOUGHT[:self.clipped_budget()])
        self.assertEqual(msg["content"], WindowEngine.ANSWER)
        self.assertEqual(b["choices"][0]["finish_reason"], "stop")

    def test_a_soft_wrap_keeps_at_most_its_bound_past_the_budget(self):
        self.start(WindowEngine)
        self.engine.THOUGHT = WindowEngine.THOUGHT * 5
        self.engine.WINDOW = 80                                 # an engine that stops only after many tokens
        code, b = self.chat()
        self.assertEqual(code, 200, b)
        msg = b["choices"][0]["message"]
        budget, kept = self.clipped_budget(), len(self.thinking(msg))
        self.assertTrue(budget < kept <= budget + WRAP_SOFT_MAX, (budget, kept))
        self.assertEqual(msg["content"], WindowEngine.ANSWER)

    def test_soft_stops_need_no_live_tracker(self):
        self.start(WindowEngine)
        self.engine.THOUGHT = WindowEngine.THOUGHT * 5
        events = list(self.svc.run(PromptText(self.svc.tok, self.svc.render_text(
            [{"role": "user", "content": "two plus two?"}], None, {})[0], clip=True), True, None, CTX - CTX_SLACK, {},
            threading.Event()))
        self.assertTrue(any(k == "done" for k, _ in events))
        self.assert_extends()

    def test_without_stop_soon_the_clipped_cap_still_answers(self):
        self.start(HardEngine)
        self.engine.THOUGHT = WindowEngine.THOUGHT * 5
        code, b = self.chat()
        self.assertEqual(code, 200, b)
        self.assertEqual(b["choices"][0]["message"]["content"], WindowEngine.ANSWER)


class MistralTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + [EOS, THINK, THINK_END, CALL, ARGS]


class LateStopEngine(MockEngine):
    """Mistral 5: writes [THINK] itself, one token a window. A soft stop reaches it before the next window or `late`
    windows after it, as the timing between the server and the engine has it."""
    THOUGHT = "Weighing each option in turn. " * 200
    ANSWER = "The answer is 4."
    takes_text = True

    def __init__(self, tok, late):
        super().__init__(tok, "x", max_context=CTX)
        self.late, self.caps = late, []
        self.reply = THINK + self.THOUGHT + THINK_END + self.ANSWER + EOS

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        if isinstance(ids, PromptText):
            self.counted = len(ids.ids())
            if ids.clip:
                max_new = min(max_new, CTX - CTX_SLACK - self.counted)
            ids.set_counted(self.counted, max_new)
            yield None
            ids = ids.ids()
        self.caps.append(max_new)
        said = self.tok.decode(list(ids)).split("[/INST]")[-1]      # what the reply holds so far
        out = self.reply[len(said):] if self.reply.startswith(said) else self.ANSWER + EOS
        late = self.late
        for t in self.tok.encode(out, parse_special=True)[:max_new]:
            if stop_soon is not None and stop_soon.is_set():
                if late == 0:
                    return
                late -= 1
            if cancel.is_set():
                return
            yield t


class MistralBudget(unittest.TestCase):
    def ask(self, late, fit=False, reply=None, **kw):
        tok, dialect = MistralTokenizer(), Mistral5()
        engine = LateStopEngine(tok, late)
        engine.reply = reply or engine.reply
        svc = Service(engine, tok, dialect.template(None), dialect=dialect, fit_max_tokens=fit)
        httpd = serve(svc, port=0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=20)
            body = {"model": "m5", "messages": [{"role": "user", "content": "two plus two?"}], **kw}
            c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            reply = json.loads(r.read())
            c.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertEqual(r.status, 200, reply)
        return reply["choices"][0]["message"], engine

    def test_the_cut_does_not_depend_on_when_a_stop_arrives(self):
        for name, kw in (("cap", {"max_tokens": 200}), ("cap, fitted", {"max_tokens": 200, "fit": True}),
                         ("budget", {"max_tokens": 400, "reasoning_budget_tokens": 50}),
                         ("budget, no cap", {"reasoning_budget_tokens": 50})):
            with self.subTest(name):
                (first, engine), (second, _) = self.ask(0, **kw), self.ask(1, **kw)
                budget = kw.get("reasoning_budget_tokens", 100)
                self.assertEqual(engine.caps[0], budget, "the pass is capped at the budget")
                self.assertEqual(first["reasoning_content"], LateStopEngine.THOUGHT[:budget - 1])   # [THINK] is the first
                self.assertEqual(first["content"], LateStopEngine.ANSWER)
                self.assertEqual(first, second)

    def test_a_reply_past_the_capped_pass_goes_on_whole(self):
        # no thinking at all, and a call the capped pass cuts: the next pass goes on with nothing inserted
        long = "Four, as two and two make it. " * 5
        message, engine = self.ask(0, reply=long + EOS, max_tokens=400, reasoning_budget_tokens=50)
        self.assertEqual((message["content"], message.get("reasoning_content") or ""), (long, ""))
        self.assertEqual(engine.caps, [50, 350])
        tools = [{"type": "function", "function": {"name": "search", "parameters": {
            "type": "object", "properties": {"q": {"type": "string"}}}}}]
        call = THINK + "Look it up." + THINK_END + CALL + "search" + ARGS + '{"q": "' + "two plus two " * 5 + '"}'
        message, engine = self.ask(0, reply=call + EOS, max_tokens=400, reasoning_budget_tokens=50, tools=tools)
        self.assertEqual(message["reasoning_content"], "Look it up.")
        self.assertEqual([json.loads(c["function"]["arguments"]) for c in message["tool_calls"]], [{"q": "two plus two " * 5}])
        self.assertEqual(engine.caps[0], 50)

    def test_a_fitted_cap_the_context_cuts_settles_the_budget_again(self):
        # a cap just under the context: the first pass goes out with its budget, then the engine's count lowers both
        cap = CTX - CTX_SLACK - 1
        message, engine = self.ask(0, fit=True, max_tokens=cap)
        room = CTX - CTX_SLACK - engine.counted
        self.assertLess(room, cap)
        self.assertEqual(len(message["reasoning_content"]) + 1, room - 512)
        self.assertEqual(message["content"], LateStopEngine.ANSWER)


if __name__ == "__main__":
    unittest.main()
