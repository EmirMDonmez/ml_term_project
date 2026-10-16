"""Needle 3 prompt/response format helpers for the diffusion-SAN experiments.

Source of truth (official repo, cactus-needle 3.2.1):
  needle/model/finetune.py::render_example   -- the training template
  needle/model/finetune.py::_encode          -- BOS + prompt + target + EOS, loss on target
  needle/model/tokenizer.py                  -- SentencePiece 8192, marker ids 4..13
  needle/environments/_harness.py::_key      -- exact-match folding used by the acceptance suites

Template (verbatim from render_example):
  prompt = [<|im_start|>system\n{system}<|im_end|>\n]            (only when system non-empty)
           <|im_start|>user\n<tools>{tools_json}</tools>\n{query}<|im_end|>\n
           <|im_start|>assistant\n
  target = [<think>\n{reasoning}\n</think>\n]                     (only when reasoning non-empty)
           <tool_call>{calls_json}</tool_call><|im_end|>
  tools_json / calls_json = json.dumps(x, separators=(",", ":"), ensure_ascii=False)
  calls_json is a list of {"name": str, "arguments": {...}}; an empty list is a refusal.

NOTE: the shipped native engine (libneedle3, used as the AR teacher) builds its prompt in C;
we only know its text from the training template above. Needle(system=...) additionally
prefixes "date: YYYY-MM-DD Dow HH:MM" to the system text unless one is already present.
"""
from __future__ import annotations

import datetime
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOKENIZER_PATH = os.path.join(ROOT, "data_dl/needle3/tokenizer/tokenizer.model")

PAD_ID, EOS_ID, BOS_ID, UNK_ID = 0, 1, 2, 3
IM_START, IM_END = "<|im_start|>", "<|im_end|>"
THINK_START, THINK_END = "<think>", "</think>"
TOOLS_START, TOOLS_END = "<tools>", "</tools>"
TOOL_CALL_START, TOOL_CALL_END = "<tool_call>", "</tool_call>"
IM_START_ID, IM_END_ID, THINK_START_ID, THINK_END_ID = 4, 5, 6, 7
TOOLS_START_ID, TOOLS_END_ID, TOOL_CALL_START_ID, TOOL_CALL_END_ID = 8, 9, 10, 11


def compact(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


# --------------------------------------------------------------------------- rendering

def render_prompt(tools, user_text: str, system: str | None = None) -> str:
    """Exactly needle.model.finetune.render_example(...)[0]."""
    tools_json = tools if isinstance(tools, str) else compact(tools)
    system = (system or "").strip()
    prefix = IM_START + "system\n" + system + IM_END + "\n" if system else ""
    return (prefix + IM_START + "user\n" + TOOLS_START + tools_json + TOOLS_END + "\n"
            + user_text + IM_END + "\n" + IM_START + "assistant\n")


def render_target(calls, reasoning: str | None = None) -> str:
    """Exactly needle.model.finetune.render_example(...)[1]."""
    calls_json = calls if isinstance(calls, str) else compact(calls)
    reasoning = (reasoning or "").strip()
    think = THINK_START + "\n" + reasoning + "\n" + THINK_END + "\n" if reasoning else ""
    return think + TOOL_CALL_START + calls_json + TOOL_CALL_END + IM_END


def render_example(example: dict):
    return (render_prompt(example.get("tools", []), example["query"], example.get("system")),
            render_target(example.get("answers", example.get("function_calls", [])),
                          example.get("reasoning")))


def date_fact(dt: datetime.datetime | None = None) -> str:
    """The system date fact Needle() injects: 'date: 2026-10-16 Fri 14:40'."""
    dt = dt or datetime.datetime.now()
    return dt.strftime("date: %Y-%m-%d %a %H:%M")


# --------------------------------------------------------------------------- parsing

def parse_call(text: str):
    """Tool calls in a rendered completion.

    Returns a list of {"name", "arguments"} (empty list = refusal), or None when the
    completion has no parseable <tool_call> block. Mirrors finetune._calls_of but keeps
    the structured calls instead of the hashed form.
    """
    if TOOL_CALL_START not in text:
        return None
    body = text.split(TOOL_CALL_START, 1)[1]
    body = body.split(TOOL_CALL_END, 1)[0] if TOOL_CALL_END in body else body
    try:
        calls = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(calls, list):
        return None
    out = []
    for c in calls:
        if not isinstance(c, dict) or "name" not in c:
            return None
        args = c.get("arguments") or {}
        if not isinstance(args, dict):
            return None
        out.append({"name": str(c["name"]), "arguments": args})
    return out


def parse_reasoning(text: str) -> str:
    if THINK_START in text and THINK_END in text:
        return text.split(THINK_START, 1)[1].split(THINK_END, 1)[0].strip()
    return ""


# --------------------------------------------------------------------------- exact match

def _fold(value):
    # identical to needle.environments._harness._fold
    if isinstance(value, str):
        return value.casefold()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {k: _fold(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_fold(v) for v in value]
    return value


def call_key(call: dict) -> str:
    return json.dumps(_fold({"name": call.get("name"), "arguments": call.get("arguments") or {}}),
                      sort_keys=True)


def calls_match(got, want) -> bool:
    """Order-insensitive exact match of call sets (harness semantics: casefold strings,
    float==int, ignore 'id' and any other extra keys of the call envelope)."""
    if got is None:
        return False
    return sorted(call_key(c) for c in got) == sorted(call_key(c) for c in want)


def names_match(got, want) -> bool:
    if got is None:
        return False
    return sorted(c.get("name") for c in got) == sorted(c.get("name") for c in want)


# --------------------------------------------------------------------------- schema converters

_DROIDCALL_TYPES = {
    "str": {"type": "string"}, "int": {"type": "integer"}, "float": {"type": "number"},
    "bool": {"type": "boolean"}, "list[str]": {"type": "array", "items": {"type": "string"}},
    "dict[str, any]": {"type": "object"}, "any": {"type": "string"},
}


def droidcall_tool_to_schema(tool: dict) -> dict:
    """DroidCall tool spec ({'arguments': {k: {type:'str', required, default, description}}})
    -> Needle JSON-schema tool. Enumerations mentioned only in prose are NOT turned into
    enums (approximation: the engine grammar then treats them as free strings)."""
    props, required = {}, []
    for key, spec in (tool.get("arguments") or {}).items():
        t = str(spec.get("type", "str")).strip()
        t = re.sub(r"^Optional\[(.*)\]$", r"\1", t).lower()
        schema = dict(_DROIDCALL_TYPES.get(t, {"type": "string"}))
        if spec.get("description"):
            schema["description"] = spec["description"]
        if spec.get("default") is not None and spec.get("default") != "":
            schema["default"] = spec["default"]
        props[key] = schema
        if spec.get("required"):
            required.append(key)
    out = {"name": tool["name"]}
    if tool.get("description"):
        out["description"] = tool["description"].strip()
    params = {"type": "object", "properties": props}
    if required:
        params["required"] = required
    out["parameters"] = params
    return out


def _lower_types(node):
    if isinstance(node, dict):
        out = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                out[k] = v.lower()
            else:
                out[k] = _lower_types(v)
        return out
    if isinstance(node, list):
        return [_lower_types(v) for v in node]
    return node


def mobile_actions_tool_to_schema(tool: dict) -> dict:
    """google/mobile-actions {'function': {name, description, parameters(type:'OBJECT',...)}}
    -> Needle schema with lower-case JSON-schema type names."""
    f = tool.get("function", tool)
    out = {"name": f["name"]}
    if f.get("description"):
        out["description"] = f["description"]
    out["parameters"] = _lower_types(f.get("parameters") or {"type": "object", "properties": {}})
    return out


_MA_DATE = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2}):(\d{2})")


def mobile_actions_system(developer_content: str) -> str:
    """Developer turn 'Current date and time ... 2025-06-04T15:29:23 / Day of week is Wednesday'
    -> Needle's own date fact 'date: 2025-06-04 Wed 15:29' (the engine resolves relative
    dates against this fact). Approximation: wording differs from the dataset's own prompt."""
    m = _MA_DATE.search(developer_content or "")
    if not m:
        return ""
    dt = datetime.datetime.strptime(m.group(1) + " " + m.group(2) + ":" + m.group(3), "%Y-%m-%d %H:%M")
    return date_fact(dt)


# --------------------------------------------------------------------------- tokenizer

class Tokenizer:
    def __init__(self, path: str = TOKENIZER_PATH):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(path)
        assert self.sp.PieceToId(IM_START) == IM_START_ID
        assert self.sp.PieceToId(TOOL_CALL_START) == TOOL_CALL_START_ID
        assert self.sp.PieceToId(TOOL_CALL_END) == TOOL_CALL_END_ID

    @property
    def vocab_size(self):
        return self.sp.GetPieceSize()

    def encode(self, text: str) -> list[int]:
        return self.sp.Encode(text, out_type=int)

    def decode(self, ids) -> str:
        return self.sp.Decode(list(ids))

    def encode_with_spans(self, text: str):
        """[(id, piece_surface, char_begin, char_end)] using byte offsets from sentencepiece."""
        proto = self.sp.encode(text, out_type="proto")
        raw = text.encode("utf-8")
        # byte offset -> char offset
        b2c, c = {}, 0
        for i, ch in enumerate(text):
            for k in range(len(ch.encode("utf-8"))):
                b2c[c + k] = i
            c += len(ch.encode("utf-8"))
        b2c[len(raw)] = len(text)
        return [(p.id, p.surface, b2c[p.begin], b2c[p.end]) for p in proto.pieces]

    def encode_example(self, prompt: str, target: str, max_len: int | None = None):
        """ids, loss-mask exactly as needle.model.finetune._encode (without padding unless max_len)."""
        p, t = self.encode(prompt), self.encode(target)
        ids = [BOS_ID] + p + t + [EOS_ID]
        mask = [0] * (1 + len(p)) + [1] * (len(t) + 1)
        if max_len:
            ids, mask = ids[:max_len], mask[:max_len]
            pad = max_len - len(ids)
            ids, mask = ids + [PAD_ID] * pad, mask + [0] * pad
        return ids, mask


# --------------------------------------------------------------------------- forced-token analysis

def _unique_continuation(candidates, prefix, pos):
    """Given candidate strings sharing `prefix` (len pos), is the next char forced?
    Returns (forced, next_char or None). A candidate equal to the prefix means the
    string may end here (closing quote), which is one more option."""
    live = [c for c in candidates if c.startswith(prefix)]
    nexts = set()
    for c in live:
        nexts.add(c[pos] if len(c) > pos else '"')
    return len(nexts) == 1


def forced_char_mask(calls, tools):
    """Character-level 'forced by the grammar' mask over the compact call JSON.

    Re-generates compact(calls) char by char and marks a char forced iff, given the prefix,
    the (approximate) schema grammar admits exactly one next character. Grammar approximated:
      - call list: '[' then '{' or ']' (choice); between calls ',' or ']' (choice)
      - '{"name":"' forced; tool name forced per char when the prefix pins one tool;
        '","arguments":{' forced
      - argument keys drawn from the schema properties not yet emitted; '}' allowed only once
        all required keys are present; key chars forced when the prefix pins one key;
        '":' forced after a key
      - enum strings: forced per char when the prefix pins one enum value
      - free strings: opening '"' forced, every other char (incl. closing quote) free
      - integer/number: every char free (digits and the terminator are choices)
      - boolean: first char free, rest forced
      - array: '[' forced, items/terminators free; object (Dict[str,Any]): '{' forced, rest free
      - trailing '}}' forced; after the last call ']' is a choice vs ','
    Returns (text, forced: list[bool]) with text == compact(calls).
    """
    schemas = {t["name"]: t for t in tools if isinstance(t, dict) and "name" in t}
    text = compact(calls)
    forced = []
    out = []

    def emit(s, f):
        for ch in s:
            out.append(ch)
            forced.append(bool(f))

    def emit_choice_string(value, candidates):
        # candidates: list of allowed full strings; value in candidates (or treated free)
        emit('"', True)
        if value not in candidates:
            emit(value, False)
            emit('"', False)
            return
        for i, ch in enumerate(value):
            emit(ch, _unique_continuation(candidates, value[:i], i))
        emit('"', _unique_continuation(candidates, value, len(value)))

    def emit_value(value, schema):
        schema = schema or {}
        if isinstance(value, str):
            if schema.get("enum"):
                emit_choice_string(value, [str(e) for e in schema["enum"]])
            elif "const" in schema:
                emit_choice_string(value, [str(schema["const"])])
            else:
                emit('"', True)
                emit(json.dumps(value, ensure_ascii=False)[1:-1], False)
                emit('"', False)
        elif isinstance(value, bool):
            s = "true" if value else "false"
            emit(s[0], False)
            emit(s[1:], True)
        elif value is None:
            emit("null", False)
        elif isinstance(value, (int, float)):
            emit(json.dumps(value), False)
        elif isinstance(value, list):
            emit("[", True)
            items = schema.get("items") or {}
            for i, v in enumerate(value):
                if i:
                    emit(",", False)
                emit_value(v, items)
            emit("]", False)
        elif isinstance(value, dict):
            emit("{", True)
            emit(compact(value)[1:-1], False)
            emit("}", False)
        else:
            emit(compact(value), False)

    def emit_call(call):
        emit('"name":"', True)
        name = str(call["name"])
        names = list(schemas)
        if name in names:
            for i, ch in enumerate(name):
                emit(ch, _unique_continuation(names, name[:i], i))
            emit('"', _unique_continuation(names, name, len(name)))
        else:
            emit(name, False)
            emit('"', False)
        emit(',"arguments":{', True)
        schema = schemas.get(name, {})
        params = schema.get("parameters") or {}
        props = params.get("properties") or {}
        required = set(params.get("required") or [])
        args = call.get("arguments") or {}
        remaining = [k for k in props if k not in args] + [k for k in args if k not in props]
        emitted = set()
        keys = list(args)
        for i, k in enumerate(keys):
            avail = [p for p in props if p not in emitted] or [k]
            can_close = required <= emitted
            if i == 0:
                # options: '"' (start a key) or '}' (close): forced iff cannot close or no keys
                emit('"', not can_close)
            else:
                emit(',', not can_close)
                emit('"', True)
            if k in avail:
                for j, ch in enumerate(k):
                    emit(ch, _unique_continuation(avail, k[:j], j))
                emit('"', _unique_continuation(avail, k, len(k)))
            else:
                emit(k, False)
                emit('"', False)
            emit(":", True)
            emit_value(args[k], props.get(k))
            emitted.add(k)
        more_keys = [p for p in props if p not in emitted]
        if not keys:
            # options at '{': '}' (close now) or '"' (start a key); forced iff no keys exist
            emit("}", not props)
        else:
            # options after a value: ',' (another key) or '}'; forced iff no keys remain
            emit("}", not more_keys)
        emit("}", True)

    emit("[", True)
    if not calls:
        emit("]", False)
    else:
        for i, call in enumerate(calls):
            if i == 0:
                emit("{", False)  # '{' vs ']' (refusal)
            else:
                emit(",", False)
                emit("{", True)
            emit_call(call)
        emit("]", False)
    got = "".join(out)
    assert got == text, (got, text)
    return text, forced


def forced_token_stats(calls, tools, tok: Tokenizer):
    """Token-level view of forced_char_mask over the call-only target
    '<tool_call>' + json + '</tool_call><|im_end|>'.
    A token is 'forced' iff every character it covers is forced. Returns dict with
    n_tokens, n_forced, n_wrapper(=3 marker tokens), plus coarse span categories."""
    text, mask = forced_char_mask(calls, tools)
    target = TOOL_CALL_START + text + TOOL_CALL_END + IM_END
    pre = len(TOOL_CALL_START)
    full_mask = [True] * pre + mask + [True] * (len(TOOL_CALL_END) + len(IM_END))
    spans = tok.encode_with_spans(target)
    n_forced = 0
    for _id, _surf, b, e in spans:
        if b == e:
            continue
        if all(full_mask[b:e]):
            n_forced += 1
    return {"n_tokens": len(spans), "n_forced": n_forced, "n_chars": len(target),
            "n_chars_forced": sum(full_mask)}


def span_categories(calls, tools, tok: Tokenizer):
    """Coarse categorisation of the call-only target tokens: markers, json structure
    (punctuation, the 'name'/'arguments' keys), tool names, argument keys, argument values.
    A token spanning several categories is assigned to the 'freest' one
    (value > key > name > structure > marker)."""
    text = compact(calls)
    cat = []  # per char
    # build by regenerating like forced_char_mask but with categories
    out = []

    def emit(s, c):
        for ch in s:
            out.append(ch)
            cat.append(c)

    def emit_val(v):
        emit(compact(v), "value")

    emit("[", "structure")
    for i, call in enumerate(calls):
        if i:
            emit(",", "structure")
        emit('{"name":"', "structure")
        emit(str(call["name"]), "name")
        emit('","arguments":{', "structure")
        for j, (k, v) in enumerate((call.get("arguments") or {}).items()):
            if j:
                emit(",", "structure")
            emit('"', "structure")
            emit(k, "key")
            emit('":', "structure")
            emit_val(v)
        emit("}}", "structure")
    emit("]", "structure")
    assert "".join(out) == text
    target = TOOL_CALL_START + text + TOOL_CALL_END + IM_END
    full = ["marker"] * len(TOOL_CALL_START) + cat + ["marker"] * (len(TOOL_CALL_END) + len(IM_END))
    order = {"marker": 0, "structure": 1, "name": 2, "key": 3, "value": 4}
    counts = {k: 0 for k in order}
    for _id, _s, b, e in tok.encode_with_spans(target):
        if b == e:
            continue
        c = max(full[b:e], key=lambda x: order[x])
        counts[c] += 1
    return counts


if __name__ == "__main__":
    # self-test against the official renderer when importable
    ex = {"tools": [{"name": "f", "parameters": {"type": "object", "properties": {}}}],
          "query": "do the thing", "reasoning": "because reasons",
          "answers": [{"name": "f", "arguments": {}}], "system": "be brief"}
    p, t = render_example(ex)
    try:
        from needle.model.finetune import render_example as official
        op, ot = official(ex)
        assert (op, ot) == (p, t), "template mismatch vs needle.model.finetune.render_example"
        print("template matches needle.model.finetune.render_example")
    except ImportError:
        print("needle not importable here; skipped official comparison")
    print(repr(p)); print(repr(t))
    assert parse_call(t) == [{"name": "f", "arguments": {}}]
    tok = Tokenizer()
    tools = [{"name": "control_lights", "parameters": {"type": "object", "properties": {
        "room": {"type": "string", "enum": ["kitchen", "living_room", "bedroom", "study"]},
        "action": {"type": "string", "enum": ["on", "off", "dim"]},
        "brightness_percent": {"type": "integer"}}, "required": ["room", "action"]}},
        {"name": "set_thermostat", "parameters": {"type": "object", "properties": {
            "temperature": {"type": "integer"}}, "required": ["temperature"]}}]
    calls = [{"name": "control_lights", "arguments": {"room": "living_room", "action": "dim", "brightness_percent": 35}}]
    text, mask = forced_char_mask(calls, tools)
    print("".join(ch if f else "_" for ch, f in zip(text, mask)))
    print(text)
    print(forced_token_stats(calls, tools, tok), span_categories(calls, tools, tok))
