import argparse
from datetime import datetime
import json
import os
import queue
import re
import socket
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from jinja2 import Environment, TemplateError
from tokenizers import Tokenizer


class _StopGeneration(Exception):
    pass


def _log(msg):
    now = datetime.now().strftime("%H:%M:%S")
    print(f"[{now}] [loopt4] {msg}", flush=True)


_TOOL_STREAM_START_RE = re.compile(
    r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"(?:args|arguments|input|parameters)"\s*:\s*\{'
)

_CONCISE_TOOL_HINT = (
    "Tool-use efficiency: Keep each tool call focused and well below the output limit. "
    "When creating or modifying files, prefer dedicated file write/edit tools over large shell/bash heredocs, "
    "and write or edit large files incrementally in smaller modular parts rather than one huge response."
)

_VALID_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
_EFFORT_ALIASES = {
    "off": "none", "disabled": "none", "disable": "none", "zero": "none",
    "extra_high": "xhigh", "extra-high": "xhigh", "very_high": "xhigh", "very-high": "xhigh",
}


def _effort_from_budget(budget):
    if not isinstance(budget, (int, float)) or isinstance(budget, bool):
        return None
    if budget <= 0:
        return "none"
    if budget <= 512:
        return "minimal"
    if budget <= 2048:
        return "low"
    if budget <= 8192:
        return "medium"
    if budget <= 16384:
        return "high"
    return "max"


def _normalize_effort(eff, default_effort):
    if eff is None:
        return default_effort
    if isinstance(eff, str):
        key = _EFFORT_ALIASES.get(eff.strip().lower(), eff.strip().lower())
        if key in ("auto", "default", ""):
            return default_effort
        return key if key in _VALID_EFFORTS else default_effort
    if isinstance(eff, (int, float)) and not isinstance(eff, bool):
        return max(0.0, min(0.99, float(eff)))
    return default_effort


def _extract_request_effort(body, default_effort):
    ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
    reasoning = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else {}
    output_cfg = body.get("output_config") if isinstance(body.get("output_config"), dict) else {}
    thinking = body.get("thinking") if isinstance(body.get("thinking"), dict) else {}

    eff = (
        body.get("reasoning_effort")
        or reasoning.get("effort")
        or ctk.get("reasoning_effort")
        or output_cfg.get("effort")
        or thinking.get("effort")
    )
    if eff is None:
        if ctk.get("enable_thinking") is False or reasoning.get("enabled") is False:
            eff = "none"
        elif ctk.get("enable_thinking") is True and default_effort == "none":
            eff = "high"
        elif thinking:
            ttype = str(thinking.get("type", "")).strip().lower()
            if ttype == "disabled":
                eff = "none"
            elif ttype in ("enabled", "adaptive"):
                b_eff = _effort_from_budget(thinking.get("budget_tokens"))
                eff = b_eff if b_eff is not None else ("high" if default_effort == "none" else None)
        elif "max_tokens" in reasoning or "budget_tokens" in reasoning:
            eff = _effort_from_budget(reasoning.get("max_tokens", reasoning.get("budget_tokens")))
        elif "reasoning_budget" in body:
            eff = _effort_from_budget(body.get("reasoning_budget"))
    return _normalize_effort(eff, default_effort)


def parse_content(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, str):
                parts.append(blk)
            elif isinstance(blk, dict):
                bt = blk.get("type", "")
                if bt in ("text", "input_text", "output_text"):
                    parts.append(blk.get("text", ""))
                elif bt == "tool_result":
                    parts.append(parse_content(blk.get("content", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def normalize_anthropic_messages(body):
    msgs, id_to_name = [], {}
    sys_content = parse_content(body.get("system"))
    if sys_content:
        msgs.append({"role": "system", "content": sys_content})
    for m in body.get("messages", []):
        role = m.get("role", "user")
        raw = m.get("content", "")
        if isinstance(raw, list):
            text_parts, think_parts, tool_calls, tool_results = [], [], [], []
            for blk in raw:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type")
                if bt in ("text", "input_text"):
                    t = blk.get("text", "")
                    if t:
                        text_parts.append(t)
                elif bt == "thinking":
                    if blk.get("thinking"):
                        think_parts.append(blk["thinking"])
                elif bt == "tool_use":
                    cid = blk.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                    name = blk.get("name", "")
                    id_to_name[cid] = name
                    inp = blk.get("input", {})
                    if isinstance(inp, str):
                        try:
                            inp = json.loads(inp)
                        except Exception:
                            inp = {}
                    if not isinstance(inp, dict):
                        inp = {}
                    tool_calls.append({
                        "id": cid, "type": "function",
                        "function": {"name": name, "arguments": inp},
                    })
                elif bt == "tool_result":
                    tid = blk.get("tool_use_id", "")
                    tool_results.append({
                        "role": "tool", "tool_call_id": tid,
                        "name": id_to_name.get(tid, ""),
                        "content": parse_content(blk.get("content", "")),
                    })
            if tool_results:
                msgs.extend(tool_results)
            if text_parts or think_parts or tool_calls or not tool_results:
                entry = {"role": role, "content": "\n".join(text_parts)}
                if think_parts:
                    entry["reasoning_content"] = "\n".join(think_parts)
                if tool_calls:
                    entry["tool_calls"] = tool_calls
                msgs.append(entry)
        else:
            msgs.append({"role": role, "content": parse_content(raw)})

    tools = None
    if body.get("tools"):
        tools = [{
            "type": "function",
            "function": {
                "name": t.get("name", ""),
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", t.get("parameters", {})),
            },
        } for t in body["tools"]]
    return msgs, tools


def normalize_responses_input(body, prev_msgs=None):
    msgs = [dict(m) for m in prev_msgs] if prev_msgs else []
    instructions = parse_content(body.get("instructions"))
    if instructions:
        if msgs and msgs[0].get("role") == "system":
            msgs[0] = {"role": "system", "content": instructions}
        else:
            msgs.insert(0, {"role": "system", "content": instructions})

    id_to_name = {}
    for m in msgs:
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function") or {}
            if tc.get("id") and fn.get("name"):
                id_to_name[tc["id"]] = fn["name"]

    raw_inp = body.get("input", "")
    if isinstance(raw_inp, str):
        if raw_inp:
            msgs.append({"role": "user", "content": raw_inp})
    elif isinstance(raw_inp, list):
        pending_reasoning, pending_tool_calls = [], []

        def flush_assistant_parts():
            nonlocal pending_reasoning, pending_tool_calls
            if pending_reasoning or pending_tool_calls:
                entry = {"role": "assistant", "content": ""}
                if pending_reasoning:
                    entry["reasoning_content"] = "\n".join(pending_reasoning)
                if pending_tool_calls:
                    entry["tool_calls"] = list(pending_tool_calls)
                msgs.append(entry)
                pending_reasoning, pending_tool_calls = [], []

        for item in raw_inp:
            if isinstance(item, str):
                flush_assistant_parts()
                msgs.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get("type", "")
            if itype == "reasoning":
                txt_parts = [sub["text"] for sub in (item.get("content") or []) if isinstance(sub, dict) and sub.get("text")]
                if not txt_parts:
                    txt_parts = [sub["text"] for sub in (item.get("summary") or []) if isinstance(sub, dict) and sub.get("text")]
                if txt_parts:
                    pending_reasoning.append("\n".join(txt_parts))
            elif itype == "function_call":
                cid = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                name = item.get("name", "")
                id_to_name[cid] = name
                raw_args = item.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        raw_args = parsed if isinstance(parsed, dict) else {}
                    except Exception:
                        raw_args = {}
                elif not isinstance(raw_args, dict):
                    raw_args = {}
                pending_tool_calls.append({
                    "id": cid, "type": "function",
                    "function": {"name": name, "arguments": raw_args},
                })
            elif itype == "function_call_output":
                flush_assistant_parts()
                cid = item.get("call_id", "")
                msgs.append({
                    "role": "tool", "tool_call_id": cid,
                    "name": id_to_name.get(cid, ""),
                    "content": parse_content(item.get("output", "")),
                })
            else:
                role = "system" if item.get("role") == "developer" else item.get("role", "user")
                text = parse_content(item.get("content", ""))
                if role == "assistant" and (pending_reasoning or pending_tool_calls):
                    entry = {"role": "assistant", "content": text}
                    if pending_reasoning:
                        entry["reasoning_content"] = "\n".join(pending_reasoning)
                    if pending_tool_calls:
                        entry["tool_calls"] = list(pending_tool_calls)
                    msgs.append(entry)
                    pending_reasoning, pending_tool_calls = [], []
                else:
                    flush_assistant_parts()
                    msgs.append({"role": role, "content": text})
        flush_assistant_parts()

    tools = None
    if body.get("tools"):
        tools = []
        for t in body["tools"]:
            if not isinstance(t, dict) or t.get("type", "function") != "function":
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            tools.append({
                "type": "function",
                "function": {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {}),
                },
            })
        if not tools:
            tools = None
    return msgs, tools


def _prefix_holdback(text, patterns):
    if not text or not patterns:
        return len(text)
    max_l = max((len(p) for p in patterns if p), default=0)
    if max_l <= 1:
        return len(text)
    for i in range(max(0, len(text) - (max_l - 1)), len(text)):
        suf = text[i:]
        for p in patterns:
            if p and p.startswith(suf):
                return i
    return len(text)


def _detect_repeat_loop(tids):
    n = len(tids)
    if n < 128:
        return None

    # 1. Exact periodic loop detector (periods 1..640 over last 2048 tokens)
    tail = tids[-2048:]
    m = len(tail)
    last = tail[-1]
    for p in range(1, min(641, m // 3 + 1)):
        if tail[-1 - p] != last:
            continue
        req = 128 if p == 1 else (240 if p <= 3 else (384 if p <= 64 else max(512, p * 3)))
        if m < req:
            continue
        if p > 1 and tail[m - p:] != tail[m - 2 * p:m - p]:
            continue
        if tail[m - req:m - p] == tail[m - req + p:m]:
            return p, req // p, req

    # 2. Fuzzy / long-period loop detector (catches 300-1200 tok cycles & slight token drift)
    for win, stride, max_uniq_ratio in ((2400, 4, 0.30), (4096, 8, 0.32)):
        if n < win:
            continue
        w = tids[-win:]
        n_shingles = (win - 16) // stride + 1
        uniq = {tuple(w[i:i + 16]) for i in range(0, win - 15, stride)}
        if len(uniq) / n_shingles < max_uniq_ratio:
            est_p = max(16, len(uniq) * stride)
            return est_p, max(2, win // est_p), win
    return None


class InklingTokenStreamParser:
    """Exact token-ID state machine for Inkling-2-Mini wire protocol."""

    def __init__(self, tok, ids, stop_seqs=None):
        self.tok = tok
        self.ids = ids
        self.stop_seqs = [s for s in ([stop_seqs] if isinstance(stop_seqs, str) else (stop_seqs or [])) if s]

        self.state = "IDLE"
        self.header_tids = []
        self.header_name = ""
        self.seg_tids = []
        self.seg_pos = 0
        self.text_pending = ""
        self.tool_buf = ""

        self.active_tool_id = None
        self.active_tool_name = ""
        self.tool_depth = 0
        self.tool_in_str = False
        self.tool_esc = False
        self.tool_closed = False

        self.stopped_by_seq = False
        self.think_chars = 0
        self.content_chars = 0
        self.tool_chars = 0
        self.completed_tools = 0

    def _decode_delta(self, flush=False):
        if not self.seg_tids:
            return ""
        raw = self.tok.decode(self.seg_tids, skip_special_tokens=True)
        if flush:
            delta = raw[self.seg_pos:]
            self.seg_tids.clear()
            self.seg_pos = 0
            return delta
        bad = raw.find("\ufffd", self.seg_pos)
        if bad == -1:
            delta = raw[self.seg_pos:]
            self.seg_tids.clear()
            self.seg_pos = 0
            return delta
        delta = raw[self.seg_pos:bad]
        if bad > self.seg_pos:
            self.seg_pos = bad
        elif len(self.seg_tids) > 4:
            delta = raw[self.seg_pos:]
            self.seg_tids.clear()
            self.seg_pos = 0
        return delta

    def _reset_seg(self):
        self.seg_tids = []
        self.seg_pos = 0
        self.text_pending = ""

    def _drain_tool_args(self, out):
        for i, ch in enumerate(self.tool_buf):
            if self.tool_in_str:
                if self.tool_esc:
                    self.tool_esc = False
                elif ch == "\\":
                    self.tool_esc = True
                elif ch == '"':
                    self.tool_in_str = False
            else:
                if ch == '"':
                    self.tool_in_str = True
                elif ch == "{":
                    self.tool_depth += 1
                elif ch == "}":
                    self.tool_depth -= 1
                    if self.tool_depth == 0:
                        part = self.tool_buf[:i + 1]
                        self.tool_chars += len(part)
                        out.append(("tool_call_delta", {"id": self.active_tool_id, "delta": part}))
                        out.append(("tool_call_end", {"id": self.active_tool_id}))
                        self.completed_tools += 1
                        self.active_tool_id = None
                        self.active_tool_name = ""
                        self.tool_closed = True
                        self.tool_buf = self.tool_buf[i + 1:]
                        return
        if self.tool_buf:
            self.tool_chars += len(self.tool_buf)
            out.append(("tool_call_delta", {"id": self.active_tool_id, "delta": self.tool_buf}))
            self.tool_buf = ""

    def _process_tool_buf(self, out):
        if self.tool_closed:
            self.tool_buf = ""
            return
        if self.active_tool_id is None:
            m = _TOOL_STREAM_START_RE.search(self.tool_buf)
            if not m:
                return
            tname = m.group(1) or self.header_name or "tool"
            cid = f"call_{uuid.uuid4().hex[:12]}"
            self.active_tool_id = cid
            self.active_tool_name = tname
            self.tool_depth = 1
            self.tool_in_str = False
            self.tool_esc = False
            out.append(("tool_call_start", {"id": cid, "name": tname}))
            self.tool_chars += 1
            out.append(("tool_call_delta", {"id": cid, "delta": "{"}))
            self.tool_buf = self.tool_buf[m.end():]
        if self.active_tool_id is not None and self.tool_buf:
            self._drain_tool_args(out)

    def _emit_text_checked(self, out, chunk, flush=False):
        if not self.stop_seqs:
            if chunk:
                self.content_chars += len(chunk)
                out.append(("content", chunk))
            return
        self.text_pending += chunk
        best_i = -1
        for s in self.stop_seqs:
            idx = self.text_pending.find(s)
            if idx != -1 and (best_i == -1 or idx < best_i):
                best_i = idx
        if best_i != -1:
            emit = self.text_pending[:best_i]
            self.text_pending = ""
            if emit:
                self.content_chars += len(emit)
                out.append(("content", emit))
            self.stopped_by_seq = True
            return
        cut = len(self.text_pending) if flush else _prefix_holdback(self.text_pending, self.stop_seqs)
        if cut > 0:
            emit = self.text_pending[:cut]
            self.text_pending = self.text_pending[cut:]
            self.content_chars += len(emit)
            out.append(("content", emit))

    def _close_segment(self, out, truncated=False):
        if self.state == "THINKING":
            rem = self._decode_delta(flush=True)
            if rem:
                self.think_chars += len(rem)
                out.append(("thinking", rem))
        elif self.state in ("TEXT", "IDLE"):
            rem = self._decode_delta(flush=True)
            self._emit_text_checked(out, rem, flush=True)
        elif self.state == "TOOL_JSON":
            rem = self._decode_delta(flush=True)
            if rem:
                self.tool_buf += rem
            if not self.tool_closed:
                self._process_tool_buf(out)
            if self.active_tool_id is not None:
                if self.tool_buf:
                    self.tool_chars += len(self.tool_buf)
                    out.append(("tool_call_delta", {"id": self.active_tool_id, "delta": self.tool_buf}))
                    self.tool_buf = ""
                out.append(("tool_call_end", {"id": self.active_tool_id}))
                if not truncated:
                    self.completed_tools += 1
                self.active_tool_id = None
                self.active_tool_name = ""
            elif not self.tool_closed and self.tool_buf.strip():
                try:
                    obj = json.loads(self.tool_buf.strip())
                    if isinstance(obj, dict):
                        tname = obj.get("name") or self.header_name or "tool"
                        raw_args = next((obj[k] for k in ("args", "arguments", "input", "parameters") if k in obj),
                                        obj if ("name" not in obj and self.header_name) else {})
                        if raw_args is None:
                            raw_args = {}
                        args_json = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                        cid = f"call_{uuid.uuid4().hex[:12]}"
                        out.append(("tool_call_start", {"id": cid, "name": tname}))
                        self.tool_chars += len(args_json)
                        out.append(("tool_call_delta", {"id": cid, "delta": args_json}))
                        out.append(("tool_call_end", {"id": cid}))
                        if not truncated:
                            self.completed_tools += 1
                except Exception as e:
                    if not truncated:
                        snip = self.tool_buf.strip()[:120].replace("\n", "\\n")
                        _log(f"WARNING: malformed tool_json (tool={self.header_name or '?'}): {e} | raw={snip!r}")
            self.tool_buf = ""
            self.tool_closed = False
        elif self.state == "TOOL_TEXT":
            rem = self._decode_delta(flush=True)
            if rem:
                self.tool_buf += rem
            if self.header_name and self.tool_buf:
                cid = f"call_{uuid.uuid4().hex[:12]}"
                args_json = json.dumps({"input": self.tool_buf}, ensure_ascii=False)
                out.append(("tool_call_start", {"id": cid, "name": self.header_name}))
                self.tool_chars += len(args_json)
                out.append(("tool_call_delta", {"id": cid, "delta": args_json}))
                out.append(("tool_call_end", {"id": cid}))
                if not truncated:
                    self.completed_tools += 1
            self.tool_buf = ""
        self._reset_seg()
        self.header_tids = []
        self.header_name = ""
        self.active_tool_name = ""
        self.state = "IDLE"

    def feed_tokens(self, new_tids):
        out = []
        ids = self.ids
        for tid in new_tids:
            if tid == ids["message_model"]:
                if self.state != "IDLE":
                    self._close_segment(out)
                self.state = "HEADER"
                self.header_tids = []
                self.header_name = ""
            elif tid == ids["content_thinking"]:
                if self.state not in ("IDLE", "HEADER"):
                    self._close_segment(out)
                self.state = "THINKING"
                self._reset_seg()
            elif tid == ids["content_text"] or tid == ids.get("content_tool_error"):
                if self.state not in ("IDLE", "HEADER"):
                    self._close_segment(out)
                self.state = "TEXT"
                self._reset_seg()
            elif tid == ids["content_invoke_tool_json"]:
                if self.state not in ("IDLE", "HEADER"):
                    self._close_segment(out)
                self.header_name = self.tok.decode(self.header_tids, skip_special_tokens=True).strip()
                self.state = "TOOL_JSON"
                self._reset_seg()
                self.tool_buf = ""
                self.active_tool_id = None
                self.active_tool_name = ""
                self.tool_closed = False
            elif tid == ids["content_invoke_tool_text"]:
                if self.state not in ("IDLE", "HEADER"):
                    self._close_segment(out)
                self.header_name = self.tok.decode(self.header_tids, skip_special_tokens=True).strip()
                self._reset_seg()
                self.tool_buf = ""
                self.active_tool_name = ""
                self.state = "TOOL_TEXT" if (self.header_name and self.header_name != "assistant") else "TEXT"
            elif tid == ids["end_message"]:
                self._close_segment(out)
            elif tid in ids["special_skip"]:
                continue
            else:
                if self.state == "HEADER":
                    self.header_tids.append(tid)
                elif self.state == "THINKING":
                    self.seg_tids.append(tid)
                    delta = self._decode_delta(flush=False)
                    if delta:
                        self.think_chars += len(delta)
                        out.append(("thinking", delta))
                elif self.state in ("TEXT", "IDLE"):
                    self.seg_tids.append(tid)
                    delta = self._decode_delta(flush=False)
                    if delta:
                        self._emit_text_checked(out, delta, flush=False)
                        if self.stopped_by_seq:
                            return out
                elif self.state == "TOOL_JSON":
                    self.seg_tids.append(tid)
                    delta = self._decode_delta(flush=False)
                    if delta:
                        self.tool_buf += delta
                        self._process_tool_buf(out)
                elif self.state == "TOOL_TEXT":
                    self.seg_tids.append(tid)
                    delta = self._decode_delta(flush=False)
                    if delta:
                        self.tool_buf += delta
        return out

    def finish(self, hit_eos):
        out = []
        truncated_tool = (self.state in ("TOOL_JSON", "TOOL_TEXT")) and not self.tool_closed
        if self.state != "IDLE" or self.seg_tids or self.text_pending:
            self._close_segment(out, truncated=(not hit_eos and truncated_tool))
        return out, (not hit_eos and truncated_tool)


class LoopT4Runtime:
    def __init__(self, args):
        sys.path.insert(0, args.loopt4_dir)
        from python.config import Inkling2MiniConfig
        from python.tp2_engine import load_real_inkling2_tp2, LoopT4TP2Engine
        from python.dspark_tp2 import Inkling2DSparkTP2Drafter

        assert torch.cuda.device_count() >= 2, "LoopT4 requires 2x T4 GPUs."
        assert torch.cuda.can_device_access_peer(0, 1), "LoopT4 requires GPU P2P between GPU 0 and GPU 1."

        self.model_id = args.model_id
        self.api_key = args.api_key
        self.use_dspark = args.dspark
        self.num_draft = args.draft_n
        self.draft_min_p = max(0.0, min(1.0, float(getattr(args, "draft_min_p", 0.0))))
        self.lora_dir = (getattr(args, "lora_dir", "") or "").strip()
        self.lora_scale = float(getattr(args, "lora_scale", 1.0))
        self.max_gen = args.max_gen
        self.chunk_size = max(64, min(1024, int(getattr(args, "chunk_size", 1024))))
        self.prefix_cache_enabled = bool(getattr(args, "prefix_cache", True))
        self.log_interval = max(0.0, float(getattr(args, "log_interval", 15.0)))
        self.loop_guard = bool(getattr(args, "loop_guard", True))
        self.concise_tools = bool(getattr(args, "concise_tools", True))

        # Default sampling parameters (overridable per-request via OpenAI / Anthropic / Responses JSON)
        self.def_temp = float(getattr(args, "temperature", 0.0))
        self.def_top_p = float(getattr(args, "top_p", 0.95))
        self.def_top_k = int(getattr(args, "top_k", 20))
        self.def_min_p = float(getattr(args, "min_p", 0.05))
        self.def_rep_pen = float(getattr(args, "repetition_penalty", 1.0))
        self.def_pres_pen = float(getattr(args, "presence_penalty", 0.0))
        self.def_seed = args.seed if getattr(args, "seed", None) is not None else None

        raw_eff = "none" if str(args.thinking).strip().lower() == "off" else (args.effort or os.environ.get("LLM_EFFORT") or "high")
        self.default_effort = _normalize_effort(raw_eff, "high")
        self.lock = threading.Lock()
        self.responses_history = {}
        self.responses_order = []
        self._prefix_snap = None  # {"ids": List[int], "snap": Dict}

        ckpt = args.model_dir
        self.tok = Tokenizer.from_file(os.path.join(ckpt, "tokenizer.json"))
        tok_json = json.load(open(os.path.join(ckpt, "tokenizer.json")))
        special_ids = {int(t["id"]) for t in tok_json.get("added_tokens", []) if t.get("special")}

        def tid_of(name, default):
            v = self.tok.token_to_id(name)
            return int(v) if v is not None else default

        self.proto_ids = {
            "endoftext": tid_of("<|endoftext|>", 199999),
            "message_user": tid_of("<|message_user|>", 200000),
            "message_model": tid_of("<|message_model|>", 200001),
            "message_system": tid_of("<|message_system|>", 200002),
            "message_tool": tid_of("<|message_tool|>", 200003),
            "content_text": tid_of("<|content_text|>", 200004),
            "end_sampling": tid_of("<|content_model_end_sampling|>", 200006),
            "content_thinking": tid_of("<|content_thinking|>", 200008),
            "end_message": tid_of("<|end_message|>", 200010),
            "content_tool_error": tid_of("<|content_tool_error|>", 200022),
            "content_invoke_tool_json": tid_of("<|content_invoke_tool_json|>", 200049),
            "content_invoke_tool_text": tid_of("<|content_invoke_tool_text|>", 200057),
            "special_skip": special_ids,
        }

        self.primary_eos_id = self.proto_ids["end_sampling"]
        self.stop_names = {
            self.proto_ids["end_sampling"]: "eos",
            self.proto_ids["endoftext"]: "endoftext",
            self.proto_ids["message_user"]: "turn:message_user",
            self.proto_ids["message_system"]: "turn:message_system",
            self.proto_ids["message_tool"]: "turn:message_tool",
        }
        self.stop_ids = set(self.stop_names.keys())
        self.stop_ids.discard(self.proto_ids["end_message"])
        self.stop_names.pop(self.proto_ids["end_message"], None)

        tcfg_path = os.path.join(ckpt, "tokenizer_config.json")
        tcfg = json.load(open(tcfg_path)) if os.path.isfile(tcfg_path) else {}
        tmpl_path = os.path.join(ckpt, "chat_template.jinja")
        raw_tmpl = open(tmpl_path).read() if os.path.isfile(tmpl_path) else tcfg.get("chat_template", "")
        if raw_tmpl:
            tmpl_clean = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", raw_tmpl)
            jenv = Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
            jenv.filters["tojson"] = (
                lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False, **kw: json.dumps(
                    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys, **kw
                )
            )
            def _raise_exc(msg):
                raise TemplateError(msg)
            jenv.globals["raise_exception"] = _raise_exc
            jenv.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
            self.template = jenv.from_string(tmpl_clean)
        else:
            self.template = None

        samp_desc = (
            f"T={self.def_temp} top_p={self.def_top_p} top_k={self.def_top_k} min_p={self.def_min_p} "
            f"rep_pen={self.def_rep_pen} pres_pen={self.def_pres_pen}"
            + (f" seed={self.def_seed}" if self.def_seed is not None else "")
        )
        _log(
            f"Protocol IDs: model={self.proto_ids['message_model']} think={self.proto_ids['content_thinking']} "
            f"text={self.proto_ids['content_text']} tool={self.proto_ids['content_invoke_tool_json']} "
            f"end_msg={self.proto_ids['end_message']} eos={self.primary_eos_id} | "
            f"effort={self.default_effort} | {samp_desc} | chunk={self.chunk_size} | "
            f"prefix_cache={'on' if self.prefix_cache_enabled else 'off'} | "
            f"loop_guard={'on' if self.loop_guard else 'off'}"
        )

        slots = max(16384, min(327680, ((args.max_len + 16383) // 16384) * 16384))
        self.slots = slots
        lora_tag = f", lora={self.lora_dir} (scale={self.lora_scale:g})" if self.lora_dir else ""
        _log(f"Loading {ckpt} (slots={slots}, max_gen={self.max_gen}, dspark={self.use_dspark}, K={self.num_draft}, draft_min_p={self.draft_min_p}{lora_tag}) ...")

        cfg = Inkling2MiniConfig(max_global_seq_len=16384)
        tp_weights = load_real_inkling2_tp2(
            ckpt, cfg, keep_full_lm_head=False,
            lora_dir=self.lora_dir or None, lora_scale=self.lora_scale,
        )
        self.engine = LoopT4TP2Engine(cfg, tp_weights, use_cuda_graph=True)
        self.engine.alloc_global_kv(int8=True, slots=slots)
        self.num_draft = max(1, min(int(self.num_draft), getattr(self.engine, "max_spec_m", 8) - 1))

        self.drafter = None
        if self.use_dspark and os.path.isfile(os.path.join(ckpt, "mtp.safetensors")):
            self.drafter = Inkling2DSparkTP2Drafter(
                ckpt, cfg, tp_weights, streams=self.engine.streams, max_seq_len=slots
            )
        elif self.use_dspark:
            _log("WARNING: mtp.safetensors not found; falling back to M=1 decode.")

        warm_ids = self.tok.encode("The capital of France is").ids
        self._draft_ctx_r = None
        if self.drafter is not None:
            self.engine.generate_dspark(warm_ids, self.drafter, max_new_tokens=8, num_draft=self.num_draft)
            tp2_draft = hasattr(self.drafter, "launch")
            use_conf_init = tp2_draft and self.draft_min_p > 0.0 and hasattr(self.drafter, "launch_with_conf")
            m_targets = list(range(2, self.num_draft + 2)) if use_conf_init else [self.num_draft + 1]
            for m_v in m_targets:
                if m_v not in self.engine._graphs:
                    self.engine._capture_tp2_graphs(m_v)
            if tp2_draft:
                max_m = getattr(self.engine, "max_spec_m", self.num_draft + 1)
                self._draft_ctx_r = [
                    torch.zeros((max_m, 4, cfg.hidden_size), device=self.engine.devs[r], dtype=torch.float32)
                    for r in range(2)
                ]
                self.drafter.warm_step_graphs(self.num_draft, self._draft_ctx_r, 0, 64, with_conf=use_conf_init)
            else:
                gd = self.engine._graphs[self.num_draft + 1]
                self.drafter.warm_step_graphs(self.num_draft, gd["aux"], 0, 64)
        else:
            self.engine.generate(warm_ids, max_new_tokens=8)
            if self.engine.use_cuda_graph and 1 not in self.engine._graphs:
                self.engine._capture_tp2_graphs(1)

        self.native_stream_ok = (
            hasattr(self.engine, "prefill")
            and hasattr(self.engine, "_capture_tp2_graphs")
            and hasattr(self.engine, "_merge_preds")
        )
        self.live_hook_ok = self.native_stream_ok
        mode_desc = f"dspark K={self.num_draft}" if self.drafter is not None else "m1"
        _log(f"Live token stream: {'NATIVE (' + mode_desc + ')' if self.live_hook_ok else 'FALLBACK'}")

        for g in range(torch.cuda.device_count()):
            alloc = torch.cuda.memory_allocated(g) / (1024 ** 3)
            free, tot = [x / (1024 ** 3) for x in torch.cuda.mem_get_info(g)]
            _log(f"GPU {g}: {alloc:.2f} GiB allocated | {free:.2f} GiB free / {tot:.2f} GiB")

    def resolve_sampling(self, body):
        def fval(k, default):
            v = body.get(k)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default
        def ival(k, default):
            v = body.get(k)
            return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else default

        temp = max(0.0, fval("temperature", self.def_temp))
        top_p = max(0.0, min(1.0, fval("top_p", self.def_top_p)))
        top_k = max(0, ival("top_k", self.def_top_k))
        min_p = max(0.0, min(1.0, fval("min_p", self.def_min_p)))
        rep_pen = max(0.1, fval("repetition_penalty", fval("repeat_penalty", self.def_rep_pen)))
        pres_pen = fval("presence_penalty", self.def_pres_pen)
        seed = ival("seed", self.def_seed) if body.get("seed") is not None else self.def_seed
        return {
            "temperature": temp,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repetition_penalty": rep_pen,
            "presence_penalty": pres_pen,
            "seed": seed,
        }

    def render_prompt(self, messages, tools=None, reasoning_effort=None):
        eff = _normalize_effort(reasoning_effort, self.default_effort)
        norm = []
        for m in messages:
            entry = dict(m)
            if entry.get("role") == "developer":
                entry["role"] = "system"
            if entry.get("reasoning") and not entry.get("reasoning_content"):
                entry["reasoning_content"] = entry["reasoning"]
            entry["content"] = parse_content(entry.get("content"))
            if isinstance(entry.get("tool_calls"), list):
                fixed_tcs = []
                for tc in entry["tool_calls"]:
                    tc_copy = dict(tc)
                    fn_src = tc_copy.get("function") if isinstance(tc_copy.get("function"), dict) else tc_copy
                    if isinstance(fn_src, dict):
                        fn = dict(fn_src)
                        raw_a = fn.get("arguments", {})
                        if isinstance(raw_a, str):
                            try:
                                parsed = json.loads(raw_a)
                                fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                            except Exception:
                                fn["arguments"] = {}
                        elif not isinstance(raw_a, dict):
                            fn["arguments"] = {}
                        tc_copy["function"] = fn
                    fixed_tcs.append(tc_copy)
                entry["tool_calls"] = fixed_tcs
                if entry.get("role") == "assistant" and "name" in entry:
                    tc_names = {
                        tc["function"].get("name") for tc in fixed_tcs if isinstance(tc.get("function"), dict)
                    }
                    if tc_names != {entry["name"]}:
                        entry.pop("name", None)
            norm.append(entry)

        if self.concise_tools and tools:
            sys_idx = next((i for i, m in enumerate(norm) if m.get("role") == "system"), None)
            if sys_idx is not None:
                cur_sys = norm[sys_idx].get("content", "")
                if "Tool-use efficiency:" not in cur_sys:
                    norm[sys_idx]["content"] = f"{cur_sys}\n\n{_CONCISE_TOOL_HINT}" if cur_sys else _CONCISE_TOOL_HINT
            else:
                norm.insert(0, {"role": "system", "content": _CONCISE_TOOL_HINT})

        if self.template is not None:
            kwargs = {"messages": norm, "reasoning_effort": eff}
            if tools:
                kwargs["tools"] = tools
            return self.template.render(**kwargs)
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in norm) + "\nassistant:"

    def _prefill_with_cache(self, prompt_ids, samp):
        """Run prefill with optional multi-turn in-memory prefix reuse; returns (first_tok, last_feat, reused_toks)."""
        reused = 0
        start_idx = 0
        if (
            self.prefix_cache_enabled
            and self._prefix_snap is not None
            and hasattr(self.engine, "restore_prefix")
        ):
            cached_ids = self._prefix_snap["ids"]
            lim = min(len(cached_ids), len(prompt_ids) - 1)
            lcp = 0
            while lcp < lim and cached_ids[lcp] == prompt_ids[lcp]:
                lcp += 1
            # Full exact prefix hit when prompt strictly extends cached prompt
            if lcp == len(cached_ids) and lcp > 0:
                self.engine.restore_prefix(self._prefix_snap["snap"], self.drafter)
                reused = lcp
                start_idx = lcp

        if start_idx == 0:
            self.engine.reset_cache()
            if self.drafter is not None:
                self.drafter.reset_cache()

        prompt_t = torch.tensor(prompt_ids, dtype=torch.long)
        logits, last_feat = None, None
        for i in range(start_idx, len(prompt_ids), self.chunk_size):
            sub = prompt_t[i:i + self.chunk_size]
            if self.drafter is None:
                logits = self.engine.forward_tokens_eager(sub, self.engine.pos, return_aux=False, last_logit_only=True)
            else:
                logits, aux = self.engine.forward_tokens_eager(sub, self.engine.pos, return_aux=True, last_logit_only=True)
                pos_t = torch.arange(self.engine.pos, self.engine.pos + sub.numel(), device=self.engine.dev_io, dtype=torch.long)
                self.drafter.store_context_kv(aux, pos_t)
                last_feat = aux[-1:]
            self.engine.pos += sub.numel()

        # Sample or argmax first token from final prompt logits
        row_l = logits[-1].float().cpu()
        if prompt_ids and (samp["repetition_penalty"] != 1.0 or samp["presence_penalty"] != 0.0):
            for tid_s in set(prompt_ids):
                if 0 <= tid_s < row_l.numel():
                    if samp["repetition_penalty"] != 1.0:
                        rp = samp["repetition_penalty"]
                        row_l[tid_s] = row_l[tid_s] / rp if row_l[tid_s] > 0.0 else row_l[tid_s] * rp
                    if samp["presence_penalty"] != 0.0:
                        row_l[tid_s] = row_l[tid_s] - samp["presence_penalty"]

        gen = None
        if samp["seed"] is not None:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(samp["seed"]))

        if samp["temperature"] <= 0.0:
            first_tok = int(row_l.argmax().item())
        else:
            k_eff = max(1, min(samp["top_k"] if samp["top_k"] > 0 else 128, 128))
            tv, ti = torch.topk(row_l, k_eff)
            sc_v = tv / max(samp["temperature"], 1e-5)
            pr = torch.softmax(sc_v - sc_v[0], dim=-1)
            if samp["min_p"] > 0.0:
                kp = pr >= (samp["min_p"] * float(pr[0].item()))
                kp[0] = True
                pr, ti = pr[kp], ti[kp]
            if 0.0 < samp["top_p"] < 1.0 and pr.numel() > 1:
                cs = torch.cumsum(pr, dim=-1)
                kp = (cs - pr) < samp["top_p"]
                kp[0] = True
                pr, ti = pr[kp], ti[kp]
            pr = pr / pr.sum().clamp(min=1e-12)
            first_tok = int(ti[int(torch.multinomial(pr, 1, generator=gen).item())].item())

        if (
            self.prefix_cache_enabled
            and hasattr(self.engine, "snapshot_prefix")
            and len(prompt_ids) >= 256
        ):
            try:
                snap = self.engine.snapshot_prefix(first_tok, last_feat, self.drafter)
                self._prefix_snap = {"ids": list(prompt_ids), "snap": snap}
            except Exception as e:
                _log(f"WARNING: prefix snapshot skipped: {e}")

        return first_tok, last_feat, reused, gen

    def start_stream(self, prompt, max_new_tokens, stop_seqs=None, cancel_event=None, req_meta=None, sampling=None):
        prompt_ids = self.tok.encode(prompt).ids
        if not prompt_ids:
            prompt_ids = [self.proto_ids["endoftext"]]
        if len(prompt_ids) >= self.slots - 16:
            raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_model_len {self.slots}")
        max_avail = max(1, self.slots - len(prompt_ids) - 16)
        n_gen = max(1, min(int(max_new_tokens or self.max_gen), self.max_gen, max_avail))

        samp = sampling or self.resolve_sampling({})
        stochastic = (samp["temperature"] > 0.0 or samp["repetition_penalty"] != 1.0 or samp["presence_penalty"] != 0.0)

        meta_in = req_meta or {}
        req_id = meta_in.get("req_id") or uuid.uuid4().hex[:6]
        route = meta_in.get("route") or "internal"
        stream_flag = bool(meta_in.get("stream", False))
        eff_used = meta_in.get("effort", self.default_effort)
        num_tools = int(meta_in.get("tools", 0))
        _log(
            f"[{req_id}] req {route} | stream={stream_flag} | prompt={len(prompt_ids)} tok | "
            f"max_gen={n_gen} | effort={eff_used} | T={samp['temperature']:.2f} | tools={num_tools}"
        )

        ev_q = queue.Queue()
        parser = InklingTokenStreamParser(self.tok, self.proto_ids, stop_seqs)

        def worker():
            t0 = time.perf_counter()
            t_first, t_prefill_start, t_prefill_end, t_decode_start = [None], [None], [None], [None]
            streamed_count, decode_toks, hit_eos, stop_detail, steps = [0], [0], [False], [None], [0]
            all_ids = []
            reused_toks = [0]

            stat_lock = threading.Lock()
            stop_log = threading.Event()
            prog = {
                "phase": "queued", "t_active": None, "gen_toks": 0, "decode_toks": 0,
                "steps": 0, "think_chars": 0, "content_chars": 0, "tool_chars": 0,
                "tools": 0, "active_tool": "", "parser_state": "IDLE", "t_decode_start": None,
            }

            def set_prog(**kw):
                with stat_lock:
                    prog.update(kw)

            def sync_prog(phase=None):
                active_tool = parser.active_tool_name or (
                    parser.header_name if parser.state in ("TOOL_JSON", "TOOL_TEXT") else ""
                )
                kw = {
                    "gen_toks": len(all_ids), "decode_toks": decode_toks[0], "steps": steps[0],
                    "think_chars": parser.think_chars, "content_chars": parser.content_chars,
                    "tool_chars": parser.tool_chars + len(parser.tool_buf),
                    "tools": parser.completed_tools, "active_tool": active_tool, "parser_state": parser.state,
                }
                if phase is not None:
                    kw["phase"] = phase
                set_prog(**kw)

            def log_reporter():
                while not stop_log.wait(self.log_interval):
                    now = time.perf_counter()
                    with stat_lock:
                        st = dict(prog)
                        pos_now = int(getattr(self.engine, "pos", 0))
                    phase = st["phase"]
                    if phase == "queued":
                        _log(f"[{req_id}] [progress] queued | prompt={len(prompt_ids)} tok | wait={now - t0:.1f}s")
                    elif phase == "prefill":
                        done_p = min(max(0, pos_now), len(prompt_ids))
                        pct = (100.0 * done_p / len(prompt_ids)) if prompt_ids else 100.0
                        el = max(1e-3, now - (st["t_active"] or t0))
                        _log(
                            f"[{req_id}] [progress] prefill {done_p}/{len(prompt_ids)} tok ({pct:.0f}%) | "
                            f"{done_p / el:.1f} tok/s (elapsed {el:.1f}s)"
                        )
                    elif phase == "decode":
                        dec, stp, d_t0 = st["decode_toks"], st["steps"], st["t_decode_start"]
                        if d_t0 is not None and dec > 0:
                            rate_str = f"{dec / max(1e-3, now - d_t0):.1f} tok/s (avg {dec / max(1, stp):.2f} tok/step, elapsed {now - t0:.1f}s)"
                        else:
                            rate_str = f"warming decode (elapsed {now - t0:.1f}s)"
                        tool_info = f"tool={st['tool_chars']}c" + (f"({st['active_tool']})" if st["active_tool"] else "")
                        _log(
                            f"[{req_id}] [progress] prompt={len(prompt_ids)} tok | gen={st['gen_toks']}/{n_gen} tok | "
                            f"think={st['think_chars']}c content={st['content_chars']}c {tool_info} tools={st['tools']} | {rate_str}"
                        )

            rep_thread = threading.Thread(target=log_reporter, daemon=True) if self.log_interval > 0 else None
            if rep_thread is not None:
                rep_thread.start()

            def stop_requested():
                if cancel_event is not None and cancel_event.is_set():
                    stop_detail[0] = stop_detail[0] or "cancelled"
                    return True
                if hit_eos[0] or parser.stopped_by_seq:
                    return True
                if streamed_count[0] >= n_gen:
                    stop_detail[0] = stop_detail[0] or "max_tokens"
                    return True
                return False

            last_loop_chk = [0]

            def check_repeat_loop():
                if not self.loop_guard or (decode_toks[0] - last_loop_chk[0]) < 16:
                    return False
                last_loop_chk[0] = decode_toks[0]
                rep = _detect_repeat_loop(all_ids)
                if rep is None:
                    return False
                rep_p, rep_cnt, rep_toks = rep
                stop_detail[0] = "repeat_loop"
                _log(f"[{req_id}] WARNING: Repetition loop detected (period={rep_p} tok x{rep_cnt}, {rep_toks} tok); stopping early")
                return True

            def accept_tokens(tids, from_prefill=False):
                stop_now = False
                for raw_tid in tids:
                    tid = int(raw_tid)
                    if cancel_event is not None and cancel_event.is_set():
                        stop_detail[0] = "cancelled"
                        stop_now = True
                        break
                    if tid in self.stop_ids:
                        hit_eos[0] = True
                        stop_detail[0] = self.stop_names.get(tid, f"tid:{tid}")
                        stop_now = True
                        break
                    if streamed_count[0] >= n_gen:
                        stop_detail[0] = "max_tokens"
                        stop_now = True
                        break
                    if t_first[0] is None:
                        t_first[0] = time.perf_counter()
                    streamed_count[0] += 1
                    if not from_prefill:
                        decode_toks[0] += 1
                    all_ids.append(tid)
                    for ev in parser.feed_tokens([tid]):
                        ev_q.put(ev)
                    if parser.stopped_by_seq:
                        hit_eos[0] = True
                        stop_detail[0] = "stop_seq"
                        stop_now = True
                        break
                if stop_now:
                    raise _StopGeneration()

            try:
                with self.lock, torch.inference_mode():
                    try:
                        t_prefill_start[0] = time.perf_counter()
                        set_prog(phase="prefill", t_active=t_prefill_start[0])
                        anchor_tok, last_feat, reused, gen = self._prefill_with_cache(prompt_ids, samp)
                        reused_toks[0] = reused
                        t_prefill_end[0] = time.perf_counter()
                        p_dt = max(1e-3, t_prefill_end[0] - t_prefill_start[0])
                        new_p = len(prompt_ids) - reused
                        if self.log_interval > 0 and (p_dt >= 5.0 or reused > 0):
                            _log(
                                f"[{req_id}] [prefill] {new_p} new tok (cached {reused}/{len(prompt_ids)}) "
                                f"in {p_dt:.2f}s ({len(prompt_ids) / p_dt:.1f} eff tok/s)"
                            )
                        try:
                            accept_tokens([anchor_tok], from_prefill=True)
                        finally:
                            sync_prog(phase="decode")

                        use_penalties = (samp["repetition_penalty"] != 1.0 or samp["presence_penalty"] != 0.0)
                        seen_set = (set(prompt_ids) | {anchor_tok}) if use_penalties else None

                        if not stop_requested():
                            if self.drafter is not None:
                                num_draft = self.num_draft
                                tp2_draft = hasattr(self.drafter, "launch")
                                use_conf = tp2_draft and self.draft_min_p > 0.0 and hasattr(self.drafter, "launch_with_conf")
                                m_targets = list(range(2, num_draft + 2)) if use_conf else [num_draft + 1]
                                for m_v in m_targets:
                                    if m_v not in self.engine._graphs:
                                        self.engine._capture_tp2_graphs(m_v)
                                ctx_buf_r = self._draft_ctx_r if tp2_draft else None
                                aux_buf = self.engine._graphs[num_draft + 1]["aux"]
                                for r in (range(2) if tp2_draft else [1]):
                                    with torch.cuda.device(self.engine.devs[r]):
                                        dst_init = ctx_buf_r[r][0] if tp2_draft else self.engine._graphs[num_draft + 1]["aux_r"][r][0]
                                        dst_init.copy_(last_feat[0].to(self.engine.devs[r]))
                                torch.cuda.synchronize(0)
                                torch.cuda.synchronize(1)
                                if tp2_draft:
                                    self.drafter.warm_step_graphs(num_draft, ctx_buf_r, self.engine.pos, self.engine.pos + n_gen + num_draft + 1, with_conf=use_conf)
                                else:
                                    self.drafter.warm_step_graphs(num_draft, aux_buf, self.engine.pos, self.engine.pos + n_gen + num_draft + 1)
                                n_commit = 1
                                torch.cuda.synchronize(0)
                                torch.cuda.synchronize(1)
                                t_decode_start[0] = time.perf_counter()
                                set_prog(t_decode_start=t_decode_start[0])

                                max_pos_limit = min(self.slots, getattr(self.drafter, "max_seq_len", self.slots))
                                block_sz = getattr(self.drafter, "block_size", 8)
                                pos_margin = max(ctx_buf_r[0].size(0) if tp2_draft else (num_draft + 1), block_sz)

                                while not stop_requested():
                                    if self.engine.pos + pos_margin >= max_pos_limit:
                                        stop_detail[0] = "kv_limit"
                                        break
                                    if tp2_draft:
                                        if use_conf:
                                            d_out, d_conf = self.drafter.launch_with_conf(
                                                anchor_tok, self.engine.pos, num_draft, n_commit,
                                                ctx_buf_r, self.engine.streams,
                                            )
                                            self.engine.streams[0].synchronize()
                                            self.engine.streams[1].synchronize()
                                            c0 = d_conf[0].cpu()
                                            c1 = d_conf[1].cpu()
                                            m_all = torch.maximum(c0[:, 0], c1[:, 0])
                                            lse_all = torch.logaddexp(c0[:, 1], c1[:, 1])
                                            p_top1 = torch.exp(m_all - lse_all).tolist()
                                            k_keep = 0
                                            while k_keep < num_draft and p_top1[k_keep] >= self.draft_min_p:
                                                k_keep += 1
                                            k_keep = max(1, k_keep)
                                        else:
                                            d_out = self.drafter.launch(
                                                anchor_tok, self.engine.pos, num_draft, n_commit,
                                                ctx_buf_r, self.engine.streams,
                                            )
                                            k_keep = num_draft

                                        M_verify = k_keep + 1
                                        gd = self.engine._graphs[M_verify]
                                        self.engine.snapshot_all_conv()
                                        for r in range(2):
                                            with torch.cuda.device(self.engine.devs[r]), torch.cuda.stream(self.engine.streams[r]):
                                                gd["toks"][r][0:1].fill_(anchor_tok)
                                                gd["toks"][r][1:].copy_(d_out[r][:k_keep])
                                                gd["pos"][r].fill_(self.engine.pos)
                                                gd["g"][r].replay()
                                        self.engine.streams[0].synchronize()
                                        self.engine.streams[1].synchronize()
                                        draft_toks = d_out[1][:k_keep].tolist()
                                    else:
                                        k_keep = num_draft
                                        M_verify = k_keep + 1
                                        gd = self.engine._graphs[M_verify]
                                        draft_toks = self.drafter.draft_block(
                                            anchor_tok, self.engine.pos, None,
                                            num_draft=num_draft, ctx_feats=aux_buf, n_commit=n_commit,
                                        )
                                        self.engine.snapshot_all_conv()
                                        t_cpu = torch.tensor([anchor_tok, *draft_toks], dtype=torch.long)
                                        for r in range(2):
                                            with torch.cuda.device(self.engine.devs[r]), torch.cuda.stream(self.engine.streams[r]):
                                                gd["toks"][r].copy_(t_cpu, non_blocking=True)
                                                gd["pos"][r].fill_(self.engine.pos)
                                                gd["g"][r].replay()
                                        self.engine.streams[0].synchronize()
                                        self.engine.streams[1].synchronize()

                                    if not stochastic:
                                        target_preds = self.engine._merge_preds(gd, M_verify)
                                        n_accept = 0
                                        for i in range(k_keep):
                                            if target_preds[i] == draft_toks[i]:
                                                n_accept += 1
                                            else:
                                                break
                                        bonus_tok = int(target_preds[n_accept])
                                    else:
                                        prefetched = (
                                            gd["top_vals"][0].cpu().float(),
                                            gd["top_idxs"][0].cpu().long(),
                                            gd["top_vals"][1].cpu().float(),
                                            gd["top_idxs"][1].cpu().long() + self.engine.vocab_split,
                                        )
                                        n_accept = 0
                                        bonus_tok = None
                                        hist_step = set(seen_set) if seen_set is not None else None
                                        for i in range(k_keep):
                                            dtok = int(draft_toks[i])
                                            cand_tok, p_dtok = self.engine._sample_from_sharded_topk(
                                                gd, i, hist_step,
                                                temperature=samp["temperature"], top_p=samp["top_p"],
                                                top_k=samp["top_k"], min_p=samp["min_p"],
                                                repetition_penalty=samp["repetition_penalty"],
                                                presence_penalty=samp["presence_penalty"],
                                                generator=gen, reject_tok=dtok, prefetched=prefetched,
                                            )
                                            u = float(torch.rand((), generator=gen).item()) if samp["temperature"] > 0.0 else (1.0 if cand_tok == dtok else 2.0)
                                            if p_dtok >= 1.0 or u < p_dtok:
                                                n_accept += 1
                                                if hist_step is not None:
                                                    hist_step.add(dtok)
                                            else:
                                                bonus_tok = cand_tok
                                                break
                                        if bonus_tok is None:
                                            bonus_tok, _ = self.engine._sample_from_sharded_topk(
                                                gd, k_keep, hist_step,
                                                temperature=samp["temperature"], top_p=samp["top_p"],
                                                top_k=samp["top_k"], min_p=samp["min_p"],
                                                repetition_penalty=samp["repetition_penalty"],
                                                presence_penalty=samp["presence_penalty"],
                                                generator=gen, prefetched=prefetched,
                                            )

                                    n_commit = n_accept + 1
                                    if n_commit < M_verify:
                                        self.engine.rollback_all_conv(n_commit)
                                    self.engine.pos += n_commit
                                    if tp2_draft:
                                        for r in range(2):
                                            with torch.cuda.device(self.engine.devs[r]), torch.cuda.stream(self.engine.streams[r]):
                                                ctx_buf_r[r][:n_commit].copy_(gd["aux_r"][r][:n_commit])

                                    step_emitted = [*[int(x) for x in draft_toks[:n_accept]], int(bonus_tok)]
                                    anchor_tok = int(bonus_tok)
                                    if seen_set is not None:
                                        seen_set.update(step_emitted)
                                    before_dec = decode_toks[0]
                                    try:
                                        accept_tokens(step_emitted, from_prefill=False)
                                    finally:
                                        if decode_toks[0] > before_dec:
                                            steps[0] += 1
                                        sync_prog()
                                    if check_repeat_loop():
                                        break
                            else:
                                if self.engine.use_cuda_graph and 1 not in self.engine._graphs:
                                    self.engine._capture_tp2_graphs(1)
                                t_decode_start[0] = time.perf_counter()
                                set_prog(t_decode_start=t_decode_start[0])
                                next_tok = anchor_tok
                                while not stop_requested():
                                    if self.engine.pos + 1 >= self.slots:
                                        stop_detail[0] = "kv_limit"
                                        break
                                    if not stochastic:
                                        preds, _ = self.engine.forward_greedy_tp2([next_tok], self.engine.pos)
                                    else:
                                        preds, _ = self.engine.forward_sample_tp2(
                                            [next_tok], self.engine.pos, seen_set,
                                            temperature=samp["temperature"], top_p=samp["top_p"],
                                            top_k=samp["top_k"], min_p=samp["min_p"],
                                            repetition_penalty=samp["repetition_penalty"],
                                            presence_penalty=samp["presence_penalty"],
                                            generator=gen,
                                        )
                                    self.engine.pos += 1
                                    next_tok = int(preds[0])
                                    if seen_set is not None:
                                        seen_set.add(next_tok)
                                    before_dec = decode_toks[0]
                                    try:
                                        accept_tokens([next_tok], from_prefill=False)
                                    finally:
                                        if decode_toks[0] > before_dec:
                                            steps[0] += 1
                                        sync_prog()
                                    if check_repeat_loop():
                                        break
                    except _StopGeneration:
                        pass
                    finally:
                        for g in range(torch.cuda.device_count()):
                            torch.cuda.synchronize(g)

                pre_fin_tool = parser.active_tool_name or (
                    parser.header_name if parser.state in ("TOOL_JSON", "TOOL_TEXT") else ""
                )
                fin_evs, truncated_tool = parser.finish(hit_eos[0])
                for ev in fin_evs:
                    ev_q.put(ev)

                stop_log.set()
                if rep_thread is not None:
                    rep_thread.join(timeout=1.0)

                t_end = time.perf_counter()
                dt = t_end - t0
                ttft = (t_first[0] - t0) if t_first[0] is not None else dt
                if t_decode_start[0] is not None and decode_toks[0] > 0:
                    tps = decode_toks[0] / max(1e-3, t_end - t_decode_start[0])
                else:
                    tps = len(all_ids) / max(1e-3, dt)
                avg_acc = (decode_toks[0] / steps[0]) if steps[0] > 0 else 1.0
                if truncated_tool or stop_detail[0] == "repeat_loop":
                    finish = "length"
                elif parser.completed_tools > 0:
                    finish = "tool_calls"
                else:
                    finish = "stop" if hit_eos[0] else "length"

                prefill_str = ""
                if t_prefill_start[0] is not None and t_prefill_end[0] is not None:
                    p_dt = max(1e-3, t_prefill_end[0] - t_prefill_start[0])
                    cache_tag = f", cached {reused_toks[0]}" if reused_toks[0] > 0 else ""
                    prefill_str = f" (prefill {len(prompt_ids) / p_dt:.1f} tok/s{cache_tag})"

                _log(
                    f"[{req_id}] prompt={len(prompt_ids)} tok{prefill_str} | gen={len(all_ids)}/{n_gen} tok | "
                    f"think={parser.think_chars}c content={parser.content_chars}c tool={parser.tool_chars}c "
                    f"tools={parser.completed_tools} | finish={finish} | ttft={ttft:.2f}s | "
                    f"decode {tps:.1f} tok/s (avg {avg_acc:.2f} tok/step, wall {dt:.2f}s)"
                )
                ev_q.put(("done", {
                    "prompt_tokens": len(prompt_ids),
                    "cached_tokens": reused_toks[0],
                    "completion_tokens": len(all_ids),
                    "finish_reason": finish,
                }))
            except Exception as e:
                stop_log.set()
                if rep_thread is not None:
                    rep_thread.join(timeout=1.0)
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                _log(f"[{req_id}] Worker error: {e}")
                traceback.print_exc()
                ev_q.put(("error", str(e)))
            finally:
                stop_log.set()

        threading.Thread(target=worker, daemon=True).start()
        return len(prompt_ids), ev_q


def make_handler(rt: LoopT4Runtime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _auth_ok(self):
            if not rt.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            xkey = self.headers.get("x-api-key", "")
            return auth == f"Bearer {rt.api_key}" or xkey == rt.api_key

        def _send_cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, code, payload):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self._send_cors()
            self.end_headers()
            self.wfile.write(raw)

        def _start_sse(self):
            self._sse_started = True
            self.close_connection = True
            self._chunked = self.request_version != "HTTP/1.0"
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception:
                pass
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("X-Accel-Buffering", "no")
            if self._chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self._send_cors()
            self.end_headers()
            self.wfile.flush()

        def _sse_write(self, data_str):
            raw = data_str.encode("utf-8")
            if not raw:
                return
            if self._chunked:
                self.wfile.write(f"{len(raw):x}\r\n".encode("ascii") + raw + b"\r\n")
            else:
                self.wfile.write(raw)
            self.wfile.flush()

        def _end_sse(self):
            try:
                if getattr(self, "_chunked", False):
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
            except Exception:
                pass

        def _read_json(self):
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _collect_all(self, ev_q):
            think, content, tcs, meta, pending = [], [], [], {}, {}
            while True:
                kind, payload = ev_q.get()
                if kind == "thinking":
                    think.append(payload)
                elif kind == "content":
                    content.append(payload)
                elif kind == "tool_call_start":
                    pending[payload["id"]] = {"id": payload["id"], "name": payload["name"], "parts": []}
                elif kind == "tool_call_delta":
                    if payload["id"] in pending:
                        pending[payload["id"]]["parts"].append(payload["delta"])
                elif kind == "tool_call_end":
                    item = pending.pop(payload["id"], None)
                    if item is not None:
                        args_str = "".join(item["parts"])
                        try:
                            args_dict = json.loads(args_str)
                            if not isinstance(args_dict, dict):
                                args_dict = {"value": args_dict}
                        except Exception:
                            args_dict = {}
                        tcs.append({
                            "id": item["id"], "name": item["name"],
                            "input": args_dict, "arguments_json": args_str,
                        })
                elif kind == "done":
                    meta = payload
                    break
                elif kind == "error":
                    raise RuntimeError(payload)
            return "".join(think).strip(), "".join(content).strip(), tcs, meta

        def _clean_path(self):
            return self.path.split("?", 1)[0].rstrip("/") or "/"

        def do_OPTIONS(self):
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self._clean_path()
            if path == "/health":
                return self._send_json(200, {"status": "ok", "backend": "loopt4", "slots": rt.slots, "live_stream": rt.live_hook_ok})
            if not self._auth_ok():
                return self._send_json(401, {"error": {"message": "Invalid API key"}})
            model_obj = {
                "id": rt.model_id, "object": "model", "created": int(time.time()),
                "owned_by": "loopt4", "max_model_len": rt.slots,
            }
            if path == "/v1/models":
                return self._send_json(200, {"object": "list", "data": [model_obj]})
            if path.startswith("/v1/models/"):
                return self._send_json(200, model_obj)
            self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self):
            self._sse_started = False
            if not self._auth_ok():
                return self._send_json(401, {"error": {"message": "Invalid API key"}})
            try:
                path = self._clean_path()
                body = self._read_json()
                if path == "/v1/chat/completions":
                    self._handle_openai_chat(body)
                elif path == "/v1/completions":
                    self._handle_openai_comp(body)
                elif path == "/v1/responses":
                    self._handle_openai_responses(body)
                elif path == "/v1/messages":
                    self._handle_anthropic_messages(body)
                elif path == "/v1/messages/count_tokens":
                    self._handle_anthropic_count_tokens(body)
                else:
                    self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                _log(f"Request error on {self.path}: {e}")
                traceback.print_exc()
                if not self._sse_started:
                    try:
                        code = 400 if isinstance(e, ValueError) else 500
                        self._send_json(code, {"error": {"message": str(e)}})
                    except Exception:
                        pass

        def _handle_openai_chat(self, body):
            stream = bool(body.get("stream", False))
            max_tok = max(1, int(body.get("max_completion_tokens") or body.get("max_tokens") or rt.max_gen))
            stop = body.get("stop")
            eff = _extract_request_effort(body, rt.default_effort)
            samp = rt.resolve_sampling(body)
            tools = body.get("tools")
            prompt = rt.render_prompt(body.get("messages", []), tools, eff)
            cid = f"chatcmpl-{uuid.uuid4().hex[:20]}"
            created = int(time.time())
            cancel = threading.Event()
            _, ev_q = rt.start_stream(
                prompt, max_tok, stop, cancel,
                req_meta={"req_id": cid[-6:], "route": "POST /v1/chat/completions", "stream": stream, "effort": eff, "tools": len(tools or [])},
                sampling=samp,
            )

            if not stream:
                think, content, tcs, meta = self._collect_all(ev_q)
                msg = {"role": "assistant", "content": content if content else (None if tcs else "")}
                if think:
                    msg["reasoning_content"] = think
                if tcs:
                    msg["tool_calls"] = [{
                        "id": tc["id"], "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments_json"]},
                    } for tc in tcs]
                return self._send_json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": rt.model_id,
                    "choices": [{"index": 0, "message": msg, "finish_reason": meta["finish_reason"]}],
                    "usage": {
                        "prompt_tokens": meta["prompt_tokens"],
                        "completion_tokens": meta["completion_tokens"],
                        "total_tokens": meta["prompt_tokens"] + meta["completion_tokens"],
                        "prompt_tokens_details": {"cached_tokens": meta.get("cached_tokens", 0)},
                    },
                })

            self._start_sse()
            tool_idx_map, next_tool_idx = {}, 0
            try:
                self._sse_write("data: " + json.dumps({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": rt.model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }) + "\n\n")
                while True:
                    try:
                        kind, payload = ev_q.get(timeout=10.0)
                    except queue.Empty:
                        self._sse_write(": keepalive\n\n")
                        continue
                    if kind == "thinking":
                        self._sse_write("data: " + json.dumps({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": rt.model_id,
                            "choices": [{"index": 0, "delta": {"reasoning_content": payload}, "finish_reason": None}],
                        }) + "\n\n")
                    elif kind == "content":
                        self._sse_write("data: " + json.dumps({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": rt.model_id,
                            "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                        }) + "\n\n")
                    elif kind == "tool_call_start":
                        idx = next_tool_idx
                        next_tool_idx += 1
                        tool_idx_map[payload["id"]] = idx
                        self._sse_write("data: " + json.dumps({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": rt.model_id,
                            "choices": [{"index": 0, "delta": {"tool_calls": [{
                                "index": idx, "id": payload["id"], "type": "function",
                                "function": {"name": payload["name"], "arguments": ""},
                            }]}, "finish_reason": None}],
                        }) + "\n\n")
                    elif kind == "tool_call_delta":
                        idx = tool_idx_map.get(payload["id"])
                        if idx is not None and payload["delta"]:
                            self._sse_write("data: " + json.dumps({
                                "id": cid, "object": "chat.completion.chunk", "created": created, "model": rt.model_id,
                                "choices": [{"index": 0, "delta": {"tool_calls": [{
                                    "index": idx, "function": {"arguments": payload["delta"]},
                                }]}, "finish_reason": None}],
                            }) + "\n\n")
                    elif kind == "done":
                        meta = payload
                        self._sse_write("data: " + json.dumps({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": rt.model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": meta["finish_reason"]}],
                            "usage": {
                                "prompt_tokens": meta["prompt_tokens"],
                                "completion_tokens": meta["completion_tokens"],
                                "total_tokens": meta["prompt_tokens"] + meta["completion_tokens"],
                                "prompt_tokens_details": {"cached_tokens": meta.get("cached_tokens", 0)},
                            },
                        }) + "\n\n")
                        self._sse_write("data: [DONE]\n\n")
                        break
                    elif kind == "error":
                        self._sse_write("data: " + json.dumps({"error": {"message": payload}}) + "\n\n")
                        self._sse_write("data: [DONE]\n\n")
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel.set()
            finally:
                self._end_sse()

        def _handle_openai_comp(self, body):
            stream = bool(body.get("stream", False))
            prompt = body.get("prompt", "")
            if isinstance(prompt, list):
                prompt = prompt[0] if prompt else ""
            max_tok = max(1, int(body.get("max_tokens") or rt.max_gen))
            stop = body.get("stop")
            samp = rt.resolve_sampling(body)
            cid = f"cmpl-{uuid.uuid4().hex[:20]}"
            created = int(time.time())
            cancel = threading.Event()
            _, ev_q = rt.start_stream(
                prompt, max_tok, stop, cancel,
                req_meta={"req_id": cid[-6:], "route": "POST /v1/completions", "stream": stream, "effort": "raw", "tools": 0},
                sampling=samp,
            )

            if not stream:
                _, content, _, meta = self._collect_all(ev_q)
                return self._send_json(200, {
                    "id": cid, "object": "text_completion", "created": created, "model": rt.model_id,
                    "choices": [{"index": 0, "text": content, "finish_reason": meta["finish_reason"]}],
                    "usage": {
                        "prompt_tokens": meta["prompt_tokens"],
                        "completion_tokens": meta["completion_tokens"],
                        "total_tokens": meta["prompt_tokens"] + meta["completion_tokens"],
                    },
                })
            self._start_sse()
            try:
                while True:
                    try:
                        kind, payload = ev_q.get(timeout=10.0)
                    except queue.Empty:
                        self._sse_write(": keepalive\n\n")
                        continue
                    if kind in ("thinking", "content"):
                        self._sse_write("data: " + json.dumps({
                            "id": cid, "object": "text_completion", "created": created, "model": rt.model_id,
                            "choices": [{"index": 0, "text": payload, "finish_reason": None}],
                        }) + "\n\n")
                    elif kind == "done":
                        self._sse_write("data: " + json.dumps({
                            "id": cid, "object": "text_completion", "created": created, "model": rt.model_id,
                            "choices": [{"index": 0, "text": "", "finish_reason": payload["finish_reason"]}],
                        }) + "\n\n")
                        self._sse_write("data: [DONE]\n\n")
                        break
                    elif kind == "error":
                        self._sse_write("data: " + json.dumps({"error": {"message": payload}}) + "\n\n")
                        self._sse_write("data: [DONE]\n\n")
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel.set()
            finally:
                self._end_sse()

        def _handle_anthropic_count_tokens(self, body):
            eff = _extract_request_effort(body, rt.default_effort)
            msgs, tools = normalize_anthropic_messages(body)
            prompt = rt.render_prompt(msgs, tools, eff)
            return self._send_json(200, {"input_tokens": len(rt.tok.encode(prompt).ids)})

        def _handle_openai_responses(self, body):
            stream = bool(body.get("stream", False))
            max_tok = max(1, int(body.get("max_output_tokens") or rt.max_gen))
            stop = body.get("stop")
            eff = _extract_request_effort(body, rt.default_effort)
            samp = rt.resolve_sampling(body)
            prev_id = body.get("previous_response_id")
            prev_msgs = rt.responses_history.get(prev_id) if prev_id else None
            msgs, tools = normalize_responses_input(body, prev_msgs=prev_msgs)
            prompt = rt.render_prompt(msgs, tools, eff)
            resp_id = f"resp_{uuid.uuid4().hex[:24]}"
            created = float(int(time.time()))
            cancel = threading.Event()
            _, ev_q = rt.start_stream(
                prompt, max_tok, stop, cancel,
                req_meta={"req_id": resp_id[-6:], "route": "POST /v1/responses", "stream": stream, "effort": eff, "tools": len(tools or [])},
                sampling=samp,
            )

            def make_resp_obj(status, output=None, usage=None, error=None, incomplete_details=None):
                return {
                    "id": resp_id, "object": "response", "created_at": created, "status": status, "model": rt.model_id,
                    "output": output or [], "parallel_tool_calls": bool(body.get("parallel_tool_calls", True)),
                    "tool_choice": body.get("tool_choice", "auto"), "tools": body.get("tools") or [],
                    "temperature": samp["temperature"], "top_p": samp["top_p"], "max_output_tokens": max_tok,
                    "instructions": body.get("instructions"), "reasoning": body.get("reasoning"),
                    "error": error, "incomplete_details": incomplete_details, "usage": usage,
                }

            def make_usage(meta):
                pt, ct = meta["prompt_tokens"], meta["completion_tokens"]
                return {
                    "input_tokens": pt,
                    "input_tokens_details": {"cached_tokens": meta.get("cached_tokens", 0), "cache_write_tokens": 0},
                    "output_tokens": ct,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": pt + ct,
                }

            def save_history(think, content, tcs):
                if body.get("store", True) is False:
                    return
                asst = {"role": "assistant", "content": content}
                if think:
                    asst["reasoning_content"] = think
                if tcs:
                    asst["tool_calls"] = [{"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["input"]}} for tc in tcs]
                rt.responses_history[resp_id] = [*msgs, asst]
                rt.responses_order.append(resp_id)
                while len(rt.responses_order) > 64:
                    rt.responses_history.pop(rt.responses_order.pop(0), None)

            if not stream:
                think, content, tcs, meta = self._collect_all(ev_q)
                output = []
                if think:
                    output.append({"id": f"rs_{uuid.uuid4().hex[:16]}", "type": "reasoning", "status": "completed", "summary": [], "content": [{"type": "reasoning_text", "text": think}]})
                if content or not tcs:
                    output.append({"id": f"msg_{uuid.uuid4().hex[:16]}", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": content, "annotations": []}]})
                for tc in tcs:
                    output.append({"id": f"fc_{uuid.uuid4().hex[:16]}", "type": "function_call", "call_id": tc["id"], "name": tc["name"], "arguments": tc["arguments_json"], "status": "completed"})
                save_history(think, content, tcs)
                status = "incomplete" if meta["finish_reason"] == "length" else "completed"
                inc = {"reason": "max_output_tokens"} if status == "incomplete" else None
                return self._send_json(200, make_resp_obj(status, output, make_usage(meta), incomplete_details=inc))

            self._start_sse()
            seq = 0

            def emit(ev_name, data):
                nonlocal seq
                payload = dict(data, type=ev_name, sequence_number=seq)
                seq += 1
                self._sse_write(f"event: {ev_name}\ndata: " + json.dumps(payload) + "\n\n")

            output_items, open_kind, open_idx, open_item, open_parts = [], None, -1, None, []
            think_acc, content_acc, tcs_acc = [], [], []

            def close_open():
                nonlocal open_kind, open_item, open_parts
                if open_kind is None:
                    return
                full_txt = "".join(open_parts)
                if open_kind == "reasoning":
                    emit("response.reasoning_text.done", {"item_id": open_item["id"], "output_index": open_idx, "content_index": 0, "text": full_txt})
                    part = {"type": "reasoning_text", "text": full_txt}
                    emit("response.content_part.done", {"item_id": open_item["id"], "output_index": open_idx, "content_index": 0, "part": part})
                    open_item["content"], open_item["status"] = [part], "completed"
                    emit("response.output_item.done", {"output_index": open_idx, "item": open_item})
                elif open_kind == "message":
                    emit("response.output_text.done", {"item_id": open_item["id"], "output_index": open_idx, "content_index": 0, "text": full_txt, "logprobs": []})
                    part = {"type": "output_text", "text": full_txt, "annotations": []}
                    emit("response.content_part.done", {"item_id": open_item["id"], "output_index": open_idx, "content_index": 0, "part": part})
                    open_item["content"], open_item["status"] = [part], "completed"
                    emit("response.output_item.done", {"output_index": open_idx, "item": open_item})
                elif open_kind == "function_call":
                    emit("response.function_call_arguments.done", {"item_id": open_item["id"], "output_index": open_idx, "arguments": full_txt})
                    open_item["arguments"], open_item["status"] = full_txt, "completed"
                    emit("response.output_item.done", {"output_index": open_idx, "item": open_item})
                    try:
                        parsed_in = json.loads(full_txt) if full_txt.strip() else {}
                        if not isinstance(parsed_in, dict):
                            parsed_in = {"value": parsed_in}
                    except Exception:
                        parsed_in = {}
                    tcs_acc.append({"id": open_item["call_id"], "name": open_item["name"], "input": parsed_in, "arguments_json": full_txt})
                output_items.append(open_item)
                open_kind, open_item, open_parts = None, None, []

            try:
                base = make_resp_obj("in_progress")
                emit("response.created", {"response": base})
                emit("response.in_progress", {"response": base})
                while True:
                    try:
                        kind, payload = ev_q.get(timeout=10.0)
                    except queue.Empty:
                        self._sse_write(": keepalive\n\n")
                        continue
                    if kind == "thinking":
                        think_acc.append(payload)
                        if open_kind != "reasoning":
                            close_open()
                            open_idx += 1
                            open_kind, open_parts = "reasoning", []
                            open_item = {"id": f"rs_{uuid.uuid4().hex[:16]}", "type": "reasoning", "status": "in_progress", "summary": [], "content": []}
                            emit("response.output_item.added", {"output_index": open_idx, "item": open_item})
                            emit("response.content_part.added", {"item_id": open_item["id"], "output_index": open_idx, "content_index": 0, "part": {"type": "reasoning_text", "text": ""}})
                        open_parts.append(payload)
                        emit("response.reasoning_text.delta", {"item_id": open_item["id"], "output_index": open_idx, "content_index": 0, "delta": payload})
                    elif kind == "content":
                        content_acc.append(payload)
                        if open_kind != "message":
                            close_open()
                            open_idx += 1
                            open_kind, open_parts = "message", []
                            open_item = {"id": f"msg_{uuid.uuid4().hex[:16]}", "type": "message", "role": "assistant", "status": "in_progress", "content": []}
                            emit("response.output_item.added", {"output_index": open_idx, "item": open_item})
                            emit("response.content_part.added", {"item_id": open_item["id"], "output_index": open_idx, "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})
                        open_parts.append(payload)
                        emit("response.output_text.delta", {"item_id": open_item["id"], "output_index": open_idx, "content_index": 0, "delta": payload, "logprobs": []})
                    elif kind == "tool_call_start":
                        close_open()
                        open_idx += 1
                        open_kind, open_parts = "function_call", []
                        open_item = {"id": f"fc_{uuid.uuid4().hex[:16]}", "type": "function_call", "call_id": payload["id"], "name": payload["name"], "arguments": "", "status": "in_progress"}
                        emit("response.output_item.added", {"output_index": open_idx, "item": open_item})
                    elif kind == "tool_call_delta":
                        if open_kind == "function_call" and open_item["call_id"] == payload["id"] and payload["delta"]:
                            open_parts.append(payload["delta"])
                            emit("response.function_call_arguments.delta", {"item_id": open_item["id"], "output_index": open_idx, "delta": payload["delta"]})
                    elif kind == "tool_call_end":
                        if open_kind == "function_call" and open_item["call_id"] == payload["id"]:
                            close_open()
                    elif kind == "done":
                        close_open()
                        if not output_items:
                            open_idx += 1
                            empty_item = {"id": f"msg_{uuid.uuid4().hex[:16]}", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "", "annotations": []}]}
                            emit("response.output_item.added", {"output_index": open_idx, "item": dict(empty_item, status="in_progress", content=[])})
                            emit("response.output_item.done", {"output_index": open_idx, "item": empty_item})
                            output_items.append(empty_item)
                        meta = payload
                        save_history("".join(think_acc).strip(), "".join(content_acc).strip(), tcs_acc)
                        status = "incomplete" if meta["finish_reason"] == "length" else "completed"
                        inc = {"reason": "max_output_tokens"} if status == "incomplete" else None
                        ev_name = "response.incomplete" if status == "incomplete" else "response.completed"
                        emit(ev_name, {"response": make_resp_obj(status, output_items, make_usage(meta), incomplete_details=inc)})
                        break
                    elif kind == "error":
                        close_open()
                        emit("error", {"code": "server_error", "message": payload, "param": None})
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel.set()
            finally:
                self._end_sse()

        def _handle_anthropic_messages(self, body):
            stream = bool(body.get("stream", False))
            max_tok = max(1, int(body.get("max_tokens") or rt.max_gen))
            stop = body.get("stop_sequences")
            eff = _extract_request_effort(body, rt.default_effort)
            samp = rt.resolve_sampling(body)
            msgs, tools = normalize_anthropic_messages(body)
            prompt = rt.render_prompt(msgs, tools, eff)
            mid = f"msg_{uuid.uuid4().hex[:24]}"
            cancel = threading.Event()
            prompt_tokens, ev_q = rt.start_stream(
                prompt, max_tok, stop, cancel,
                req_meta={"req_id": mid[-6:], "route": "POST /v1/messages", "stream": stream, "effort": eff, "tools": len(tools or [])},
                sampling=samp,
            )

            if not stream:
                think, content, tcs, meta = self._collect_all(ev_q)
                blocks = []
                if think:
                    blocks.append({"type": "thinking", "thinking": think})
                if content or not tcs:
                    blocks.append({"type": "text", "text": content})
                for tc in tcs:
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["input"]})
                stop_reason = (
                    "tool_use" if meta["finish_reason"] == "tool_calls"
                    else ("end_turn" if meta["finish_reason"] == "stop" else "max_tokens")
                )
                return self._send_json(200, {
                    "id": mid, "type": "message", "role": "assistant", "model": rt.model_id,
                    "content": blocks, "stop_reason": stop_reason, "stop_sequence": None,
                    "usage": {
                        "input_tokens": meta["prompt_tokens"],
                        "cache_read_input_tokens": meta.get("cached_tokens", 0),
                        "output_tokens": meta["completion_tokens"],
                    },
                })

            self._start_sse()
            open_block, block_idx, sent_any_block = None, 0, False

            def close_open():
                nonlocal open_block, block_idx
                if open_block is not None:
                    self._sse_write("event: content_block_stop\ndata: " + json.dumps({"type": "content_block_stop", "index": block_idx}) + "\n\n")
                    open_block = None
                    block_idx += 1

            try:
                self._sse_write("event: message_start\ndata: " + json.dumps({
                    "type": "message_start",
                    "message": {
                        "id": mid, "type": "message", "role": "assistant", "model": rt.model_id,
                        "content": [], "stop_reason": None, "stop_sequence": None,
                        "usage": {"input_tokens": prompt_tokens, "output_tokens": 0},
                    },
                }) + "\n\n")
                while True:
                    try:
                        kind, payload = ev_q.get(timeout=10.0)
                    except queue.Empty:
                        self._sse_write(": keepalive\n\n")
                        continue
                    if kind == "thinking":
                        if open_block != "thinking":
                            close_open()
                            self._sse_write("event: content_block_start\ndata: " + json.dumps({
                                "type": "content_block_start", "index": block_idx,
                                "content_block": {"type": "thinking", "thinking": ""},
                            }) + "\n\n")
                            open_block, sent_any_block = "thinking", True
                        self._sse_write("event: content_block_delta\ndata: " + json.dumps({
                            "type": "content_block_delta", "index": block_idx,
                            "delta": {"type": "thinking_delta", "thinking": payload},
                        }) + "\n\n")
                    elif kind == "content":
                        if open_block != "text":
                            close_open()
                            self._sse_write("event: content_block_start\ndata: " + json.dumps({
                                "type": "content_block_start", "index": block_idx,
                                "content_block": {"type": "text", "text": ""},
                            }) + "\n\n")
                            open_block, sent_any_block = "text", True
                        self._sse_write("event: content_block_delta\ndata: " + json.dumps({
                            "type": "content_block_delta", "index": block_idx,
                            "delta": {"type": "text_delta", "text": payload},
                        }) + "\n\n")
                    elif kind == "tool_call_start":
                        close_open()
                        self._sse_write("event: content_block_start\ndata: " + json.dumps({
                            "type": "content_block_start", "index": block_idx,
                            "content_block": {"type": "tool_use", "id": payload["id"], "name": payload["name"], "input": {}},
                        }) + "\n\n")
                        open_block, sent_any_block = "tool", True
                    elif kind == "tool_call_delta":
                        if open_block == "tool" and payload["delta"]:
                            self._sse_write("event: content_block_delta\ndata: " + json.dumps({
                                "type": "content_block_delta", "index": block_idx,
                                "delta": {"type": "input_json_delta", "partial_json": payload["delta"]},
                            }) + "\n\n")
                    elif kind == "tool_call_end":
                        if open_block == "tool":
                            close_open()
                    elif kind == "done":
                        close_open()
                        if not sent_any_block:
                            self._sse_write("event: content_block_start\ndata: " + json.dumps({
                                "type": "content_block_start", "index": block_idx,
                                "content_block": {"type": "text", "text": ""},
                            }) + "\n\n")
                            self._sse_write("event: content_block_stop\ndata: " + json.dumps({"type": "content_block_stop", "index": block_idx}) + "\n\n")
                        meta = payload
                        stop_reason = (
                            "tool_use" if meta["finish_reason"] == "tool_calls"
                            else ("end_turn" if meta["finish_reason"] == "stop" else "max_tokens")
                        )
                        self._sse_write("event: message_delta\ndata: " + json.dumps({
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                            "usage": {"output_tokens": meta["completion_tokens"]},
                        }) + "\n\n")
                        self._sse_write("event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n")
                        break
                    elif kind == "error":
                        close_open()
                        self._sse_write("event: error\ndata: " + json.dumps({
                            "type": "error", "error": {"type": "server_error", "message": payload},
                        }) + "\n\n")
                        break
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel.set()
            finally:
                self._end_sse()

    return Handler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loopt4-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--lora-dir", default="")
    ap.add_argument("--lora-scale", type=float, default=1.0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--max-len", type=int, default=262144)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--dspark", action="store_true")
    ap.add_argument("--draft-n", type=int, default=6)
    ap.add_argument("--draft-min-p", type=float, default=0.0)
    ap.add_argument("--max-gen", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--repetition-penalty", "--repeat-penalty", dest="repetition_penalty", type=float, default=1.0)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--thinking", default="on")
    ap.add_argument("--effort", default="")
    ap.add_argument("--log-interval", type=float, default=15.0)
    ap.add_argument("--prefix-cache", dest="prefix_cache", action="store_true", default=True)
    ap.add_argument("--no-prefix-cache", dest="prefix_cache", action="store_false")
    ap.add_argument("--loop-guard", dest="loop_guard", action="store_true", default=True)
    ap.add_argument("--no-loop-guard", dest="loop_guard", action="store_false")
    ap.add_argument("--concise-tools", dest="concise_tools", action="store_true", default=True)
    ap.add_argument("--no-concise-tools", dest="concise_tools", action="store_false")
    args = ap.parse_args()

    rt = LoopT4Runtime(args)
    srv = ReusableThreadingHTTPServer((args.host, args.port), make_handler(rt))
    print(f"loopt4 ready: http://{args.host}:{args.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
