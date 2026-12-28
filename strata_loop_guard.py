"""Local Strata Qwen4 safeguards. All transient data is per request, never written to the log."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, asdict
from fnmatch import fnmatchcase
import json
import ntpath
import re
from urllib.parse import urlsplit

# Keep Han characters as individual units. A whole line of Chinese is otherwise a single \w+.
UNIT = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]|[^\W\d_\u3400-\u9fff\uf900-\ufaff]+|\d+|[^\w\s]", re.UNICODE)
FENCE = re.compile(r"^\s*(\x60{3,}|~{3,})")
STRUCT = re.compile(r"^(?:\||[{}[\]]|[-+*]\s|\d+[.)、]\s|#{1,6}\s|>|(?:def|class|import|from|return|const|let|var|function)\s)")
ERR = re.compile(r"^(?:\s*(?:error\b|failed\b|failure\b|aborted\b|cancelled\b|exception\b|<tool_use_error>|错误|失败|中止|已取消))", re.I)
READ = re.compile(r"(?:^|[._:/-])(?:read|read_file|fetch|webfetch|web_search|websearch|search|list|list_files|glob|grep|find|view|inspect|open|navigate|browser|status|poll|query|get|ls)$", re.I)
MUTATE = re.compile(r"(?:^|[._:/-])(?:write|write_file|edit|multiedit|patch|apply_patch|delete|remove|create|move|rename|save|send|post|submit|upload|append|insert|update|replace|execute|exec|bash|shell|powershell|run|command|click|type|fill)(?:$|[._:/-])", re.I)


@dataclass(frozen=True)
class Policy:
    enabled: bool
    check_every_tokens: int
    reasoning_literal: float
    reasoning_numeric: float
    reasoning_second_hit: str
    content_enabled: bool
    content_literal: float
    content_numeric: float
    content_confirmations: int
    tool_dedup: bool
    recent_calls: int
    read_limit: int
    failed_limit: int
    resume_after_duplicate: bool = True

    @classmethod
    def read(cls, path):
        p = cls(**json.loads(path.read_text(encoding="utf-8-sig")))
        for key, value in asdict(p).items():
            if key in ("enabled", "content_enabled", "tool_dedup", "resume_after_duplicate"):
                ok = type(value) is bool
            elif key == "reasoning_second_hit":
                ok = value == "end_thinking"
            elif key.endswith(("_numeric", "_literal")):
                ok = type(value) in (int, float) and .05 <= value <= 1
            elif key == "check_every_tokens":
                ok = type(value) is int and 64 <= value <= 4096
            else:
                ok = type(value) is int and 1 <= value <= 64
            if not ok:
                raise ValueError(f"Invalid loop setting {key}")
        if p.recent_calls < max(p.read_limit, p.failed_limit):
            raise ValueError("recent_calls is too small")
        return p

    def info(self):
        return dict(version=5, **asdict(self))

    def prepare(self, messages, cancel, request=None):
        if cancel is None:
            return
        # The chat template omits tool IDs and error flags. Prefer the incoming
        # OpenAI messages for linking results, without changing the rendered prompt.
        raw = request.get("messages") if isinstance(request, dict) else None
        if (isinstance(raw, list) and raw and all(isinstance(m,dict) for m in raw)
                and any(m.get("role") == "tool" for m in raw)
                and any(m.get("role") == "assistant" and m.get("tool_calls") for m in raw)):
            messages = raw
        cancel._qwen_tool_history = (history(messages, self.recent_calls, keep_writes=True)
                                     if self.enabled and self.tool_dedup else ())

    def begin(self, cancel, sampling):
        return Guard(self, getattr(cancel, "_qwen_tool_history", ()), sampling or {})


def coverage(units, width, numeric=False):
    """Coverage by at least three disjoint occurrences. A numeric match must contain prose."""
    size = min(len(units), 2000)
    if size < 256:
        return 0.0
    seq = units
    if numeric:
        if not any(w.isdecimal() for w in units):
            return 0.0
        seq = ["<n>" if w.isdecimal() else w for w in units]
    count, last = {}, {}
    candidates = []
    for i in range(len(seq) - width + 1):
        gram = tuple(seq[i:i+width])
        if numeric:
            if "<n>" not in gram or sum(w.isalpha() for w in gram) < 5:
                continue
        if i >= last.get(gram, -width) + width:
            count[gram] = count.get(gram, 0) + 1
            last[gram] = i
        if i >= len(seq) - size:
            candidates.append((i, gram))
    end = covered = 0
    for i, gram in candidates:
        if count.get(gram, 0) >= 3:
            covered += i + width - max(i, end)
            end = i + width
    return covered / size


def scores(text):
    units = UNIT.findall(text[-32000:].lower())[-6000:]
    # Skip raw series and punctuation/line art. The native single-token guard stays enabled.
    if len(units) < 256 or sum(w.isalpha() for w in units[-512:]) < min(512, len(units)) * .40:
        return 0., 0.
    return coverage(units, 12), coverage(units, 8, True)


def key_for(name, args):
    if not isinstance(name, str) or not name:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, RecursionError):
            return None
    if not isinstance(args, dict):
        return None
    if name in ("shell", "powershell") and args.keys() == {"command"}:
        operation = _shell_operation(args["command"])
        if operation and operation.recipe:
            # Ignore edits to static labels in a length report, not changes to
            # the build or the actual measurements. The emitted call is untouched.
            args = {"command": operation.recipe}
    try:
        return name, json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return None


def failed(message):
    content = message.get("content", "")
    if message.get("is_error") or message.get("isError") or message.get("status") in ("error", "failed", "aborted"):
        return True
    if isinstance(content, list):
        content = next((p.get("text", "") for p in content if isinstance(p, dict) and p.get("text")), "")
    if isinstance(content, str):
        if ERR.match(content[:240]):
            return True
        if len(content) <= 16384 and content.strip().startswith("{"):
            try:
                content = json.loads(content)
            except (ValueError, RecursionError):
                pass
    return isinstance(content, dict) and bool(content.get("error") or content.get("isError") or
                                              content.get("is_error") or content.get("ok") is False or
                                              content.get("success") is False or content.get("status") in ("error", "failed"))


_COUNT = re.compile(
    r"""[ \t]*@?\([ \t]*Get-Content[ \t]+(?:(?:-LiteralPath|-Path)[ \t]+)?"""
    r"""(?P<q>['"])(?P<path>[^'"\r\n]+)(?P=q)[ \t]*\)[ \t]*\.(?:Count|Length)[ \t]*""",
    re.I | re.ASCII)


def _target(path):
    # Compare literal drive paths only. Never execute a command, expand a variable,
    # resolve a link or read the file being discussed.
    if not isinstance(path, str) or not re.match(r"^[A-Za-z]:[\\/]", path):
        return None
    if re.search(r"""[\x00-\x1f\x60$*?\[\]"'‘’“”<>|:;&]""", path[2:]):
        return None
    if any(not p or p.endswith((".", " ")) for p in re.split(r"[\\/]", path[3:])):
        return None
    return ntpath.normcase(path)


def _file_arg(args):
    paths = [args[k] for k in ("path", "filePath", "file_path") if k in args]
    return _target(paths[0]) if len(paths) == 1 else None


def _check_path(key):
    name, serialized = key
    if name in {"read", "read_file"}:
        args = json.loads(serialized)
        if args.keys() <= {"path", "filePath", "file_path", "offset", "limit"}:
            return _file_arg(args)
    if name in {"shell", "powershell"}:
        args = json.loads(serialized)
        cmd = args.get("command")
        if args.keys() == {"command"} and isinstance(cmd, str) and len(cmd) <= 4096:
            match = _COUNT.fullmatch(cmd)
            return _target(match["path"]) if match else None
    return None


@dataclass(frozen=True)
class _FileOperation:
    """Proven local reads or a bounded rebuild from inputs into a separate output."""
    source: str
    output: str | None = None
    recipe: str | None = None
    kind: str = "read"

    def uses(self, path):
        if '*' not in self.source and '?' not in self.source:
            return self.source == path
        folder, pattern = ntpath.split(self.source)
        actual, leaf = ntpath.split(path)
        return folder == actual and fnmatchcase(leaf, pattern)


# Parse data only. No shell, filesystem lookups, variable expansion or arbitrary
# expressions. Unrecognised commands retain the normal mutation protections.
_WORD = r"""(?:'[^'"\r\n]+'|"[^'"\r\n]+")"""
_VAR = r"\$[a-z_][a-z_0-9]*"
_ACCESS = re.compile(
    rf"(?P<cmd>Get-Content|Get-ChildItem|Get-Item|Test-Path)(?P<raw_first>\s+-Raw)?\s+"
    rf"(?:(?P<mode>-Path|-LiteralPath)\s+)?(?P<path>{_WORD})"
    rf"(?P<raw>\s+-Raw)?(?:\s+-Filter\s+(?P<filter>{_WORD}))?(?P<file>\s+-File)?"
    rf"(?P<sort>\s*\|\s*Sort-Object\s+(?:-Property\s+)?(?:Name|FullName))?", re.I | re.ASCII)
_ASSIGN = re.compile(rf"({_VAR})\s*=\s*(.+)", re.I | re.ASCII)
_JOIN = re.compile(
    rf"\(\s*({_VAR})\s*\|\s*ForEach-Object\s*\{{\s*Get-Content\s+(?:-LiteralPath\s+|-Path\s+)?"
    rf"\$_\.FullName\s+-Raw\s*}}\s*\)\s*-join\s+"
    r"""(?:"(?:`[rn]| )*"|'[ ,.-]*')""", re.I | re.ASCII)
_OVERWRITE = re.compile(
    rf"\[(?:System\.)?IO\.File\]::WriteAllText\(\s*({_VAR})\s*,\s*({_VAR})"
    rf"(?:\s*,\s*\[(?:System\.)?Text\.Encoding\]::UTF8)?\s*\)"
    rf"|Set-Content\s+(?:-LiteralPath\s+|-Path\s+)?({_VAR})\s+(?:-Value\s+)?({_VAR})"
    rf"(?:\s+-Encoding\s+utf8(?:NoBOM|BOM)?)?", re.I | re.ASCII)
_STAT = re.compile(
    rf"\$\(\s*(?:({_VAR})|\(\s*Get-Content\s+(?:-LiteralPath\s+|-Path\s+)?({_VAR})\s*\))"
    r"\.(?:Length|Count)\s*\)", re.I | re.ASCII)


def _source(path):
    """A wildcard may select basenames, never directories, drives or arbitrary expressions."""
    directory, leaf = ntpath.split(path)
    if (not leaf or len(path) > 4096 or '*' in directory or '?' in directory or
            not _target(path.replace('*', 'x').replace('?', 'x'))):
        return None
    return ntpath.normcase(path)


def _access(text):
    match = _ACCESS.fullmatch(text)
    if not match:
        return None
    cmd = match['cmd'].lower()
    path = match['path'][1:-1]
    listing = cmd == 'get-childitem'
    if (match['mode'] or '').lower() == '-literalpath' and not _target(path):
        return None
    if (not listing and (match['file'] or match['sort'] or match['filter'])) or (
            (match['raw'] or match['raw_first']) and cmd != 'get-content') or (
            match['raw'] and match['raw_first']):
        return None
    if match['filter']:
        pattern = match['filter'][1:-1]
        if not _target(path) or ntpath.basename(pattern) != pattern:
            return None
        path = ntpath.join(path, pattern)
    return _source(path)


def _report(text, paths, data):
    # A trailing length/line report can only read literals, the output or
    # locally bound text. Reject any other interpolation or side effects.
    assignment = _ASSIGN.fullmatch(text)
    if assignment:
        name, expression = assignment[1].lower(), assignment[2]
        read = re.fullmatch(rf"Get-Content\s+(?:-LiteralPath\s+|-Path\s+)?({_WORD}|{_VAR})(?:\s+-Raw)?",
                            expression, re.I | re.ASCII)
        if (name in paths or name in data or not read or
                not (read[1].lower() in paths or _target(read[1][1:-1]))):
            return False
        data.add(name)
        return True
    if not re.fullmatch(r'"[^"`]*"', text):
        return False
    for stat in _STAT.finditer(text):
        if stat[1] and stat[1].lower() not in data or stat[2] and stat[2].lower() not in paths:
            return False
    return '$' not in _STAT.sub('', text)


def _shell_operation(command):
    """Only accept a complete known operation, never a path found in an arbitrary command."""
    if not isinstance(command, str) or len(command) > 8192:
        return None
    parts = [s.strip() for s in re.split(r"[;\r\n]", command) if s.strip()]
    if len(parts) == 1:
        source = _access(parts[0])
        return _FileOperation(source, kind=parts[0].split()[0].lower()) if source else None
    if not 4 <= len(parts) <= 16:
        return None
    # Follow provenance through list -> sorted read/join -> overwrite. Names
    # and paths are user-defined. An extra statement invalidates the whole plan.
    paths, lists, data = {}, {}, {}
    for i, statement in enumerate(parts):
        assignment = _ASSIGN.fullmatch(statement)
        if not assignment:
            break
        name, rhs = assignment[1].lower(), assignment[2]
        if name in paths or name in lists or name in data or name in {'$_','$null','$true','$false'}:
            return None
        if re.fullmatch(_WORD, rhs) and (dest := _target(rhs[1:-1])):
            paths[name] = dest
        elif rhs.lower().startswith('get-childitem') and (src := _access(rhs)):
            lists[name] = src
        elif (join := _JOIN.fullmatch(rhs)) and join[1].lower() in lists:
            data[name] = lists[join[1].lower()]
        else:
            return None
    overwrite = _OVERWRITE.fullmatch(parts[i])
    if not overwrite or len(data) != 1 or len(paths) != 1 or len(lists) != 1:
        return None
    output = paths.get((overwrite[1] or overwrite[3]).lower())
    source = data.get((overwrite[2] or overwrite[4]).lower())
    if not output or not source:
        return None
    if _FileOperation(source).uses(output):
        return None
    known = set(data)
    recipe = parts[:i+1]
    for report in parts[i+1:]:
        if not _report(report, paths, known):
            return None
        if report.startswith('"'):
            report = '"' + ''.join(m[0] for m in _STAT.finditer(report)) + '"'
        recipe.append(report)
    return _FileOperation(source, output, ';'.join(recipe))


def _file_operation(key):
    if key is None:
        return None
    if path := _check_path(key):
        return _FileOperation(path, kind="count" if key[0] in ('shell','powershell') else "read")
    if key[0] in ('shell', 'powershell'):
        args = json.loads(key[1])
        if args.keys() == {'command'}:
            return _shell_operation(args['command'])
    if key[0] in ('glob','grep'):
        args = json.loads(key[1])
        pattern = args.get('pattern' if key[0] == 'glob' else 'include', '*')
        root = args.get('path')
        if (args.keys() <= {'path','pattern','include'} and isinstance(pattern,str)
                and _target(root) and ntpath.basename(pattern) == pattern):
            source = _source(ntpath.join(root,pattern))
            if source:
                search = args.get('pattern') if key[0] == 'grep' else ''
                if isinstance(search, str):
                    return _FileOperation(source, kind=key[0] + ':' + search)
    return None


def _changed_path(key, msg):
    name, serialized = key
    if name not in {"edit", "write", "write_file", "multiedit"}:
        return None
    content = msg.get("content")
    if isinstance(content, list):
        content = next((p.get("text") for p in content if isinstance(p, dict) and p.get("text")), "")
    if not isinstance(content, str):
        return None
    result = content.strip()
    if not re.match(r"^(?:edited |wrote |written |(?:created|updated) file successfully\b|success(?:ful(?:ly)?)?\b|file (?:changed|written|updated|edited|created) successfully\b|已成功(?:编辑|写入|修改|创建))", result, re.I):
        return None
    if re.search(r"\b(?:0 (?:replacements?|changes?|edits?)|failed|unchanged|denied|no changes?|no edits?|not changed|skipped|aborted|cancelled)\b|未修改|失败", result, re.I):
        return None
    args = json.loads(serialized)
    if "action" in args or "command" in args:
        return None
    if name == "edit" and "oldString" in args and args["oldString"] == args.get("newString"):
        return None
    return _file_arg(args)


@dataclass
class _PriorCall:
    key: tuple
    cid: str | None
    requested: int
    single: bool
    state: str | None = None
    completed: int | None = None
    operation: _FileOperation | None = None


def _read_position(key):
    """An explicit read-only operation, never a general command or browser action."""
    if not key or key[0] not in {"read", "read_file", "webfetch"}:
        return None
    args = json.loads(key[1])
    if key[0] == "webfetch":
        if args.keys() - {"url","format","timeout"} or not isinstance(args.get("url"),str):
            return None
        url = args["url"]
        if len(url) > 4096 or any(c.isspace() or ord(c) < 32 for c in url):
            return None
        try:
            u = urlsplit(url)
            if u.scheme not in ("http","https") or not u.hostname or u.username is not None:
                return None
            # Format, query string and fragment alone are not progress.
            return ("web",u.hostname,u.port,u.path.rstrip("/"))
        except ValueError:
            return None
    fields = [k for k in ("filePath", "path", "file_path") if k in args]
    if len(fields) != 1 or args.keys() - {fields[0], "offset", "limit"}:
        return None
    path = args[fields[0]]
    if not isinstance(path,str) or not path.strip() or len(path) > 4096 or any(ord(c) < 32 for c in path):
        return None
    for k in ("offset", "limit"):
        if k in args and (type(args[k]) is not int or args[k] < 0):
            return None
    return "file", ntpath.normcase(ntpath.normpath(path)), max(1, args.get("offset", 1))


def history(messages, limit, *, keep_writes=False):
    """Only evidence in this user's current turn. Match tool results by id or, for Strata MCP, by order."""
    start = next((i for i in range(len(messages)-1, -1, -1)
                  if messages[i].get("role") == "user"), -1)
    if start < 0:
        return ()
    recent = deque(maxlen=limit)
    writes = deque(maxlen=limit)
    for index, msg in enumerate(messages[start+1:]):
        if msg.get("role") == "assistant":
            calls = msg.get("tool_calls") or ()
            for call in calls:
                if not isinstance(call, dict):
                    continue
                fn = call.get("function", call)
                if isinstance(fn, dict):
                    key = key_for(fn.get("name"), fn.get("arguments", {}))
                    if key:
                        row = _PriorCall(key, call.get("id"), index, len(calls) == 1)
                        row.operation = _file_operation(key)
                        recent.append(row)
                        if keep_writes and MUTATE.search(key[0]) and (not row.operation or row.operation.output):
                            writes.append(row)
        elif msg.get("role") == "tool":
            cid = msg.get("tool_call_id")
            # A retained overwrite can outlive the short read window. Include
            # retained calls as well so that later edits can invalidate them.
            retained = {id(r):r for r in writes}
            retained.update((id(r), r) for r in recent)
            candidates = [r for r in retained.values() if r.state is None and
                          ((cid and cid == r.cid) or
                           (not cid and not r.cid and r.single and r.requested + 1 == index))]
            if len(candidates) != 1:
                continue
            row = candidates[0]
            if msg.get('name') and msg['name'] != row.key[0]:
                continue
            row.state = "error" if failed(msg) else "ok"
            row.completed = index
            if row.state != "ok":
                continue
            # A completed rebuild also invalidates diagnostics on the newly
            # produced file. Never allow one shell job to unlock another write.
            produced = row.operation.output if row.operation else None
            changed = produced or _changed_path(row.key, msg)
            if not changed:
                continue
            # The previous operation must already have finished *before*
            # the edit was requested. An edit to the destination is not
            # permission to overwrite it. In-flight and parallel calls stay put.
            for earlier in retained.values():
                op = earlier.operation
                if (op is None or earlier.completed is None or earlier.completed >= row.requested):
                    continue
                if produced and op.output:
                    continue
                if op.output == changed:
                    if earlier.state == "stale":
                        earlier.state = "ok"
                elif op.uses(changed):
                    earlier.state = "stale"
    # Unrelated reads must not flush all evidence of a completed write. This is
    # still per user turn, with at most 'limit' additional mutation records.
    recent_ids = {id(row) for row in recent}
    older = [(r.key,r.state) for r in writes if id(r) not in recent_ids and r.state in ("ok","stale",None)]
    return tuple(older + [(row.key,row.state) for row in recent])


class Guard:
    def __init__(self, policy, previous, sampling):
        self.p = policy
        self.previous = previous
        self.rechecks = ({k for k, state in previous if state == "stale"}
                         - {k for k, state in previous if state != "stale"})
        self.sent = set()
        self.deferred = set()
        self.delivered_tool = False
        self.blocked_name = None
        self.blocked_read = None
        self.blocked_operation = None
        self.block_reasons = []
        self.declared_names = set()
        self.batch_start = self.batch_cut = None
        self.parallel_ok = sampling.get("parallel_tool_calls", True) is not False
        self.body_started = False
        self.resume_count = 0
        self.resume_outcome = ""
        self.allowed_on_resume = set()
        self.resume_rechecks = set()
        self.auto_tools = sampling.get("tool_choice") in (None,"auto") and not sampling.get("strata_mcp")
        self.stop = ""
        self.actions = []
        self.body = self.line = self.fence = ""
        fmt = sampling.get("response_format") or {}
        self.json_object = isinstance(fmt, dict) and fmt.get("type") == "json_object"
        self.structured = bool(sampling.get("grammar") or sampling.get("json_schema") or
                               not isinstance(fmt, dict) or fmt.get("type") in ("json_object", "json_schema"))
        self.due = self.p.check_every_tokens
        self.confirm = 0
        self.body_max = self.number_max = self.reason_max = self.reason_numeric = 0.
        self.prose_size = self.last_size = 0
        self.line_skipped = 0
        self.line_excluded = False
        self.request_id = ""

    def note(self, action, n, score=0.):
        self.actions.append(action)
        print(f"[qwen-loop] {self.request_id} action={action} at={n} coverage={score:.3f}", flush=True)

    def report(self):
        return {"loop_guard": {"actions": list(self.actions), "reasoning_max": round(self.reason_max, 4),
                 "numeric_max": round(self.number_max, 4), "content_max": round(self.body_max, 4),
                 "tool_resumes": self.resume_count, "tool_resume_outcome": self.resume_outcome,
                 "block_reasons": list(self.block_reasons),
                 "stop": "" if self.stop == "duplicate_tool" and self.delivered_tool else self.stop}}

    def resume(self, tok, tools, forced, n, maximum, remaining_ctx, inside_think):
        """Start one Qwen4 answer pass in this request, without executing any tool here."""
        if self.stop != "duplicate_tool":
            return None
        if self.delivered_tool:
            # A valid client call is already in flight. OpenCode must receive it exactly once.
            self.resume_outcome = "kept_tool"
            return None
        if self.resume_count:
            self.resume_outcome = "blocked_again"
            return None
        if not self.p.resume_after_duplicate or not self.auto_tools or forced or self.structured:
            self.resume_outcome = "not_applicable"
            return None
        # Use Qwen4's template for an internal tool response. Never interpolate tool
        # arguments, previous results, generated text or a client-provided name.
        declared = {t["name"] for t in tools or () if isinstance(t,dict) and isinstance(t.get("name"),str)}
        self.allowed_on_resume = declared - {self.blocked_name}
        self.resume_rechecks = {k for k in self.rechecks if k[0] in declared and k[0] == self.blocked_name}
        instruction = ("Duplicate call blocked. This attempt was NOT executed. Use the results already in "
                       "the conversation. Continue the original task now, without repeating earlier text. "
                       "Do not repeat or rephrase this operation. Do not claim unverified success. ")
        if self.blocked_read is not None and self.blocked_name in declared:
            instruction += ("Answer directly, or use a different authorized step. If necessary read a "
                            "DIFFERENT file, offset or page. Do not repeat the same read.")
        elif self.blocked_name in {"shell","powershell"} and self.blocked_name in declared:
            instruction += ("Use an independent read-only file check if needed, or re-run a prior build only "
                            "if its input files changed successfully since then. Otherwise answer directly.")
        elif self.resume_rechecks:
            instruction += ("Answer directly or take a different authorized step. Only recheck a file whose "
                            "inputs have been successfully updated since the last check.")
        elif self.allowed_on_resume:
            instruction += ("Answer directly, or if required use a DIFFERENT authorized tool for the next "
                            "distinct step. If evidence is missing, say exactly what is missing.")
        else:
            instruction += "Answer directly without tools. If information is missing, state what is missing."
        note = (("</think>" if inside_think else "") + "<|im_end|>\n<|im_start|>tool\n" + instruction
                + "\n<|im_end|>\n<|im_start|>assistant\n<think></think>")
        extra = tok.encode(note, parse_special=True)
        room = min(maximum-n, remaining_ctx-len(extra))
        if room < 16:
            self.resume_outcome = "no_room"
            return None
        self.resume_count = 1
        self.resume_outcome = "attempted"
        self.deferred.clear()
        self.stop = ""
        self.note("resume_after_duplicate", n)
        return extra, room

    def settle(self, cancelled, finish, client_stop=False):
        if not self.resume_count:
            return
        if cancelled:
            self.resume_outcome = "cancelled"
        elif self.stop and self.stop != "duplicate_tool":
            self.resume_outcome = self.stop
        elif not self.stop and not self.delivered_tool:
            if client_stop:
                self.resume_outcome = "client_stop"
            elif finish == "length":
                self.resume_outcome = "length"
            elif self.resume_outcome == "attempted":
                self.resume_outcome = "empty"
                self.stop = "empty_resume"

    def reasoning(self, text, native):
        # Keep the native literal/periodic test as well as the segmented CJK and variable-number tests.
        lit, num = scores(text)
        lit = max(lit, native(text))
        self.reason_max = max(self.reason_max, lit)
        self.reason_numeric = max(self.reason_numeric, num)
        self.number_max = max(self.number_max, num)
        return lit >= self.p.reasoning_literal or num >= self.p.reasoning_numeric, max(lit, num)

    def _prose(self, line):
        s = line.strip()
        if self.fence or FENCE.match(line) or STRUCT.match(s) or s.count("|") >= 2 or line.startswith(("    ", "\t")):
            return ""
        if len(s) > 30 and sum(s.count(x) for x in "{}[];=<>") > len(s) * .06:
            return ""
        return s

    def content(self, piece, n):
        if piece and piece.strip():
            self.body_started = True
        if not self.p.content_enabled or self.structured or self.stop or not piece:
            return
        parts = piece.split("\n")
        for j, part in enumerate(parts):
            joined = self.line + part
            if len(joined) > 32768:
                if not self.line_skipped:
                    self.line_excluded = not bool(self._prose(joined[:32768]))
                self.line_skipped += len(joined)-32768
            self.line = joined[-32768:]
            if j+1 == len(parts):
                break
            fence = FENCE.match(self.line) if not self.line_skipped else None
            if fence:
                mark = fence.group(1)[0]
                if not self.fence:
                    self.fence = mark
                elif self.fence == mark:
                    self.fence = ""
            elif not self.line_excluded:
                s = self._prose(self.line)
                if s:
                    self.body = (self.body + s + "\n")[-32000:]
                    self.prose_size += self.line_skipped + len(s)
            self.line = ""
            self.line_skipped = 0
            self.line_excluded = False
        if n < self.due:
            return
        self.due = n + self.p.check_every_tokens
        pending = "" if self.line_excluded else self._prose(self.line)
        size = self.prose_size + len(pending) + (self.line_skipped if pending else 0)
        if size < self.last_size + 80 or self.fence:
            self.confirm = 0
            return
        self.last_size = size
        prose = self.body + pending
        lit, num = scores(prose)
        # Repetitive short phrases alternating with new paragraphs can be diluted in 2000
        # units. Require both high local density and a matching live tail for that case.
        tail = UNIT.findall(prose[-12000:].lower())[-2000:]
        window = tail[-768:]
        local = 0.
        if len(window) >= 512 and sum(w.isalpha() for w in window) >= .5 * len(window):
            local = coverage(window, 8)
        short = local >= self.p.content_literal and lit < self.p.content_literal
        lit = max(lit, local)
        self.body_max = max(self.body_max, lit)
        self.number_max = max(self.number_max, num)
        hit = lit >= self.p.content_literal or num >= self.p.content_numeric
        # A completed repetitive introduction must not stop subsequent novel content.
        if hit:
            numeric = num >= self.p.content_numeric
            if numeric:
                tail = ["<n>" if t.isdecimal() else t for t in tail]
            width = 8 if numeric or short else 12
            earlier = {tuple(tail[i:i+width]) for i in range(max(0, len(tail)-96-width+1))}
            last = [tuple(tail[i:i+width]) for i in range(max(0, len(tail)-96), len(tail)-width+1)]
            hit = bool(last) and sum(t in earlier for t in last) >= (.65 if short else .45) * len(last)
        self.confirm = self.confirm + 1 if hit else 0
        if self.confirm >= self.p.content_confirmations:
            self.stop = "content_repeat"
            self.note(self.stop, n, max(lit, num))

    def _duplicate_reason(self, call, key):
        if key is None:
            return ""
        if key in self.sent:
            return "same_response"
        matched = [status for old, status in self.previous if old == key and status != "stale"]
        if matched:
            name = call.name
            action = call.arguments.get("action") if isinstance(call.arguments, dict) else None
            mutating = MUTATE.search(name) or (isinstance(action, str) and MUTATE.search(action))
            if (mutating or not READ.search(name)) and ("ok" in matched or None in matched):
                return "completed_or_pending"
            if len(matched) >= (self.p.failed_limit if matched[-1] == "error" else self.p.read_limit):
                return "failed_limit" if matched[-1] == "error" else "read_limit"
        self.sent.add(key)
        return ""

    def after_feed(self, parser, piece, n, seg):
        # Qwen's parser may complete A only when the opening tag for B arrives.
        # Permit a bounded scan of adjacent read calls, not free-form generation.
        if self.batch_start is not None and n - self.batch_start >= 512:
            self.stop = "duplicate_tool"
            return
        if (self.stop == "duplicate_tool" and self.blocked_read is not None
                and self.parallel_ok and self.auto_tools and not self.structured
                and not self.resume_count and self.blocked_name in self.declared_names
                and piece.strip() == "<tool_call>" and getattr(parser, "buf", "").strip() == "<tool_call>"):
            if self.batch_start is None:
                self.batch_start, self.batch_cut = n, len(seg)-1
            self.stop = ""

    def end_batch(self, seg):
        if self.batch_start is not None:
            # No tool is executed here. Never append a discarded or incomplete
            # candidate to the internal retry prompt. All generated tokens count.
            if not self.delivered_tool:
                del seg[self.batch_cut:]
            self.batch_start = self.batch_cut = None
            self.stop = "duplicate_tool"

    def _block(self, call, reason, key, n):
        self.blocked_name = call.name
        self.blocked_read = _read_position(key)
        self.blocked_operation = _file_operation(key)
        self.stop = "duplicate_tool"
        if self.resume_count:
            self.resume_outcome = "blocked_again"
        self.block_reasons.append(reason)
        self.note(self.stop, n)

    def _independent_check(self, key):
        """Permit a different proven read on retry, never a free-form shell command."""
        if (not key or key[0] != self.blocked_name or key[0] not in self.declared_names
                or key[0] not in {"shell", "powershell", "glob", "grep"}):
            return False
        op = _file_operation(key)
        return bool(op and not op.output and op != self.blocked_operation)

    def events(self, events, Event, n):
        """Gate duplicate candidates BEFORE streaming their name or arguments to a tool executor."""
        if self.stop:
            return []
        if not self.p.tool_dedup:
            return events
        out = []
        for e in events:
            if self.stop:
                break
            scanning = self.batch_start is not None
            if scanning and e.kind not in ("tool_start","tool_args","tool_call"):
                if (e.text or "").strip():
                    self.stop = "duplicate_tool"
                    break
                continue
            if e.kind == "tool_start":
                if scanning and (e.call.name not in self.declared_names or e.call.name not in {"read","read_file","webfetch"}):
                    self.stop = "duplicate_tool"
                    break
                # Keep normal first calls streaming. Previously used names require their full arguments.
                if scanning or self.resume_count or any(k[0] == e.call.name for k, _ in self.previous) or any(k[0] == e.call.name for k in self.sent):
                    self.deferred.add(e.call.id)
                    continue
            elif e.kind == "tool_args" and (scanning or e.call.id in self.deferred):
                continue
            elif e.kind == "tool_call":
                key = key_for(e.call.name, e.call.arguments)
                position = _read_position(key)
                distinct = (e.call.name in self.declared_names and self.blocked_read is not None
                            and position is not None and position[0] == self.blocked_read[0]
                            and position != self.blocked_read)
                if scanning and not distinct:
                    reason = "batch_not_distinct"
                elif self.resume_count and position is not None and position == self.blocked_read:
                    reason = "resume_not_distinct"
                elif (self.resume_count and e.call.name not in self.allowed_on_resume
                      and key not in self.resume_rechecks and not distinct
                      and not self._independent_check(key)):
                    reason = "resume_not_distinct"
                else:
                    reason = self._duplicate_reason(e.call, key)
                if reason:
                    self.deferred.discard(e.call.id)
                    self._block(e.call, reason, key, n)
                    break
                if key in self.rechecks:
                    self.note("file_recheck", n)
                if e.call.id in self.deferred:
                    self.deferred.remove(e.call.id)
                    out.append(Event("tool_start", call=e.call))
                    out.append(Event("tool_args", json.dumps(e.call.arguments, ensure_ascii=False), call=e.call))
            elif e.kind=="content" and (e.text or "").strip():
                self.body_started = True
            if e.kind in ("tool_start","tool_call"):
                self.delivered_tool = True
                if self.resume_count:
                    self.resume_outcome = "new_tool"
            elif self.resume_count and e.kind == "content" and (e.text or "").strip() and not self.delivered_tool:
                self.resume_outcome = "answered"
            out.append(e)
        return out

    def notice(self):
        if self.structured:
            if self.json_object and not self.body_started:
                return json.dumps({"error":"duplicate_tool","executed":False},separators=(",",":"))
            return ""
        if self.stop == "empty_resume":
            return "\n\n[Strata 已跳过重复调用，自动续答未生成正文。请指定下一步或要求仅根据现有结果回答。]"
        if self.stop == "duplicate_tool":
            if self.resume_outcome == "no_room":
                return "\n\n[Strata 已跳过重复调用，当前请求剩余的输出或上下文空间不足以续答。]"
            if self.resume_count:
                return "\n\n[Strata 自动续答后再次拦截了工具调用，已停止重试。请指定下一步或要求只用已有资料回答。]"
            return "\n\n[Strata 已拦截本轮的重复工具调用。请检查已有结果后再继续。]"
        if self.stop == "content_repeat":
            return "\n\n[Strata 检测到正文持续重复，已停止本次生成。]"
        return "\n\n[Strata 检测到思考反复重启，已停止本次生成。]"
