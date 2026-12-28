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


# Exact status lines appended after generation. Never treat arbitrary [Strata ...] prose as metadata.
EMPTY_RESUME_NOTE = "[Strata 已跳过重复调用，自动续答未生成正文。请指定下一步或要求仅根据现有结果回答。]"
NO_ROOM_NOTE = "[Strata 已跳过重复调用，当前请求剩余的输出或上下文空间不足以续答。]"
EXACT_RETRY_NOTE = "[Strata 自动续答后再次拦截了相同的工具操作。两次请求均未转交执行，已停止重试。]"
WRITE_CONFLICT_NOTE = "[Strata 拦下了续答中可能重复的写入，未转交执行，已停止重试。]"
BLOCKED_AGAIN_NOTE = "[Strata 自动续答后再次拦截了工具调用，已停止重试。请指定下一步或要求只用已有资料回答。]"
DUPLICATE_NOTE = "[Strata 已拦截本轮的重复工具调用。请检查已有结果后再继续。]"

TOOL_NOTICES = frozenset((
    EMPTY_RESUME_NOTE, NO_ROOM_NOTE, EXACT_RETRY_NOTE, WRITE_CONFLICT_NOTE,
    BLOCKED_AGAIN_NOTE, DUPLICATE_NOTE,
    "[Strata 无法确认续答命令是否会重复写入，未转交执行，已停止重试。]",
))


def _strip_tool_footer(text):
    if not isinstance(text, str) or "[Strata " not in text:
        return text, 0
    lines = text.splitlines(keepends=True)
    i = len(lines)
    count = 0
    while i:
        last = lines[i - 1].rstrip()
        if last:
            if last not in TOOL_NOTICES:
                break
            count += 1
        i -= 1
    if not count:
        return text, 0
    fence = ""
    for line in lines[:i]:
        match = FENCE.match(line)
        if match:
            marker = match.group(1)
            if not fence:
                fence = marker
            elif marker.startswith(fence) and not line[match.end():].strip():
                fence = ""
    if fence:
        return text, 0
    return "".join(lines[:i]).rstrip("\r\n"), count


def _filter_past_notices(rendered):
    """Edit only the per-request template projection. No change to the caller's history."""
    count = 0
    later_user = False
    for i in range(len(rendered) - 1, -1, -1):
        msg = rendered[i]
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "user":
            later_user = True
        if not later_user or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        # The frontend joins text parts. Image-bearing messages keep their list.
        if isinstance(content, list):
            if not content or not isinstance(content[-1], dict) or content[-1].get("type") != "text":
                continue
            clean, n = _strip_tool_footer(content[-1].get("text"))
            if n:
                clean = content[:-1] + [dict(content[-1], text=clean)]
        else:
            clean, n = _strip_tool_footer(content)
        if n:
            rendered[i] = dict(msg, content=clean)
            count += n
    return count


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
        return dict(version=7.1, tool_revision="7.1.1", **asdict(self))

    def prepare(self, messages, cancel, request=None):
        if cancel is None:
            return
        # The chat template omits tool IDs and error flags. Prefer the incoming
        # OpenAI messages for linking results before filtering any template text.
        rendered = messages
        raw = request.get("messages") if isinstance(request, dict) else None
        if (isinstance(raw, list) and raw and all(isinstance(m,dict) for m in raw)
                and any(m.get("role") == "tool" for m in raw)
                and any(m.get("role") == "assistant" and m.get("tool_calls") for m in raw)):
            messages = raw
        cancel._qwen_tool_history = (history(messages, self.recent_calls, keep_writes=True)
                                     if self.enabled and self.tool_dedup else ())

        cancel._qwen_filtered_notices = 0
        if (self.enabled and self.tool_dedup and isinstance(raw, list)
                and isinstance(rendered, list) and raw is not rendered and request.get("tools")):
            cancel._qwen_filtered_notices = _filter_past_notices(rendered)

    def begin(self, cancel, sampling):
        guard = Guard(self, getattr(cancel, "_qwen_tool_history", ()), sampling or {})
        guard.filtered_notices = getattr(cancel, "_qwen_filtered_notices", 0)
        return guard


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
    # This copy is only for comparisons. The client always receives its original arguments.
    if name in _LOCAL_WRITES:
        args = _normalized_change(name, args) or args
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


_LOCAL_WRITES = frozenset({"edit", "write", "write_file"})
_PATH_FIELDS = frozenset({"path", "filePath", "file_path"})


def _normalized_change(name, args):
    """Identify plain local edits and writes. Never infer a target from free text or a script."""
    if name not in _LOCAL_WRITES or not isinstance(args, dict):
        return None
    path = _file_arg(args)
    if not path:
        return None
    fields = args.keys() - _PATH_FIELDS
    if name == "edit":
        if fields not in ({"oldString", "newString"}, {"oldString", "newString", "replaceAll"}):
            return None
        old, new = args["oldString"], args["newString"]
        if (not isinstance(old, str) or not old.strip() or not isinstance(new, str)
                or old == new or args.get("replaceAll", False) is not False):
            return None
        return dict(path=path, oldString=old, newString=new)
    if fields not in ({"content"}, {"text"}):
        return None
    data = args[next(iter(fields))]
    if isinstance(data, str) and data:
        return dict(path=path, content=data)
    return None


def _local_change(key):
    if key and key[0] in _LOCAL_WRITES:
        return _normalized_change(key[0], json.loads(key[1]))
    return None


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
    source: str | tuple[str, ...]
    output: str | None = None
    recipe: str | None = None
    kind: str = "read"

    def uses(self, path):
        actual, leaf = ntpath.split(path)
        for source in (self.source,) if isinstance(self.source, str) else self.source:
            folder, pattern = ntpath.split(source)
            if folder == actual and fnmatchcase(leaf, pattern):
                return True
        return False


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
    rf'(\$_\.FullName|"[^"\r\n]*"|\$_)\s+-Raw\s*}}\s*\)\s*-join\s+'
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


# A narrow read-only grammar, without executing PowerShell or consulting the filesystem.
# Track all patterns, including comma lists. Quoted commas belong to filenames.
_FLAGS = re.I | re.ASCII
_LOCATION = re.compile(rf"(?:cd|Set-Location)\s+(?:-(?:Literal)?Path\s+)?({_WORD})", _FLAGS)
_ITEM = rf"(?:{_WORD}|[a-z0-9_.*?-]+)"
_ITEMS = rf"{_ITEM}(?:\s*,\s*{_ITEM}){{0,63}}"
_LISTING = (rf"Get-ChildItem\s+(?:(?:-Path|-LiteralPath)\s+)?{_ITEMS}"
            rf"(?:\s+-Filter\s+{_WORD})?(?:\s+-File)?")
_DIR_COUNT = re.compile(rf"@?\(\s*({_LISTING})\s*\)\.(?:Count|Length)", _FLAGS)
_SIZE_EXPR = (r"\(\s*Get-Content\s+(?:-LiteralPath\s+|-Path\s+)?"
              r"\$_\.FullName\s+-Raw\s*\)\.Length")
_TALLY = re.compile(
    rf"(?P<sum>{_VAR})\s*=\s*0\s*;\s*(?P<listing>{_LISTING})\s*\|\s*ForEach-Object\s*\{{\s*"
    rf"(?:(?P<size>{_VAR})\s*=\s*{_SIZE_EXPR}\s*;\s*)?"
    rf"(?P=sum)\s*\+=\s*(?(size)(?P=size)|{_SIZE_EXPR})"
    r'(?:\s*;\s*"[^"$\x60]*\$\(\$_\.Name\)[^"$\x60]*(?P=size)[^"$\x60]*")?'
    r'\s*;?\s*}\s*;\s*(?P<report>".*")', _FLAGS)
_PATH_LIST = re.compile(
    rf"Get-ChildItem\s+(?:(?P<mode>-Path|-LiteralPath)\s+)?(?P<items>{_ITEMS})"
    r"(?:\s+-File)?(?:\s*\|\s*Sort-Object\s+(?:-Property\s+)?(?:Name|FullName))?", _FLAGS)


def _listing_source(expr, directory):
    if not re.match(r"Get-ChildItem\s", expr, _FLAGS):
        return None
    source = _access(expr)
    if source:
        return source
    match = _PATH_LIST.fullmatch(expr)
    if not match:
        return None
    literal = (match['mode'] or '').lower() == '-literalpath'
    sources = []
    for item in re.finditer(_ITEM, match['items'], _FLAGS):
        pattern = item[0]
        if pattern.startswith(("'", '"')):
            pattern = pattern[1:-1]
        if not pattern or pattern.startswith('-') or (literal and re.search(r"[*?]", pattern)):
            return None
        if directory and ntpath.basename(pattern) == pattern:
            pattern = ntpath.join(directory, pattern)
        source = _source(pattern)
        if not source:
            return None
        sources.append(source)
    return sources[0] if len(sources) == 1 else tuple(sorted(sources))


# Recognize local queries by their data sources and operations, independently
# of how results are accumulated or formatted. This fallback never permits
# another overwrite. Only a complete sequence of understood tokens qualifies.
_QUERY_TOKEN = re.compile(
    rf'(?P<listing>{_LISTING})(?![\w.,*?])'
    r'|(?P<read>Get-Content\s+(?:-Raw\s+)?(?:-LiteralPath\s+|-Path\s+)?\$_\.FullName(?:\s+-Raw)?)'
    r'|(?P<cmd>ForEach-Object|Measure-Object|Select-Object|Sort-Object|Where-Object|Out-String)'
    r'|(?P<field>\.(?:Length|Count|Sum|Name|FullName)|(?:Name|Length|Count|Sum|FullName)\b)'
    r'|(?P<flag>-(?:Sum|Property|Character|Line|Word|Descending|Ascending|ExpandProperty)\b)'
    r'|(?P<var>\$[a-z_][a-z_0-9]*)'
    r'|(?P<literal>\d+|\s+|\$\(|@\(|\+=|[-+*/=(){}|;,])', _FLAGS)


def _query_sources(parts, directory):
    if not parts or len(parts) > 32:
        return None
    text = ';'.join(parts)
    # Leave strings containing expressions to the stricter report parser.
    if any(x in text for x in ('\x60','&','>','<','#','::','--%','||')):
        return None
    pos, scope, stack, variables, has_read = 0, None, [], set(), False
    while pos < len(text):
        m = _QUERY_TOKEN.match(text,pos)
        if not m:
            return None
        pos = m.end()
        token = m[0].lower()
        if m['listing']:
            current = _listing_source(m[0],directory)
            if not current or (scope and scope != current):
                return None
            scope = current
        elif m['read']:
            if not scope:
                return None
            has_read = True
        elif m['var'] and token != '$_':
            if token in ('$null','$true','$false','$args','$input','$pwd','$env'):
                return None
            if re.match(r'\s*=(?!=)',text[pos:]):
                variables.add(token)
            elif token not in variables:
                return None
        elif token in ('(', '$(', '@(', '{'):
            stack.append('}' if token == '{' else ')')
        elif token in (')','}'):
            if not stack or stack.pop()!=token:
                return None
    if stack or not scope:
        return None
    return _FileOperation(scope, kind="query_contents" if has_read else "query_listing")


def _directory_check(parts):
    directory = None
    if (loc := _LOCATION.fullmatch(parts[0])):
        directory = _target(loc[1][1:-1])
        if not directory:
            return None
        parts = parts[1:]
    if len(parts) == 1:
        count = _DIR_COUNT.fullmatch(parts[0])
        source = _listing_source(count[1] if count else parts[0], directory)
        if source:
            return _FileOperation(source, kind="directory_count" if count else "get-childitem")
        return _query_sources(parts, directory)
    tally = _TALLY.fullmatch(';'.join(parts)) if 3 <= len(parts) <= 6 else None
    if not tally:
        return _query_sources(parts, directory)
    total, size = tally['sum'].lower(), (tally['size'] or '').lower()
    if total == size or {total, size} & {'$_', '$null', '$true', '$false'}:
        return None
    source = _listing_source(tally['listing'], directory)
    if not source:
        return None
    # Reports may interpolate only the local sum, integer differences and a count
    # over the same input set. Parse from left to right, rejecting unconsumed syntax.
    report = tally['report'][1:-1]
    var = re.escape(total) + r"(?![a-z0-9_:])"
    field = re.compile(
        rf'{var}|\$\(\s*\(\s*\d+\s*-\s*{var}\s*\)\s*\)|'
        rf'\$\(\s*\(\s*({_LISTING})\s*\)\.Count\s*\)', _FLAGS)
    while report:
        static = re.match(r'[^"$\x60]+', report)
        if static:
            report = report[static.end():]
            continue
        part = field.match(report)
        if not part or (part[1] and _listing_source(part[1], directory) != source):
            return None
        report = report[part.end():]
    return _FileOperation(source, kind="directory_lengths")


_ORDER = re.compile(rf"@\(\s*({_WORD}(?:\s*,\s*{_WORD}){{0,255}})\s*\)", _FLAGS)


def _ordered_inputs(values, expression, directory):
    # A finite array piped to Get-Content. Only substitute one placeholder.
    # No evaluation, environment expansion, globbing, or filesystem access.
    if expression == '$_':
        prefix, suffix = '', ''
    elif expression.startswith('"'):
        template = expression[1:-1]
        if template[:5].lower() in ('$pwd\\', '$pwd/'):
            if not directory:
                return None
            template = directory + template[4:]
        match = re.fullmatch(r"([^$]*)\$(?:_|\{_\})([^$]*)", template)
        if not match:
            return None
        prefix, suffix = match.groups()
        if suffix and suffix[0] not in '.- ':
            return None
        if any(c in suffix for c in '/\\:'):
            return None
    else:
        return None
    paths = []
    for value in values:
        if prefix and ntpath.basename(value) != value:
            return None
        path = prefix + value + suffix
        if directory and ntpath.basename(path) == path:
            path = ntpath.join(directory, path)
        path = _target(path)
        if not path or len(path) > 4096:
            return None
        paths.append(path)
    return tuple(paths)



# Recognise the complete, bounded file flow, not individual path substrings.
# All code below operates on inert text. No PowerShell, filesystem or eval.
_UTF8 = r"\[(?:System\.)?Text\.Encoding\]::UTF8"
_IOFILE = r"\[(?:System\.)?IO\.File\]::"
_CONSOLE_UTF8 = re.compile(rf"\[(?:System\.)?Console\]::OutputEncoding\s*=\s*{_UTF8}", _FLAGS)
_EACH_FILE = re.compile(rf"foreach\s*\(\s*({_VAR})\s+in\s+({_VAR})\s*\)\s*\{{\s*(.+)", _FLAGS)
_ARRAY_READ = re.compile(
    rf'({_VAR})\s*(\+?=)\s*{_IOFILE}ReadAllText\(\s*"({_VAR})[\\/]({_VAR})(\.[a-z0-9_.-]+)?"'
    rf'\s*(?:,\s*{_UTF8}\s*)?\)(\.Length)?', _FLAGS)
_BUILDER = re.compile(r"(?:New-Object\s+(?:System\.)?Text\.StringBuilder|\[(?:System\.)?Text\.StringBuilder\]::new\(\))", _FLAGS)
_APPEND = re.compile(
    rf"(?:\[void\]\s*)?({_VAR})\.Append\(\s*({_VAR})"
    r'(?:\.TrimEnd\(\s*(?:"\x60r"\s*,\s*"\x60n")?\s*\))?\s*\)', _FLAGS)
_APPEND_BREAK = re.compile(rf'(?:\[void\]\s*)?({_VAR})\.(?:Append\(\s*"(?:\x60[rn]){{1,8}}"\s*\)|AppendLine\(\))', _FLAGS)
_ARRAY_WRITE = re.compile(
    rf"{_IOFILE}WriteAllText\(\s*({_WORD}|{_VAR})\s*,\s*({_VAR})(\.ToString\(\))?"
    rf"\s*(?:,\s*(?:{_UTF8}|\(\s*New-Object\s+(?:System\.)?Text\.UTF8Encoding\s+\$(?:true|false)\s*\)"
    r"|\[(?:System\.)?Text\.UTF8Encoding\]::new\(\s*\$(?:true|false)\s*\))\s*)?\)", _FLAGS)
_READ_BACK = re.compile(
    rf"(?:{_IOFILE}ReadAllText\(\s*({_WORD}|{_VAR})\s*(?:,\s*{_UTF8}\s*)?\)"
    rf"|Get-Content\s+(?:-LiteralPath\s+|-Path\s+)?({_WORD}|{_VAR})(?:\s+-Encoding\s+UTF8)?)", _FLAGS)


def _length_report(line, total, measured):
    # Only unadorned labels, recorded lengths, numeric differences, and a
    # comparison with literal messages. Never accept general subexpressions.
    if not re.fullmatch(r'"[^"\x60“”]*"', line):
        return False
    text = line[1:-1]
    if '$' not in text:
        return True
    allowed = [re.escape(name) + r"\.(?:Length|Count)" for name in measured]
    if total:
        allowed.append(re.escape(total) + r"(?![a-z0-9_:])")
    if not allowed:
        return False
    value = "(?:" + "|".join(allowed) + ")"
    subtract = rf"\d+\s*-\s*{value}"
    difference = rf"\(\s*{subtract}\s*\)"
    literal = r"'[^'$‘’]*'"
    conditional = (rf"if\s*\(\s*{value}\s*-(?:ge|gt|eq|le|lt)\s+\d+\s*\)"
                   rf"\s*\{{\s*{literal}\s*\}}\s*else\s*\{{\s*{literal}(?:\s*\+\s*{difference})?\s*\}}")
    field = re.compile(rf"\$\(\s*(?:{value}|{difference}|{subtract}|{conditional})\s*\)|{value}", _FLAGS)
    while (idx := text.find('$')) >= 0:
        match = field.match(text, idx)
        if not match:
            return False
        text = text[match.end():]
    return True


def _array_operation(parts):
    """A literal list of basenames, one file read per item, then a sum or one overwrite."""
    if _CONSOLE_UTF8.fullmatch(parts[0]):
        parts = parts[1:]
    if not 4 <= len(parts) <= 24:
        return None
    paths, reserved = {}, {'$_', '$null', '$true', '$false', '$pwd', '$foreach', '$input', '$args'}
    names = total = builder = listing = None
    # A count may first print per-file lengths from the same directory.
    # This read-only prefix can never authorise an overwrite.
    if len(parts) >= 7 and parts[1].lower().startswith('get-childitem '):
        directory_arg = _ASSIGN.fullmatch(parts[0])
        details = re.fullmatch(
            rf'Get-ChildItem\s+"({_VAR})[\\/]([a-z0-9_*?.-]+)"\s*\|\s*Sort-Object\s+Name\s*\|\s*'
            rf'ForEach-Object\s*\{{\s*({_VAR})\s*=\s*{_IOFILE}ReadAllText\(\s*\$_\.FullName'
            rf'(?:\s*,\s*{_UTF8})?\s*\)\s*;\s*"[^"$\x60“”]*"\s*-f\s*\$_\.Name\s*,\s*\3\.Length\s*\}}',
            parts[1]+';'+parts[2], _FLAGS)
        if (not directory_arg or not details or directory_arg[1].lower() != details[1].lower()
                or not re.fullmatch(_WORD,directory_arg[2]) or not _target(directory_arg[2][1:-1])
                or details[3].lower() in reserved):
            return None
        listing = _source(ntpath.join(directory_arg[2][1:-1], details[2]))
        if not listing:
            return None
        reserved.add(details[3].lower())
        parts = parts[:1] + parts[3:]
    for i, line in enumerate(parts):
        if not (assignment := _ASSIGN.fullmatch(line)):
            break
        name, rhs = assignment[1].lower(), assignment[2]
        if name in reserved:
            return None
        reserved.add(name)
        if re.fullmatch(_WORD, rhs) and (dest := _target(rhs[1:-1])):
            paths[name] = dest
        elif not names and (array := _ORDER.fullmatch(rhs)):
            names = name
            leaves = [m[0][1:-1] for m in re.finditer(_WORD, array[1])]
        elif not (total or builder) and rhs == '0':
            total = name
        elif not (total or builder) and _BUILDER.fullmatch(rhs):
            builder = name
        else:
            return None
    else:
        return None
    loop = _EACH_FILE.fullmatch(parts[i])
    if not loop or loop[2].lower() != names or loop[1].lower() in reserved or not (total or builder):
        return None
    reserved.add(loop[1].lower())
    block = [loop[3]] + parts[i+1:]
    close = next((j for j, line in enumerate(block) if line.endswith('}')), None)
    if close is None or close > 3:
        return None
    tail = block[close+1:]
    body = block[:close] + [block[close][:-1].rstrip()]
    if not body[-1]:
        body.pop()
    read = _ARRAY_READ.fullmatch(body[0]) if body else None
    if not read or read[4].lower() != loop[1].lower():
        return None
    directory = paths.get(read[3].lower())
    if not directory:
        return None
    inputs = _ordered_inputs(leaves, '"' + directory + '\\$_' + (read[5] or '') + '"', None)
    if not inputs or len(set(inputs)) != len(inputs):
        return None
    item = read[1].lower()
    if read[2] == '+=':
        if not total or item != total or not read[6] or len(body) != 1:
            return None
    else:
        if item in reserved or read[6] or len(body) < 2:
            return None
        reserved.add(item)
        if total:
            if len(body) != 2 or not re.fullmatch(re.escape(total)+r"\s*\+=\s*"+re.escape(item)+r"\.Length", body[1], _FLAGS):
                return None
        else:
            append = _APPEND.fullmatch(body[1])
            if not append or append[1].lower() != builder or append[2].lower() != item:
                return None
            for extra in body[2:]:
                if not (sep := _APPEND_BREAK.fullmatch(extra)) or sep[1].lower() != builder:
                    return None
    if total:
        if len(paths) != 1 or not tail or not all(_length_report(line,total,()) for line in tail):
            return None
        return _FileOperation(inputs + ((listing,) if listing else ()), kind="array_lengths")
    if listing:
        return None
    material = None
    while tail and (assign := _ASSIGN.fullmatch(tail[0])):
        name, rhs = assign[1].lower(), assign[2]
        if name in reserved:
            return None
        if not material and rhs.lower() == builder + '.tostring()':
            material = name
        elif re.fullmatch(_WORD, rhs) and (dest := _target(rhs[1:-1])):
            paths[name] = dest
        else:
            return None
        reserved.add(name)
        tail = tail[1:]
    if not tail or not (write := _ARRAY_WRITE.fullmatch(tail[0])):
        return None
    if write[2].lower() != (material or builder) or bool(write[3]) != (material is None):
        return None
    def resolve(expr):
        return paths.get(expr.lower()) if expr.startswith('$') else _target(expr[1:-1])
    output = resolve(write[1])
    if not output or output in inputs or output == directory or set(paths.values()) - {directory,output}:
        return None
    measured = set()
    for line in tail[1:]:
        if assign := _ASSIGN.fullmatch(line):
            name = assign[1].lower()
            back = _READ_BACK.fullmatch(assign[2])
            if name in reserved or not back or resolve(back[1] or back[2]) != output:
                return None
            reserved.add(name)
            measured.add(name)
        elif headers := re.fullmatch(
                rf"({_VAR})\s*\|\s*Select-String\s+-Pattern\s+'[^'‘’\x60]{{1,256}}'\s*"
                r"\|\s*ForEach-Object\s*\{\s*\$_\.Line\s*\}", line, _FLAGS):
            if headers[1].lower() not in measured:
                return None
        elif not _length_report(line, None, measured):
            return None
    return _FileOperation(inputs,output,kind="array_build")


def _shell_operation(command):
    """Only accept a complete known operation, never a path found in an arbitrary command."""
    if not isinstance(command, str) or len(command) > 8192:
        return None
    parts = [s.strip() for s in re.split(r"[;\r\n]", command) if s.strip()]
    if parts and 'readalltext' in command.lower() and (job := _array_operation(parts)):
        return job
    if parts and (probe := _directory_check(parts)):
        return probe
    if len(parts) == 1:
        source = _access(parts[0])
        return _FileOperation(source, kind=parts[0].split()[0].lower()) if source else None
    directory = None
    if parts and (loc := _LOCATION.fullmatch(parts[0])):
        directory = _target(loc[1][1:-1])
        if not directory:
            return None
        parts = parts[1:]
    if not 4 <= len(parts) <= 16:
        return None
    # Follow provenance through list -> sorted read/join -> overwrite. Names
    # and paths are user-defined. An extra statement invalidates the whole plan.
    paths, lists, data, arrays = {}, {}, {}, {}
    for i, statement in enumerate(parts):
        assignment = _ASSIGN.fullmatch(statement)
        if not assignment:
            break
        name, rhs = assignment[1].lower(), assignment[2]
        if name in paths or name in lists or name in data or name in {'$_','$null','$true','$false'}:
            return None
        if re.fullmatch(_WORD, rhs) and (dest := _target(rhs[1:-1])):
            paths[name] = dest
        elif src := _listing_source(rhs, directory):
            lists[name] = src
        elif order := _ORDER.fullmatch(rhs):
            arrays[name] = [x[0][1:-1] for x in re.finditer(_WORD, order[1])]
            lists[name] = None
        elif (join := _JOIN.fullmatch(rhs)) and join[1].lower() in lists:
            source_name = join[1].lower()
            if source_name in arrays:
                data[name] = _ordered_inputs(arrays[source_name], join[2], directory)
            elif join[2].lower() == '$_.fullname':
                data[name] = lists[source_name]
            else:
                return None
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
    recipe = ([loc[0]] if directory else []) + parts[:i+1]
    for report in parts[i+1:]:
        if not _report(report, paths, known):
            return None
        if report.startswith('"'):
            report = '"' + ''.join(m[0] for m in _STAT.finditer(report)) + '"'
        recipe.append(report)
    return _FileOperation(source, output, ';'.join(recipe))


_SHELL = frozenset({"shell", "powershell"})


def _command(key):
    if not key or key[0] not in _SHELL:
        return None
    args = json.loads(key[1])
    cmd = args.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        return None
    return cmd.replace("\r\n", "\n").strip()


def _same_call(left, right):
    if left == right:
        return True
    if not left or not right or left[0] not in _SHELL or right[0] not in _SHELL:
        return False
    a, b = _command(left), _command(right)
    return bool(a and a == b)


# Avoid granting a second attempt to a known write hidden in a larger
# script. This is duplicate prevention, not a shell sandbox or an executor.
_WRITE_EFFECT = re.compile(
    r"(?:\b(?:Add|Set|Clear)-Content\b|\bOut-File\b|\b(?:Remove|Move|Copy|Rename|New|Set)-Item\b"
    r"|\b(?:WriteAll\w*|AppendAll\w*|AppendText|Delete|CreateText)\s*\(|>>?"
    r"|\b(?:Start-Process|Invoke-Expression|Invoke-Command|iex|del|rm|mv|cp|tee)\b)", _FLAGS)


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
        self.blocked_key = None
        self.blocked_read = None
        self.blocked_operation = None
        self.block_reasons = []
        self.filtered_notices = 0
        self.tool_checks = []
        self.declared_names = set()
        self.batch_start = self.batch_cut = None
        self.batch_edit = None
        self.batch_probe = False
        self.batch_write = False
        self.batch_payload = None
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
                 "filtered_notices": self.filtered_notices,
                 "block_reasons": list(self.block_reasons),
                 "tool_checks": list(self.tool_checks),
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
        # Shell is a transport. Check actual operations on both passes.
        self.allowed_on_resume = declared if self.blocked_name in _SHELL else declared - {self.blocked_name}
        self.resume_rechecks = {k for k in self.rechecks if k[0] in declared and k[0] == self.blocked_name}
        instruction = ("Duplicate call blocked. This attempt was NOT executed. Use the results already in "
                       "the conversation. Continue the original task now, without repeating earlier text. "
                       "Do not repeat or rephrase this operation. Do not claim unverified success. ")
        if self.blocked_name in declared and _local_change(self.blocked_key):
            if self.blocked_name == 'edit':
                instruction += ("Check the target against the latest successful file operation. An edit to a "
                                "DIFFERENT file or a DIFFERENT passage in the same file may use edit again. "
                                "If unsure, read the current file first. Do not redo completed edits.")
            else:
                instruction += ("If the task calls for a NEW file, you may write the next distinct file. "
                                "Do not overwrite the earlier file. Read the current result if unsure.")
        elif self.blocked_read is not None and self.blocked_name in declared:
            instruction += ("Answer directly, or use a different authorized step. If necessary read a "
                            "DIFFERENT file, offset or page. Do not repeat the same read.")
        elif self.blocked_name in {"shell","powershell"} and self.blocked_name in declared:
            if self._completed_probe():
                instruction += "The earlier check completed. You may proceed to a new distinct file build. "
            instruction += ("Use the same shell tool for a different authorized step if needed. "
                            "Do not redo an earlier write. Rebuild only after an input changed.")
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
        if key in self.sent or (key[0] in _SHELL and any(_same_call(key,k) for k in self.sent)):
            return "same_response"
        matched = [status for old, status in self.previous if _same_call(old, key) and status != "stale"]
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
        # Check the next complete operation before discarding the rest of the batch.
        # Bound scanning outside an actual tool payload. A declared write can
        # contain an entire document. Charge it to the original token budget,
        # keeping the whole candidate private until its target is validated.
        if self.batch_start is not None:
            if self.batch_payload is None and n - self.batch_start >= 512:
                self.stop = "duplicate_tool"
                return
            if len(self.block_reasons) >= 8:
                self.stop = "duplicate_tool"
                return
        if not (self.stop == "duplicate_tool" and piece.strip() == "<tool_call>"
                and getattr(parser, "buf", "").strip() == "<tool_call>"):
            return
        read = self.blocked_read is not None
        edit = _local_change(self.blocked_key) if self.blocked_name == "edit" else None
        if edit:
            # Only skip a known completed edit. In-flight or ambiguous calls cannot
            # prove a prerequisite of a later action was satisfied.
            states = [s for k,s in self.previous if k == self.blocked_key]
            if not states or any(s != "ok" for s in states):
                edit = None
        probe = self._completed_probe()
        write = False
        if self.blocked_name in ("write", "write_file") and _local_change(self.blocked_key):
            states = [s for k,s in self.previous if k == self.blocked_key]
            write = bool(states) and all(s == "ok" for s in states)
        if ((read or edit or probe or write) and self.parallel_ok and self.auto_tools and not self.structured
                and self.blocked_name in self.declared_names):
            if self.batch_start is None:
                self.batch_start, self.batch_cut = n, len(seg)-1
                self.batch_edit = edit
                self.batch_probe = probe
                self.batch_write = write
            self.stop = ""
        elif self.batch_start is None and not self.delivered_tool:
            # The next tag is not part of the completed call in the retry prefix.
            # It still counts toward the generated token budget.
            del seg[-1:]

    def end_batch(self, seg):
        if self.batch_start is not None:
            # No tool is executed here. Never append a discarded or incomplete
            # candidate to the internal retry prompt. All generated tokens count.
            if not self.delivered_tool:
                del seg[self.batch_cut:]
            self.batch_start = self.batch_cut = None
            self.batch_edit = None
            self.batch_probe = False
            self.batch_write = False
            self.batch_payload = None
            self.stop = "duplicate_tool"

    def _block(self, call, reason, key, n):
        self._trace_check(key, n, reason)
        # An unforwarded batch suffix is removed from the retry prompt. The
        # retry must still compare against the original blocked operation.
        if self.batch_start is None:
            self.blocked_name = call.name
            self.blocked_key = key
            self.blocked_read = _read_position(key)
            self.blocked_operation = _file_operation(key)
        self.stop = "duplicate_tool"
        if self.resume_count:
            self.resume_outcome = "blocked_again"
        self.block_reasons.append(reason)
        self.note(self.stop, n)

    def _trace_check(self, key, n, decision):
        """Only emit fixed categories. Never log client tool names, paths, file data or commands."""
        if len(self.tool_checks) >= 8:
            return
        name = key[0] if key else ""
        category = name if name in (_LOCAL_WRITES | {"read", "read_file", "shell", "powershell",
                                                     "grep", "glob", "webfetch", "browser"}) else "other"
        relation = "history"
        if decision == "file_recheck":
            relation = "changed_input"
        elif decision == "same_response":
            relation = "same_response"
        elif self.resume_count or self.batch_start is not None:
            first, current = _local_change(self.blocked_key), _local_change(key)
            if key and _same_call(self.blocked_key, key):
                relation = "exact_retry"
            elif name != self.blocked_name:
                relation = "different_tool"
            elif name in ("shell", "powershell"):
                op = _file_operation(key)
                relation = ("unknown_command" if not op else "same_operation" if op == self.blocked_operation
                            else "new_build" if op.output else "other_read")
            elif first and current:
                if first["path"] != current["path"]:
                    relation = "different_file"
                elif first.get("oldString") != current.get("oldString"):
                    relation = "different_passage"
                else:
                    relation = "same_target"
            else:
                relation = "other_args"
        entry = dict(tool=category, relation=relation, decision=decision, at=n)
        if name in ("shell", "powershell"):
            operation = _file_operation(key)
            entry["operation"] = ("unknown" if not operation else "build" if operation.output
                                  else operation.kind)
            entry["inputs"] = (0 if not operation else len(operation.source)
                               if isinstance(operation.source, tuple) else 1)
        self.tool_checks.append(entry)
        print(f"[qwen-loop] {self.request_id} tool={category} relation={relation} decision={decision} at={n}", flush=True)

    def _independent_change(self, key):
        """A declared edit on a different target is a new operation, even on the retry pass."""
        if (not key or key[0] != self.blocked_name or key[0] not in self.declared_names
                or key[0] not in _LOCAL_WRITES or key == self.blocked_key):
            return False
        first, other = _local_change(self.blocked_key), _local_change(key)
        if not first or not other:
            return False
        if key[0] == "edit":
            # Changing only the replacement text doesn't identify another edit location.
            return (first["path"] != other["path"] or
                    first["oldString"].replace("\r\n", "\n") != other["oldString"].replace("\r\n", "\n"))
        # Allow a new file, never a different overwrite of a known or in-flight target.
        if first["path"] == other["path"]:
            return False
        return self._unused_destination(other["path"])

    def _unused_destination(self, path):
        for k in [k for k, _ in self.previous] + list(self.sent):
            if k[0] in _LOCAL_WRITES or k[0] == "multiedit":
                if _file_arg(json.loads(k[1])) == path:
                    return False
            elif k[0] in ("shell", "powershell"):
                op = _file_operation(k)
                if op and op.output == path:
                    return False
        return True

    def _completed_probe(self):
        # A successfully answered query cannot be an unconfirmed write.
        if (self.blocked_name not in ("shell", "powershell") or
                not self.blocked_operation or self.blocked_operation.output):
            return False
        states = [s for k, s in self.previous if _same_call(k, self.blocked_key) and s != "stale"]
        return bool(states) and all(s == "ok" for s in states)

    def _independent_check(self, key):
        """Distinct supported searches, compared by their actual input and query."""
        if (not key or key[0] != self.blocked_name or key[0] not in self.declared_names
                or key[0] not in {"glob", "grep"}):
            return False
        op = _file_operation(key)
        return bool(op and op != self.blocked_operation)

    def _shell_retry_conflict(self, key):
        """A new command is judged by evidence, never by parser failure alone."""
        if not key or key[0] not in self.declared_names or not _command(key):
            return "invalid_shell_call"
        if _same_call(key, self.blocked_key):
            return "exact_retry"
        if not self.blocked_key or not _command(self.blocked_key):
            return "invalid_shell_call"
        if json.loads(key[1]).keys() != {"command"}:
            return "invalid_shell_call"
        op = _file_operation(key)
        if op and op == self.blocked_operation:
            return "same_operation"
        if key in self.resume_rechecks:
            return ""
        if op:
            if op.output and (not self._completed_probe() or not self._unused_destination(op.output)):
                return "write_conflict"
            return ""
        cmd = _command(key)
        if _WRITE_EFFECT.search(cmd):
            return "unverified_write"
        if not self.blocked_operation and _WRITE_EFFECT.search(_command(self.blocked_key)):
            return "write_conflict"
        # Keep mutating, pending and ambiguous attempts from being replayed
        # by adding a prefix or suffix. Compare to all retained commands.
        for old in [self.blocked_key, *self.sent, *(k for k,state in self.previous if state != "stale")]:
            old_cmd = _command(old)
            if old_cmd and old_cmd in cmd:
                # Prefixes of other filenames and longer options are not replay.
                for fragment in re.split(r"[;\r\n|]", cmd):
                    if fragment.strip() == old_cmd:
                        return "prior_command"
                start = cmd.find(old_cmd)
                before = cmd[:start].rstrip(' \t')
                after = cmd[start+len(old_cmd):].lstrip(' \t')
                if (not before or before.endswith((';','|','&','\n'))) and (
                        not after or after.startswith((';','|','&','\n'))):
                    return "prior_command"
        if self.blocked_operation and self.blocked_operation.output:
            return "write_conflict"
        if any(_same_call(k, self.blocked_key) and state is None for k, state in self.previous):
            return "pending_command"
        return ""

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
                scan_names = {"edit"} if self.batch_edit else {"read","read_file","webfetch"}
                if self.batch_probe or self.batch_write:
                    scan_names = {self.blocked_name}
                if scanning and (e.call.name not in self.declared_names or e.call.name not in scan_names):
                    self.stop = "duplicate_tool"
                    break
                if scanning and (self.batch_write or self.batch_probe):
                    self.batch_payload = e.call.id
                # Keep normal first calls streaming. Previously used names require their full arguments.
                if (scanning or self.resume_count or
                        (e.call.name in _SHELL and (any(k[0] in _SHELL for k,_ in self.previous) or
                                                   any(k[0] in _SHELL for k in self.sent))) or
                        any(k[0] == e.call.name for k, _ in self.previous) or
                        any(k[0] == e.call.name for k in self.sent)):
                    self.deferred.add(e.call.id)
                    continue
            elif e.kind == "tool_args" and (scanning or e.call.id in self.deferred):
                continue
            elif e.kind == "tool_call":
                if scanning and self.batch_payload is not None:
                    self.batch_payload = None
                    self.batch_start = n
                key = key_for(e.call.name, e.call.arguments)
                position = _read_position(key)
                distinct = (e.call.name in self.declared_names and self.blocked_read is not None
                            and position is not None and position[0] == self.blocked_read[0]
                            and position != self.blocked_read)
                if scanning and self.batch_edit:
                    next_edit = _local_change(key)
                    distinct = bool(e.call.name == "edit" and e.call.name in self.declared_names and
                                    next_edit and next_edit["path"] != self.batch_edit["path"])
                if scanning and self.batch_probe:
                    distinct = not self._shell_retry_conflict(key)
                if scanning and self.batch_write:
                    distinct = self._independent_change(key)
                if scanning and not distinct:
                    reason = "batch_not_distinct"
                elif self.resume_count and self.blocked_name in _SHELL and e.call.name in _SHELL:
                    reason = self._shell_retry_conflict(key) or self._duplicate_reason(e.call, key)
                elif self.resume_count and position is not None and position == self.blocked_read:
                    reason = "resume_not_distinct"
                elif (self.resume_count and e.call.name not in self.allowed_on_resume
                      and key not in self.resume_rechecks and not distinct
                      and not self._independent_check(key) and not self._independent_change(key)):
                    reason = "resume_not_distinct"
                else:
                    reason = self._duplicate_reason(e.call, key)
                if reason:
                    self.deferred.discard(e.call.id)
                    self._block(e.call, reason, key, n)
                    break
                if key in self.rechecks:
                    self._trace_check(key, n, "file_recheck")
                    self.note("file_recheck", n)
                elif self.resume_count:
                    self._trace_check(key, n, "allowed")
                elif scanning and (self.batch_edit or self.batch_probe or self.batch_write):
                    self._trace_check(key, n, "allowed_batch")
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
            return "\n\n" + EMPTY_RESUME_NOTE
        if self.stop == "duplicate_tool":
            if self.resume_outcome == "no_room":
                return "\n\n" + NO_ROOM_NOTE
            if self.resume_count:
                if self.tool_checks and self.tool_checks[-1]["relation"] == "exact_retry":
                    return "\n\n" + EXACT_RETRY_NOTE
                if self.block_reasons and self.block_reasons[-1] in {"unverified_write","write_conflict"}:
                    return "\n\n" + WRITE_CONFLICT_NOTE
                return "\n\n" + BLOCKED_AGAIN_NOTE
            return "\n\n" + DUPLICATE_NOTE
        if self.stop == "content_repeat":
            return "\n\n[Strata 检测到正文持续重复，已停止本次生成。]"
        return "\n\n[Strata 检测到思考反复重启，已停止本次生成。]"
