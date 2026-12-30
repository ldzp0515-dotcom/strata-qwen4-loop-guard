"""Offline installer for Strata Control 0.1.96 and 0.1.98. Without flags, only inspect files."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import stat
import sys

sys.dont_write_bytecode = True
from strata_loop_guard import Policy

HERE = Path(__file__).resolve().parent
LEGACY_CONTROL = "0.1.96"
PATCHES = {
    LEGACY_CONTROL: ("server.patch", 19),
    "0.1.98": ("server-0.1.98.patch", 20),
}
SOURCE = "strata_loop_guard.py"
MODULE = "strata_loop_guard_v711.py"
CONFIG = "qwen-loop-guard.json"
NOTICES = {
    "LICENSE": "qwen-loop-guard.LICENSE",
    "THIRD_PARTY_NOTICES.md": "qwen-loop-guard.NOTICES.md",
}
HUNK = re.compile(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@")
HEADERS = ["--- a/serve/server.py", "+++ b/serve/server.py"]


def patched_server(raw: bytes, version: str = LEGACY_CONTROL) -> bytes:
    """Apply this release's unified diff in memory. No fuzzy or offset matching."""
    if version not in PATCHES:
        raise ValueError(f"Supported Control versions: {', '.join(PATCHES)} (found {version!r})")
    filename, expected_count = PATCHES[version]
    bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
    text = raw[len(bom):].decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    if "\r" in text.replace(newline, "") or ("\n" in text.replace(newline, "")):
        raise ValueError("Mixed or unsupported line endings in server.py")
    text = text.replace(newline, "\n")
    if "qwen_guard_revision =" in text or "qwen_guard_policy" in text:
        raise ValueError("Existing guard hook found. Do not stack installations.")
    src = text.split("\n")
    diff = (HERE / filename).read_text(encoding="utf-8").splitlines()
    if diff[:2] != HEADERS:
        raise ValueError("Unexpected patch target")
    out = []
    cursor, i, count = 0, 2, 0
    while i < len(diff):
        header = HUNK.fullmatch(diff[i])
        if not header:
            raise ValueError(f"Invalid patch header on line {i + 1}")
        start, old_len, dest, new_len = map(int, header.groups())
        start -= 1
        i += 1
        old, new = [], []
        while i < len(diff) and not diff[i].startswith("@@"):
            line = diff[i]
            if not line or line[0] not in " +-":
                raise ValueError(f"Invalid patch body on line {i + 1}")
            if line[0] != "+":
                old.append(line[1:])
            if line[0] != "-":
                new.append(line[1:])
            i += 1
        if len(old) != old_len or len(new) != new_len:
            raise ValueError(f"Truncated patch near server.py line {start + 1}")
        if start < cursor or src[start:start + old_len] != old:
            raise ValueError(f"Source mismatch near server.py line {start + 1}. No offset search.")
        out.extend(src[cursor:start])
        if len(out) != dest - 1:
            raise ValueError("Inconsistent target line numbers")
        out.extend(new)
        cursor = start + old_len
        count += 1
    if count != expected_count:
        raise ValueError(f"Expected {expected_count} patch hunks, got {count}")
    out.extend(src[cursor:])
    result = bom + newline.join(out).encode("utf-8")
    compile(result, "serve/server.py", "exec")
    return result


def legacy_hook(modified: bytes) -> bytes:
    """Reconstruct the public v4 and v4.0.1 hook without importing old code."""
    for new, old in (
        (b"Revision 2 is the server hook ABI. Use a separate module for V7.1.1.",
         b"Revision 2 is the server hook ABI. The policy implements guard V4."),
        (b"from serve.strata_loop_guard_v711 import Policy as _LoopGuardPolicy",
         b"from serve.strata_loop_guard import Policy as _LoopGuardPolicy"),
    ):
        if modified.count(new) != 1:
            raise ValueError("Unexpected guard hook layout")
        modified = modified.replace(new, old)
    return modified


def v5_hook(modified: bytes) -> bytes:
    """Reconstruct the public V5 hook without loading its module."""
    old = legacy_hook(modified)
    return (old.replace(b"The policy implements guard V4.", b"Use a separate module for V5.")
               .replace(b"from serve.strata_loop_guard import Policy as _LoopGuardPolicy",
                        b"from serve.strata_loop_guard_v5 import Policy as _LoopGuardPolicy"))


def check_path(path: Path) -> None:
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Refusing redirected path: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")


def create(path: Path, data: bytes) -> None:
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def replace_server(path: Path, expected: bytes, data: bytes) -> None:
    # Stage on the same volume. A failed/interrupted install never silently
    # overwrites a leftover staging file or an independently updated server.
    pending = path.with_name(path.name + ".loop-guard-v7.1.1.pending")
    check_path(pending)
    if path.read_bytes() != expected:
        raise ValueError("server.py changed during preflight")
    create(pending, data)
    pending.chmod(stat.S_IMODE(path.stat().st_mode))
    if path.read_bytes() != expected:
        raise ValueError("server.py changed during staging. Review the pending file.")
    os.replace(pending, path)


def missing_notices(folder: Path) -> dict[Path, bytes]:
    """Preflight both notices before writing either. Never replace local files."""
    missing = {}
    for source, target in NOTICES.items():
        path = folder / target
        check_path(path)
        data = (HERE / source).read_bytes()
        if not data.strip():
            raise ValueError(f"Empty license file: {source}")
        if not path.exists():
            missing[path] = data
        elif path.read_bytes().replace(b"\r\n", b"\n") != data.replace(b"\r\n", b"\n"):
            raise ValueError(f"Different notice already exists: {path.name}. Review manually.")
    return missing


def run(control: Path, mode: str) -> str:
    control = control.resolve(strict=True)
    version = control / "VERSION"
    actual = version.read_text(encoding="utf-8-sig").strip()
    if actual not in PATCHES:
        raise ValueError(f"Supported Control versions: {', '.join(PATCHES)} (found {actual!r})")
    folder = control / "serve"
    server = folder / "server.py"
    legacy_backup = folder / "server.py.before-loop-guard-v4"
    backup = folder / "server.py.before-loop-guard-v7.1.1"
    module, config = folder / MODULE, folder / CONFIG
    v5_backup = folder / "server.py.before-loop-guard-v5"
    v5_module = folder / "strata_loop_guard_v5.py"
    for path in (server, backup, legacy_backup, v5_backup, v5_module):
        check_path(path)
    backups = [p for p in (legacy_backup, v5_backup, backup) if p.exists()]
    if actual != LEGACY_CONTROL and (legacy_backup.exists() or v5_backup.exists()):
        raise ValueError("V4/V5 backups belong to Control 0.1.96. Use a clean Control directory.")
    if backups:
        backup = backups[0]
        if any(p.read_bytes() != backup.read_bytes() for p in backups[1:]):
            raise ValueError("Conflicting server backups. Review manually.")
    current = server.read_bytes()
    original = backup.read_bytes() if backup.exists() else current
    modified = patched_server(original, actual)
    upgrading = None
    if legacy_backup.exists() and current == legacy_hook(modified):
        upgrading = "V4"
    elif (legacy_backup.exists() or v5_backup.exists()) and current == v5_hook(modified):
        upgrading = "V5"
    if not upgrading and current not in (original, modified):
        raise ValueError("The server differs from the original and supported hooks. Review manually.")
    installed = current == modified

    if mode == "restore":
        if not (installed or upgrading):
            raise ValueError("No active installation with matching backup")
        compile(original, str(server), "exec")
        replace_server(server, current, original)
        return "Restored server.py. Backup, module, JSON and notices retained. Restart Strata."

    for path in (module, config, folder / SOURCE):
        check_path(path)
    if (folder / SOURCE).exists() and not legacy_backup.exists():
        raise ValueError("An unrecognized guard module exists. Review the custom installation.")
    if v5_module.exists() and not (v5_backup.exists() or legacy_backup.exists()):
        raise ValueError("Unrecognized V5 module without an original backup.")
    if upgrading == "V5" and (not config.exists() or not v5_module.exists()):
        raise ValueError("Incomplete V5 installation. Review the module and policy first.")
    if upgrading == "V4" and (not config.exists() or not (folder / SOURCE).exists()):
        raise ValueError("Incomplete V4 installation. Review the module and policy first.")
    module_data = (HERE / SOURCE).read_bytes()
    compile(module_data, str(module), "exec")
    if module.exists() and module.read_bytes() != module_data:
        raise ValueError("A different module already exists. Refusing to overwrite it.")
    policy_file = config if config.exists() else HERE / CONFIG
    policy = Policy.read(policy_file)
    if policy.info()["version"] != 7.1 or policy.info().get("tool_revision") != "7.1.1":
        raise ValueError("Unexpected guard version")
    status = "enabled" if policy.enabled else "disabled"
    pending_notices = missing_notices(folder)
    if mode == "check" or installed:
        if not installed or not module.is_file() or not config.is_file():
            raise ValueError("No complete V7.1.1 installation with matching backup")
        if pending_notices:
            if mode == "check":
                raise ValueError("V7.1.1 installed without complete license notices. Run --apply to add them.")
            if mode == "preview":
                return "V7.1.1 installed. Run --apply to add missing license notices. Dry run, no changes."
            if mode != "apply":
                raise ValueError("Unknown operation")
            for path, data in pending_notices.items():
                create(path, data)
            return "Added missing V7.1.1 license notices only. No restart needed."
        return f"V7.1.1 installed on disk. Guard {status}. This does not check a running process."
    if mode == "preview":
        if upgrading:
            return (f"{upgrading} hook recognized. Guard {status}. --apply will switch to V7.1.1 and keep "
                    f"the {upgrading} module inactive. Port local customizations separately. Dry run, no changes.")
        return f"Compatible with Control {actual}. Guard {status}. Dry run, no changes."
    if mode != "apply":
        raise ValueError("Unknown operation")

    # Activate the hook last. Existing policy customizations are never replaced.
    for path, data in pending_notices.items():
        create(path, data)
    if not backup.exists():
        create(backup, original)
    if not module.exists():
        create(module, module_data)
    if not config.exists():
        create(config, (HERE / CONFIG).read_bytes())
    if backup.read_bytes() != original or module.read_bytes() != module_data or Policy.read(config) != policy:
        raise ValueError("Files changed during installation. No server activation.")
    replace_server(server, current, modified)
    action = f"Upgraded {upgrading} to V7.1.1" if upgrading else "Installed V7.1.1"
    return f"{action}. Guard {status}. Restart Strata to load the hook."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path,
                        help="Control root containing VERSION and serve/server.py")
    options = parser.add_mutually_exclusive_group()
    for name, help_text in (
        ("apply", "install V7.1.1 or upgrade a matching public V4 or V5 installation"),
        ("check", "verify installed files on disk"),
        ("restore", "restore the matching original server, keeping sidecar files"),
    ):
        options.add_argument("--" + name, action="store_const", dest="mode",
                             const=name, help=help_text)
    args = parser.parse_args()
    try:
        print(run(args.control, args.mode or "preview"))
    except (OSError, TypeError, ValueError, SyntaxError) as exc:
        print(f"V7.1.1: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
