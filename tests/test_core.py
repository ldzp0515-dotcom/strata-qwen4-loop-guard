"""Standard-library smoke tests. No installed Strata or tokenizer needed."""
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import install
import strata_loop_guard as guard


POLICY = guard.Policy.read(install.HERE / install.CONFIG)


def turn(name, args, result, cid):
    return [
        {"role": "assistant", "tool_calls": [
            {"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}
        ]},
        {"role": "tool", "tool_call_id": cid, "content": result},
    ]


class CoreTests(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(POLICY.info()["version"], 5)
        self.assertTrue(POLICY.enabled and POLICY.resume_after_duplicate)

    def test_invalid_limits(self):
        data = json.loads((install.HERE / install.CONFIG).read_text(encoding="utf-8-sig"))
        for changes in [{"recent_calls": 1}, {"enabled": "yes"}, {"read_limit": False}]:
            fake = Mock()
            fake.read_text.return_value = json.dumps({**data, **changes})
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                guard.Policy.read(fake)

    def test_chinese_and_numbers(self):
        hit, _ = POLICY.begin(None, {}).reasoning("重复检查同一段落并再次尝试保存。" * 160, lambda _: 0)
        self.assertTrue(hit)
        text = " ".join(f"Review section {n} and compare {n+1} with case {n+2} again." for n in range(350))
        self.assertGreaterEqual(guard.scores(text)[1], POLICY.reasoning_numeric)

    def test_plain_counters(self):
        self.assertEqual(guard.scores(" ".join(map(str, range(1500)))), (0., 0.))

    def test_structured_response(self):
        g = POLICY.begin(None, {"response_format": {"type": "json_object"}})
        for i in range(1, 5):
            g.content("Repeat this sentence many times to stress the detector.\n" * 100, i * 512)
        self.assertFalse(g.stop)

    def test_argument_order(self):
        self.assertEqual(guard.key_for("read", {"limit": 4, "path": "a"}),
                         guard.key_for("read", '{"path":"a","limit":4}'))
        self.assertIsNone(guard.key_for("read", "{"))
        self.assertIsNone(guard.key_for("read", []))

    def test_history_scoped_to_current_turn(self):
        rows = [{"role": "user"}] + turn("write", {"path": "demo"}, "ok", "A")
        self.assertEqual(guard.history(rows, 8)[0][1], "ok")
        self.assertEqual(guard.history(rows + [{"role": "user"}], 8), ())

    def test_edit_invalidates_only_matching_read(self):
        path = r"X:\fixture\a.md"
        rows = [{"role": "user"}] + turn("read", {"path": path}, "OK", "A")
        rows += turn("read", {"path": r"X:\fixture\b.md"}, "OK", "B")
        rows += turn("edit", {"path": path}, "Edited a.md (1 replacement)", "C")
        self.assertEqual([status for _, status in guard.history(rows, 8)], ["stale", "ok", "ok"])

    def test_failed_edit_does_not_invalidate_read(self):
        args = {"filePath": r"X:\fixture\sample.md"}
        rows = [{"role": "user"}] + turn("read", args, "OK", "A")
        rows += turn("edit", args, "Error: no changes", "B")
        self.assertEqual([s for _, s in guard.history(rows, 8)], ["ok", "error"])

    def test_matching_glob_only(self):
        args = {"path": r"X:\fixture", "pattern": "input*.txt"}
        for name, status in (("input2.txt", "stale"), ("other.txt", "ok"),
                             (r"sub\input2.txt", "ok")):
            with self.subTest(name=name):
                rows = [{"role": "user"}] + turn("glob", args, "OK", "A")
                rows += turn("write", {"path": "X:\\fixture\\" + name},
                             "Created file successfully: " + name, "B")
                self.assertEqual(guard.history(rows, 8)[0][1], status)

    def test_explicit_file_read_after_write(self):
        args = {"command": r"Get-Content -Raw 'X:\fixture\input.txt'"}
        rows = [{"role": "user"}] + turn("shell", args, "v1", "A")
        rows += turn("edit", {"path": r"X:\fixture\input.txt"}, "Edited input.txt", "B")
        rows += turn("shell", args, "v2", "C")
        self.assertEqual([s for _, s in guard.history(rows, 8)], ["stale", "ok", "ok"])

    def test_untrusted_shell_actions_remain_protected(self):
        for cmd in (r"Get-Content 'X:\fixture\input.txt'; Write-Output 0",
                    r"Remove-Item 'X:\fixture\input.txt'", r"Get-Content '$env:INPUT'"):
            with self.subTest(command=cmd):
                rows = [{"role": "user"}] + turn("shell", {"command": cmd}, "OK", "A")
                rows += turn("edit", {"path": r"X:\fixture\input.txt"}, "Edited input.txt", "B")
                self.assertEqual(guard.history(rows, 8)[0][1], "ok")

    def test_ambiguous_results_cannot_unlock_rebuilds(self):
        args = {"command": r"Get-ChildItem 'X:\fixture\*.txt' | Sort-Object Name"}
        rows = [{"role": "user"}] + turn("powershell", args, "OK", "A")
        rows += turn("edit", {"path": r"X:\fixture\a.txt"}, "Edited a.txt", "B")
        rows[-1]["tool_call_id"] = "not-B"
        self.assertEqual([s for _, s in guard.history(rows, 8)], ["ok", None])

    def test_new_read_offset(self):
        pos = lambda args: guard._read_position(guard.key_for("read", args))
        old = {"path": "a.md", "offset": 4}
        self.assertNotEqual(pos(old), pos({**old, "offset": 5}))
        self.assertEqual(pos(old), pos({**old, "limit": 10}))

    def test_do_not_repeat_write_after_unrelated_reads(self):
        args = {"path": "a", "text": "new"}
        rows = [{"role": "user"}] + turn("write", args, "OK", "W")
        for i in range(12):
            rows += turn("read", {"path": str(i)}, "OK", str(i))
        state = SimpleNamespace()
        POLICY.prepare(rows, state)
        g = POLICY.begin(state, {})
        call = SimpleNamespace(name="write", arguments=args)
        self.assertEqual(g._duplicate_reason(call, guard.key_for(call.name, args)), "completed_or_pending")

    def test_retry_budget_and_single_pass(self):
        g = POLICY.begin(None, {})
        tok = Mock()
        tok.encode.return_value = [1, 2, 3]
        g.stop = "duplicate_tool"
        self.assertIsNone(g.resume(tok, [], False, 990, 1000, 100, False))
        self.assertEqual(g.resume_count, 0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(g.resume(tok, [], False, 900, 1000, 70, False), ([1, 2, 3], 67))
        g.stop = "duplicate_tool"
        self.assertIsNone(g.resume(tok, [], False, 901, 1000, 70, False))
        self.assertEqual(g.resume_outcome, "blocked_again")

    def test_cannot_double_resume_or_reuse_state(self):
        first = POLICY.begin(None, {})
        first.sent.add(guard.key_for("read", {"path": "test"}))
        first.resume_count = 1
        second = POLICY.begin(None, {})
        self.assertFalse(second.sent)
        self.assertEqual(second.resume_count, 0)


class InstallerTests(unittest.TestCase):
    def test_unsupported_version(self):
        with patch.object(Path, "read_text", return_value="0.1.95"), \
                patch.object(install, "create") as create, self.assertRaisesRegex(ValueError, "0.1.96"):
            install.run(install.HERE, "apply")
        create.assert_not_called()

    def test_unrelated_or_already_patched_sources(self):
        for src in (b"class Service:\n    pass\n", b"qwen_guard_revision = 2\n", b"a\nb\r\n"):
            with self.subTest(src=src), self.assertRaises(ValueError):
                install.patched_server(src)

    def test_patch_headers(self):
        data = (install.HERE / "server.patch").read_text(encoding="utf-8").splitlines()
        self.assertEqual(data[:2], install.HEADERS)
        self.assertEqual(sum(bool(install.HUNK.fullmatch(line)) for line in data), 19)

    def test_matching_legacy_hook(self):
        lines = (install.HERE / "server.patch").read_text(encoding="utf-8").splitlines()
        additions = "\n".join(line[1:] for line in lines[2:] if line.startswith("+")).encode()
        self.assertIn(b"from serve.strata_loop_guard_v5 import Policy", additions)
        old = install.legacy_hook(additions)
        self.assertIn(b"from serve.strata_loop_guard import Policy", old)
        self.assertNotIn(b"strata_loop_guard_v5", old)
        with self.assertRaisesRegex(ValueError, "layout"):
            install.legacy_hook(additions + additions)


if __name__ == "__main__":
    unittest.main()
