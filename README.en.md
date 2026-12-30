# Strata Qwen4 Loop Guard V7.1.1

[中文说明](README.md) · [Download V7.1.1 for Strata 0.2.46](https://github.com/ldzp0515-dotcom/strata-qwen4-loop-guard/archive/refs/tags/v7.1.1-strata.0.2.46.zip) · [Default policy](qwen-loop-guard.json) · [MITNC-1.1](LICENSE)

An independent patch for **Strata Control 0.1.98 and 0.1.96** and Qwen4. It targets repeated reasoning, repetitive prose and duplicate tool calls in long sessions. The release uses the same guard logic and policy as the original local integration. It loads the policy from the server directory so it can run without a custom dashboard.

## Strata 0.2.46 compatibility

The Windows package for [Strata 0.2.46](https://github.com/Niko1221/Strata/releases/tag/v0.2.46) uses Control 0.1.98. The installer selects the patch using the target directory’s `VERSION` file. Both versions use the same V7.1.1 policy and thresholds.

| Control | Server diff | Supported paths |
| --- | --- | --- |
| 0.1.98 | [20 hunks](server-0.1.98.patch) | Fresh install, check, restore and reapply |
| 0.1.96 | [Original 19 hunks](server.patch) | All of the above plus upgrades from public v4, v4.0.1 and v5 |

When upgrading Strata, keep the previous directory for rollback. Install into a fresh Control directory and migrate only the valid policy JSON. Keep old server files, backups and modules in their original directory. Upstream updates may replace the hook. Run `--check` against the directory the server actually uses.

The new hook keeps upstream word-chain detection, draft retries, thinking stall recovery and end-marker parsing. A run of 300 words without recognized sentence boundaries during reasoning can also trigger native recovery. Guarded recovery keeps the request’s sampling parameters. Disabling the guard restores upstream behavior.

## Changes since V5

- **Recheck changed inputs.** The guard recognizes multiple filename patterns and ordered literal file lists, including selected PowerShell loops that use `foreach`, `ReadAllText`, `StringBuilder` and `WriteAllText`. A confirmed input edit allows a fresh tally or rebuild. Repeating a completed overwrite without a new change remains guarded.
- **Distinguish new operations on retry.** A tool can switch files, edit another passage or make a new query. The guard checks `shell` and `powershell` for pending operations, signs of writes and embedded replays of earlier commands. Unrecognized commands remain subject to these checks. Clients control authorization and execution.
- **Keep independent calls in a batch.** A completed duplicate can be skipped while retaining a later independent read, edit or new file creation when eligible. Unconfirmed writes are handled conservatively.
- **Reduce echoes of old notices.** When tools are present, known trailing guard notices in past assistant messages can be removed from the copy rendered into the prompt. The original history, user messages and tool results are preserved. The `filtered_notices` field counts removed notices. The `tool_checks` field reports decision categories and positions without including paths, file contents or raw commands.

For example, after combining a list of 15 files into `book.md`, a successful edit to `unit03.md` can permit the original tally and one new build of `book.md`. Failed edits, unrelated changes, later edits to the output and extra writes in the script cannot use this rule to unlock a repeated overwrite.

The guard uses client-supplied history and cannot inspect disk state. File dependency tracking is limited to literal Windows drive paths and supported command patterns. Dynamic expressions and unmatched results can still lead to a block.

## Behavior

- With Strata reasoning recovery set to `recover`, V7.1.1 detects repeated phrases and numeric variations. It can lower the effort for a recovery pass and then try to close reasoning if repetition persists.
- Prose detection looks for repetition that is still present at the end of the response. By default it requires two confirmations. It skips fenced code and selected structured patterns.
- Tool matching compares names and canonical JSON arguments in the current user turn. A confirmed edit can invalidate a previous read of the same literal Windows path. Repeated writes remain guarded.
- If a duplicate read precedes a distinct allowed read in a parallel batch, V7.1.1 can preserve that later call. When no usable call was delivered, an eligible request can resume **once** within its remaining output and context limits. The guard never executes a tool.

## Install, upgrade from v4, v4.0.1 or v5, and roll back

Use Python 3.12 from the repository root. Replace `<CONTROL>` with the directory containing `VERSION` and `serve/server.py`. Check the Python Control version independently of the GPU backend. Wait until the request queue is empty and all active requests have finished before stopping the target service and applying the patch. The first command is a dry run.

```sh
python -B install.py --control "<CONTROL>"
python -B install.py --control "<CONTROL>" --apply
python -B install.py --control "<CONTROL>" --check
```

For reasoning recovery, merge `"reasoning_loop_recovery": "recover"` into the active Strata model service JSON. Keep all other settings. Start the service again. The installer only works on disk and does not start a process, make network requests or change model configuration. Do not stack this patch on a custom installation with an existing guard hook.

The installer checks the source context and line numbers for the selected patch, deploys `serve/strata_loop_guard_v711.py` and activates the hook last. Existing valid `serve/qwen-loop-guard.json` settings are preserved.

- A fresh install saves the original server as `serve/server.py.before-loop-guard-v7.1.1`.
- For a public `v4` or `v4.0.1` installation, look for `V4 hook recognized` in the preview and use the same commands above. The installer reuses `serve/server.py.before-loop-guard-v4` and leaves the previous `serve/strata_loop_guard.py` in place but inactive. Port any custom code from the old module separately.
- For `v5`, look for `V5 hook recognized`. The original V4 or V5 backup and old module are retained.
- Review any version, backup, hook or module conflict before proceeding. `--check` only inspects files on disk. A running service needs a restart to load the new code.

To tune the policy, edit the installed `serve/qwen-loop-guard.json` and restart. Check for `[qwen-loop]` in service logs or `strata_loop_guard` in the last supported OpenAI streaming chunk after an action. Guard V7.1.1 uses server hook revision 2. Its `Policy.info()` reports `version` as `7.1` and `tool_revision` as `"7.1.1"`.

To roll back, stop the service, run the command below and restart. This restores the original unpatched server, even after an upgrade from V4 or V5. To reactivate V4, run its installer after restoring the server. The backup, helper modules, license notices and JSON remain in place. Revert any manual model configuration changes separately.

```sh
python -B install.py --control "<CONTROL>" --restore
```

Upgrades can replace the hook. Restore before upgrading and verify compatibility again. The installer rejects other Control versions.

## Tests and limitations

Run the standard library tests without installing Strata.

```sh
python -B -m unittest discover -s tests -p test_core.py -v
```

For offline integration tests, use a patched **isolated copy** with the default policy, Strata dependencies and a matching Qwen4 tokenizer directory containing `vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json` and `chat_template.jinja`.

```sh
python -B tests/replay.py --control "<CONTROL>" --tokenizer "<TOKENIZER>" -q
```

The compatibility release passed **27 core tests** and **28 installer scenarios** on Windows with Python 3.12. We ran replays with the stock Qwen4 template and froggeric v23.0. Each template passed **188 tests** on Control 0.1.98 and **185 tests** on Control 0.1.96, with three 0.1.98-only tests skipped on the earlier version.

Replays cover ordered file lists, multiple patterns, rebuilds after edits, tool retries, history filtering, concurrent requests, streaming and non-streaming responses, and long-context budgets. They use real tokenizers, templates, the parser and the loopback HTTP stack with scripted model output. They do not execute tools or measure the repetition rate of a live model.

Heuristics can miss paraphrases or stop intentionally repetitive text. Forced tools, structured responses, insufficient room and a second duplicate may prevent continuation. Deduplication depends on the history supplied by the client. Tool executors remain responsible for authorization and idempotency. Use synthetic examples when reporting issues.

## License

Original contributions are available under [MITNC-1.1 (MIT + No Capture)](LICENSE), identified by `LicenseRef-MITNC-1.1`. This source-available license permits commercial use subject to its conditions and the exclusions in Section 2. Keep the full license, copyright and attribution notices when copying or redistributing the work. See the [license text](LICENSE) for the full terms.

Pre-existing code from [Niko1221/Strata](https://github.com/Niko1221/Strata), including excerpts in both server patches, retains its [MIT license](THIRD_PARTY_NOTICES.md). The MITNC restrictions apply only to this project's original contributions.

Starting with `v4.0.1`, the installer places both notices in `serve/qwen-loop-guard.LICENSE` and `serve/qwen-loop-guard.NOTICES.md`. Upgrades from the public `v4` installer add any missing notices. The notices remain after rollback.
