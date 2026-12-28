# Strata Qwen4 Loop Guard V5

[中文说明](README.md) · [Download v5](https://github.com/ldzp0515-dotcom/strata-qwen4-loop-guard/archive/refs/tags/v5.zip) · [Server diff](server.patch) · [Default policy](qwen-loop-guard.json) · [MITNC-1.1](LICENSE)

An independent patch for **Strata Control 0.1.96** and Qwen4. It targets repeated reasoning, repetitive prose and duplicate tool calls in long sessions. The release uses the same guard logic and policy as the original local integration. It loads the policy from the server directory so it can run without a custom dashboard.

## What changed in V5

If a tool combines `part*.md` into `book.md` and the client then confirms a successful edit to `part02.md`, V5 can allow the same recognized build once more. A successful rebuild also permits fresh checks of the output. Further repeats remain guarded.

- The guard tracks literal Windows drive paths, filename wildcards, selected `glob`, `grep` and PowerShell reads, and a narrow set of complete PowerShell scripts. These scripts enumerate inputs with `Get-ChildItem`, join their contents with `Get-Content`, and overwrite a separate output with `WriteAllText` or `Set-Content`.
- Failed edits, ambiguous results and changes to unrelated files do not authorize another overwrite. A later edit to the output cancels the pending rebuild allowance. Changing only the report labels does not count as progress.
- During a recovery pass, the same tool can run a distinct supported read-only check. The existing duplicate-write protections still apply to unrecognized commands. Policy defaults and the single recovery limit are unchanged.

## Behavior

- With Strata reasoning recovery set to `recover`, V5 detects repeated phrases and numeric variations. It can lower the effort for a recovery pass and then try to close reasoning if repetition persists.
- Prose detection looks for repetition that is still present at the end of the response. By default it requires two confirmations. It skips fenced code and selected structured patterns.
- Tool matching compares names and canonical JSON arguments in the current user turn. A confirmed edit can invalidate a previous read of the same literal Windows path. Repeated writes remain guarded.
- If a duplicate read precedes a distinct allowed read in a parallel batch, V5 can preserve that later call. When no usable call was delivered, an eligible request can resume **once** within its remaining output and context limits. The guard never executes a tool.

## Install, upgrade from v4 or v4.0.1, and roll back

Use Python 3.12 from the repository root. Replace `<CONTROL>` with the directory containing `VERSION` and `serve/server.py`. Check the Python Control version independently of the GPU backend. Start with a dry run and stop the target service before applying the patch.

```sh
python -B install.py --control "<CONTROL>"
python -B install.py --control "<CONTROL>" --apply
python -B install.py --control "<CONTROL>" --check
```

For reasoning recovery, merge `"reasoning_loop_recovery": "recover"` into the active Strata model service JSON. Keep all other settings. Start the service again. The installer only works on disk and does not start a process, make network requests or change model configuration. Do not stack this patch on a custom installation with an existing guard hook.

The installer checks 19 source hunks, deploys `serve/strata_loop_guard_v5.py` and activates the hook last. Existing valid `serve/qwen-loop-guard.json` settings are preserved.

- A fresh install saves the original server as `serve/server.py.before-loop-guard-v5`.
- For a public `v4` or `v4.0.1` installation, look for `V4 hook recognized` in the preview and use the same commands above. The installer reuses `serve/server.py.before-loop-guard-v4` and leaves the previous `serve/strata_loop_guard.py` in place but inactive. Port any custom code from the old module separately.
- Review any version, backup, hook or module conflict before proceeding. `--check` only inspects files on disk. A running service needs a restart to load the new code.

To tune the policy, edit the installed `serve/qwen-loop-guard.json` and restart. Check for `[qwen-loop]` in service logs or `strata_loop_guard` in the last supported OpenAI streaming chunk after an action. Guard V5 reports policy version 5 and uses server hook revision 2.

To roll back, stop the service, run the command below and restart. This restores the original unpatched server, even after an upgrade from V4. To reactivate V4, run its installer after restoring the server. The backup, helper modules, license notices and JSON remain in place. Revert any manual model configuration changes separately.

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

The release passed **21 core tests** on Windows with Python 3.12 and Control 0.1.96. A fresh install and upgrades from `v4` and `v4.0.1` each passed the same **117 replay tests**. The suite covers input changes, rebuilds, ambiguous results, distinct checks using the same tool, 120 read-batch permutations, cancellation, streaming, concurrent requests and long-context budgets. It uses the actual tokenizer, parser and loopback HTTP stack with scripted model output. No model weights, live conversations or real tool executions are needed.

Heuristics can miss paraphrases or stop intentionally repetitive text. Forced tools, structured responses, insufficient room and a second duplicate may prevent continuation. Deduplication depends on the history supplied by the client. Tool executors remain responsible for authorization and idempotency. Use synthetic examples when reporting issues.

## License

Original contributions are available under [MITNC-1.1 (MIT + No Capture)](LICENSE), identified by `LicenseRef-MITNC-1.1`. This source-available license permits commercial use subject to its conditions and the exclusions in Section 2. Keep the full license, copyright and attribution notices when copying or redistributing the work. See the [license text](LICENSE) for the full terms.

Pre-existing code from [Niko1221/Strata](https://github.com/Niko1221/Strata), including excerpts in `server.patch`, retains its [MIT license](THIRD_PARTY_NOTICES.md). The MITNC restrictions apply only to this project's original contributions.

Starting with `v4.0.1`, the installer places both notices in `serve/qwen-loop-guard.LICENSE` and `serve/qwen-loop-guard.NOTICES.md`. Upgrades from the public `v4` installer add any missing notices. The notices remain after rollback.
