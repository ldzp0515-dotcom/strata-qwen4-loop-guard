# Strata Qwen4 防复读补丁 V7.1.1

**非官方补丁 · Strata 0.2.46 · Control 0.1.98 / 0.1.96 · Python 3.12 实测**

减少 Qwen4 在长对话中反复思考、正文复读和重复调用工具的情况。适合通过 Strata 的 OpenAI 兼容接口使用工具的客户端，例如 OpenCode。**模型与分词器不随补丁发布。**

[下载 V7.1.1 适配版](https://github.com/ldzp0515-dotcom/strata-qwen4-loop-guard/archive/refs/tags/v7.1.1-strata.0.2.46.zip) · [默认配置](qwen-loop-guard.json) · [MITNC-1.1](LICENSE) · [English](README.en.md)

## Strata 0.2.46 兼容性

[Strata 0.2.46](https://github.com/Niko1221/Strata/releases/tag/v0.2.46) 的 Windows 安装包使用 Control 0.1.98。安装器根据目标目录的 `VERSION` 选择补丁。两版使用相同的 V7.1.1 规则、阈值和默认配置。

| Control 版本 | 服务端改动 | 支持的安装路径 |
| --- | --- | --- |
| 0.1.98 | [20 处改动](server-0.1.98.patch) | 全新安装、检查、回退、重新安装 |
| 0.1.96 | [原有 19 处改动](server.patch) | 上述操作及从公开版 v4、v4.0.1、v5 升级 |

从旧版 Strata 切换到 0.2.46 时，保留旧目录以便回退。在新 Control 目录中安装，可迁移原有的有效策略 JSON。不要把旧版的 `server.py`、备份或模块复制到新版目录。上游更新程序可能会替换服务代码，升级后请对实际启动的 Control 目录运行 `--check`。

新版保留上游的长词串检测、草稿失败重试、思考流停滞恢复和结束标记解析。例如，思考中连续 300 个英文单词之间没有断句标点或换行，就可能触发原生检测。开启补丁后，防复读恢复会保留请求的采样参数。关闭补丁后，服务按上游逻辑处理。

## 从 V5 升级后有哪些变化

- **输入变了，可以重新统计和合并。** 现在能识别多组通配符和按固定顺序列出的文件名，支持部分使用 `foreach`、`ReadAllText`、`StringBuilder` 和 `WriteAllText` 的 PowerShell 命令。历史记录确认某个输入编辑成功后，可以再运行一次对应的统计或合并。再次合并前如果没有新的输入变化，仍会拦截重复写入。
- **续答时区分不同操作。** 相同工具可以换文件、换编辑位置或执行新的查询。对 `shell` 和 `powershell`，会比较已执行的命令，检查待确认的操作、可能的写入和嵌入的旧命令。未识别的命令仍受这些检查约束。客户端负责工具授权与执行。
- **尽量保留同一批里的有效调用。** 已完成的重复项后面若紧跟可以独立执行的读取、编辑或新建文件，满足条件时保留后者。对未完成的写入继续采取保守策略。
- **减少复述旧的拦截提示。** 在带工具的请求中，仅从送入模板的历史副本里去掉已知的助手消息末尾提示。保留原始对话、用户消息和工具回执。诊断字段 `filtered_notices` 记录过滤条数，`tool_checks` 记录判定类别和位置，不含文件内容、路径或命令原文。

例如，按清单把 15 个分卷合并为 `book.md`，再编辑其中的 `unit03.md`。若客户端返回能匹配的成功回执，原命令可以重新统计并生成一次更新后的 `book.md`。编辑失败、只改无关文件、后来又改动输出文件或脚本夹带额外写入，都不能凭这次编辑解除覆盖保护。

规则只依据客户端提供的历史，无法读取磁盘状态。文件依赖识别限于明确的 Windows 盘符路径和能完整解析的命令。动态表达式和无法配对的回执仍可能导致拦截。

## 防复读规则

| 场景 | 处理方式 |
| --- | --- |
| 思考中整段重复，或只替换数字 | 结合 Strata 原生检测、中文逐字分段和数字归一化。在启用 `recover` 时，条件允许就先降低本次思考强度。再次命中时尝试结束思考。 |
| 正文持续复读 | 连续达到阈值并确认尾部仍在重复后停止，保留已输出内容。围栏代码块和部分结构化行会跳过检测。 |
| 同一工具重复执行 | 按名称和规范化 JSON 参数匹配，结合当前用户轮内的执行结果。对已成功或待确认的同参数写入采取更保守的拦截策略。 |
| 先读取、成功编辑、再复查 | 命中受支持的 Windows 绝对路径且有顺序明确的成功编辑结果时，允许复查同一文件。重复编辑仍受保护。 |
| 一批读取中夹杂重复项 | 在允许并行、工具已声明等条件下，保留后面不同目标的合法读取。相邻调用的筛选有长度限制。 |
| 拦截后没有交付有效工具 | 自动工具模式下，在原请求剩余输出和上下文空间内最多续答 **一次**。允许回答、换读不同文件或不同偏移等。若已交付可用调用，则交给客户端继续。 |

举例来说，同一轮里重复读取 `a.md` 已达上限，接着读取 `b.md` 时，V7.1.1 可以丢弃重复的前一项，把后一项交给客户端。它不会自行执行工具。传给客户端的操作依然受客户端权限控制。

## 安装或从公开版 v4、v4.0.1 或 v5 升级

1. 解压或克隆本仓库。在实际使用的 **Control 目录** 找到 `VERSION` 和 `serve/server.py`。确认 `VERSION` 为 `0.1.98` 或 `0.1.96`。这是 Python 控制层版本，不能用 GPU 引擎或整包版本替代。
2. 在仓库根目录运行以下命令。将 `<CONTROL>` 换成实际路径。首条命令只检查兼容性，确认无活动请求并停止目标服务后再执行 `--apply`。

```sh
python -B install.py --control "<CONTROL>"
python -B install.py --control "<CONTROL>" --apply
python -B install.py --control "<CONTROL>" --check
```

3. 若要启用思考恢复，在 **Strata 实际读取的模型服务 JSON 配置** 中合并下列字段。如果已有此值，保持原样即可。保留其他字段。

```json
{
  "reasoning_loop_recovery": "recover"
}
```

4. 重新启动目标服务，在新请求中验证。安装器不会联网、启停服务、修改模型权重、重写模型配置、调整最大输出或修改思考预算。`--check` 只检查磁盘文件。已启动的 Python 进程需要重新加载才能使用补丁。

安装器逐处核对对应版本的补丁上下文和行号，保留原文件的换行和 UTF-8 BOM 设置。它先部署 `serve/strata_loop_guard_v711.py`，保留已有的有效 `serve/qwen-loop-guard.json`，最后切换 `serve/server.py` 的导入。

- 全新安装会将原始服务文件备份为 `serve/server.py.before-loop-guard-v7.1.1`。
- 从公开版 `v4` 或 `v4.0.1` 升级时，预览应显示 `V4 hook recognized`。确认后用同一组命令直接升级。安装器沿用 `serve/server.py.before-loop-guard-v4`。旧模块 `serve/strata_loop_guard.py` 留在原位，服务改用 V7.1.1。自行修改的旧模块代码需另行迁移。
- 从公开版 `v5` 升级时，预览应显示 `V5 hook recognized`，保留原来的 V4 或 V5 备份和旧模块。
- 若预览报告版本、备份、钩子或模块冲突，请先检查本地修改。不要覆盖冲突文件。

公开版直接从 `serve/` 加载策略，限定 Qwen4 系列。它不依赖专用控制台。若你的安装已经通过自定义启动器加载了防复读模块，**不要重复安装**。代码中的 `qwen_guard_revision = 2` 表示接口修订号，`Policy.info()` 中的 `version` 为 `7.1`，`tool_revision` 为 `"7.1.1"`。

## 参数与触发记录

默认值在 [qwen-loop-guard.json](qwen-loop-guard.json)。安装后编辑目标服务 `serve/` 下的同名文件，再重启服务。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `true` | V7.1.1 策略开关。关闭后，Strata 自身的配置仍然有效。 |
| `check_every_tokens` | 256 | 检测间隔，仍需满足长度等条件 |
| `reasoning_literal` / `reasoning_numeric` | 0.25 / 0.20 | 思考的字面重复和数字归一化阈值 |
| `reasoning_second_hit` | `end_thinking` | 再次命中时尝试收束思考 |
| `content_enabled` / `content_confirmations` | `true` / 2 | 正文检测开关与连续确认次数 |
| `content_literal` / `content_numeric` | 0.55 / 0.65 | 正文的两类阈值 |
| `tool_dedup` / `resume_after_duplicate` | `true` / `true` | 工具去重与受限续答 |
| `recent_calls` / `read_limit` / `failed_limit` | 8 / 2 / 2 | 近期调用窗口、重复读取和失败重试阈值。另保留有限的写入记录。 |

触发时可在服务日志中查找 `[qwen-loop]`，在支持的 OpenAI 流式响应末块中查找 `strata_loop_guard`。重点看 `actions`、`block_reasons`、`tool_resumes`、`tool_resume_outcome` 和 `stop`。没有触发动作时，流式末块可能没有此字段。客户端也可能隐藏扩展字段。

## 验证

基础测试仅使用 Python 标准库，直接在仓库根目录执行。

```sh
python -B -m unittest discover -s tests -p test_core.py -v
```

完整回归请在**隔离的 Control 副本**上安装补丁，使用默认策略、具备 Strata 依赖的 Python，以及匹配的 Qwen4 分词器目录。该目录须包含 `vocab.json`、`merges.txt`、`token_type.json`、`tokenizer.json` 和 `chat_template.jinja`。

```sh
python -B tests/replay.py --control "<CONTROL>" --tokenizer "<TOKENIZER>" -q
```

本次适配在 Windows、Python 3.12 上通过了 **27 项基础测试**和 **28 组安装与异常处理检查**。使用 Qwen4 原配模板和 froggeric v23.0 分别回放，Control 0.1.98 每组通过 **188 项**，Control 0.1.96 每组通过 **185 项**，跳过 3 项新版专用测试。

回放覆盖固定文件清单、多组通配符、修改后重新合并、误拦后的续答、历史提示过滤、并发请求、流式与非流式接口和长上下文预算。测试使用真实分词器、模板、解析器和本机回环 HTTP 服务，由脚本模拟模型输出，不执行工具。结果不能用于估算真实模型的复读率。

## 回退与升级

停止目标服务后，运行以下命令并重新启动服务。

```sh
python -B install.py --control "<CONTROL>" --restore
```

`--restore` 恢复安装防复读补丁之前的原始 `server.py`，保留备份、模块、声明和策略文件。从 V4 或 V5 升级后使用此命令也会停用整个补丁。如需重新启用 V4，请在恢复后用对应版本的安装器安装。若手动改过 `reasoning_loop_recovery`，可按需还原。上游升级前建议先回退。升级可能覆盖服务端钩子，**不会自动继承 V7.1.1**。其他版本需重新核对服务代码并完成回归。

## 限制

- 这是启发式检测，可能对高重复度正文误判，也可能漏掉语义相同、写法不同的循环。已发出的文本不会撤回。
- 续答需要足够的剩余空间。强制工具、部分结构化请求或再次拦截时可能停止。文件复查仅覆盖明确可识别的调用和成功回执，不解析任意命令行。
- 去重记录限于当前用户轮，依赖客户端传入历史。不能保证外部操作恰好执行一次。写入类工具仍应自行处理权限、确认和幂等。
- 请用合成示例报告问题，附上版本、触发动作及预期行为。不要公开真实对话、文件内容、令牌、私有地址或原始日志。

## 许可证

本项目的原创部分采用 [MITNC-1.1（MIT + No Capture）](LICENSE)，标识为 `LicenseRef-MITNC-1.1`。这是一份源码可用许可证。未被第 2 条排除的使用者遵守许可条件后可以商用。复制或再分发时请保留完整许可证、版权和相关声明。具体条件以[许可原文](LICENSE)为准。

[Strata](https://github.com/Niko1221/Strata) 原有代码（含两个服务端补丁中引自上游的片段）继续适用 [MIT 许可](THIRD_PARTY_NOTICES.md)。MITNC-1.1 的限制仅适用于本项目的原创贡献。

从 `v4.0.1` 起，安装器把两份声明保存到 `serve/qwen-loop-guard.LICENSE` 和 `serve/qwen-loop-guard.NOTICES.md`。从公开版 `v4` 升级时会补齐缺少的声明。回退后声明仍会保留。
