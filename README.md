# Strata Qwen4 防复读补丁 V5

**非官方补丁 · Strata Control 0.1.96 · Qwen4 · Python 3.12 实测**

减少 Qwen4 在长对话中反复思考、正文复读和重复调用工具的情况。适合通过 Strata 的 OpenAI 兼容接口使用工具的客户端，例如 OpenCode。**模型与分词器不随补丁发布。**

[下载 v5 源码包](https://github.com/ldzp0515-dotcom/strata-qwen4-loop-guard/archive/refs/tags/v5.zip) · [查看服务端改动](server.patch) · [默认配置](qwen-loop-guard.json) · [MITNC-1.1](LICENSE) · [English](README.en.md)

## V5 修复了哪些误拦截

假设工具已把 `part*.md` 合并成 `book.md`。之后客户端确认 `part02.md` 编辑成功，V5 会允许识别出的同一合并命令再执行一次。生成新文件后，也可以再次检查 `book.md` 的长度。没有新的输入变化时，重复合并仍受保护。

- **按文件判断进度。** 支持明确的 Windows 盘符绝对路径、文件名通配符和部分 `glob`、`grep`、PowerShell 读操作。合并仅支持能完整识别的命令，例如 `Get-ChildItem` 枚举分卷、`Get-Content` 读取并拼接、`WriteAllText` 或 `Set-Content` 覆盖独立的输出文件。
- **按结果判断是否成功。** 编辑失败、回执无法配对、只修改无关文件或手动改过输出文件时，不会据此放行旧的覆盖命令。仅更换统计文案也不会解除去重。
- **续答时区分操作。** 同名工具可以换目标或执行不同的受支持只读检查。无法识别的脚本、重复写入和其他副作用仍按原有规则检查。默认策略和最多一次续答的限制保持不变。

## 防复读规则

| 场景 | 处理方式 |
| --- | --- |
| 思考中整段重复，或只替换数字 | 结合 Strata 原生检测、中文逐字分段和数字归一化。在启用 `recover` 时，条件允许就先降低本次思考强度。再次命中时尝试结束思考。 |
| 正文持续复读 | 连续达到阈值并确认尾部仍在重复后停止，保留已输出内容。围栏代码块和部分结构化行会跳过检测。 |
| 同一工具重复执行 | 按名称和规范化 JSON 参数匹配，结合当前用户轮内的执行结果。对已成功或待确认的同参数写入采取更保守的拦截策略。 |
| 先读取、成功编辑、再复查 | 命中受支持的 Windows 绝对路径且有顺序明确的成功编辑结果时，允许复查同一文件。重复编辑仍受保护。 |
| 一批读取中夹杂重复项 | 在允许并行、工具已声明等条件下，保留后面不同目标的合法读取。对相邻调用的额外检查最多 512 个词元。 |
| 拦截后没有交付有效工具 | 自动工具模式下，在原请求剩余输出和上下文空间内最多续答 **一次**。允许回答、换读不同文件或不同偏移等。若已交付可用调用，则交给客户端继续。 |

举例来说，同一轮里重复读取 `a.md` 已达上限，接着读取 `b.md` 时，V5 可以丢弃重复的前一项，把后一项交给客户端。它不会自行执行工具。传给客户端的操作依然受客户端权限控制。

## 安装或从公开版 v4、v4.0.1 升级

1. 解压或克隆本仓库。在实际使用的 **Control 目录** 找到 `VERSION` 和 `serve/server.py`。确认 `VERSION` 为 `0.1.96`。这是 Python 控制层版本，不能用 GPU 引擎或整包版本替代。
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

安装器检查 19 处补丁上下文，保留原文件的换行和 UTF-8 BOM 设置。它先部署 `serve/strata_loop_guard_v5.py`，保留已有的有效 `serve/qwen-loop-guard.json`，最后切换 `serve/server.py` 的导入。

- 全新安装会将原始服务文件备份为 `serve/server.py.before-loop-guard-v5`。
- 从公开版 `v4` 或 `v4.0.1` 升级时，预览应显示 `V4 hook recognized`。确认后用同一组命令直接升级。安装器沿用 `serve/server.py.before-loop-guard-v4`。旧模块 `serve/strata_loop_guard.py` 留在原位，服务改用 V5。自行修改的旧模块代码需另行迁移。
- 若预览报告版本、备份、钩子或模块冲突，请先检查本地修改。不要覆盖冲突文件。

公开版直接从 `serve/` 加载策略，限定 Qwen4 系列。它不依赖专用控制台。若你的安装已经通过自定义启动器加载了防复读模块，**不要重复安装**。代码中的 `qwen_guard_revision = 2` 表示接口修订号，策略版本由 `Policy.info()["version"]` 标识为 5。

## 参数与触发记录

默认值在 [qwen-loop-guard.json](qwen-loop-guard.json)。安装后编辑目标服务 `serve/` 下的同名文件，再重启服务。

| 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `true` | V5 策略开关。关闭后，Strata 自身的配置仍然有效。 |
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

发布前在 Windows、Python 3.12、Control 0.1.96 上通过了 **21 项基础测试**。全新安装、从 `v4` 升级、从 `v4.0.1` 升级这三种环境各通过了同一套 **117 项回放测试**。回放包含分卷改动后重新合并、错误回执、同名工具复查、 120 种读取组合、流式与非流式响应、取消、长上下文预算、结构化输出和并发请求隔离。测试用真实分词器、模板、解析器以及临时的本机回环 HTTP 服务，使用脚本模拟模型输出，不执行真实工具。测试结果不能代表真实模型的复读发生率。

## 回退与升级

停止目标服务后，运行以下命令并重新启动服务。

```sh
python -B install.py --control "<CONTROL>" --restore
```

`--restore` 恢复安装防复读补丁之前的原始 `server.py`，保留备份、模块、声明和策略文件。从 V4 升级后使用此命令也会停用整个补丁。如需重新启用 V4，请在恢复后用对应版本的安装器安装。若手动改过 `reasoning_loop_recovery`，可按需还原。上游升级前建议先回退。升级可能覆盖服务端钩子，**不会自动继承 V5**。其他版本需重新核对服务代码并完成回归。

## 限制

- 这是启发式检测，可能对高重复度正文误判，也可能漏掉语义相同、写法不同的循环。已发出的文本不会撤回。
- 续答需要足够的剩余空间。强制工具、部分结构化请求或再次拦截时可能停止。文件复查仅覆盖明确可识别的调用和成功回执，不解析任意命令行。
- 去重记录限于当前用户轮，依赖客户端传入历史。不能保证外部操作恰好执行一次。写入类工具仍应自行处理权限、确认和幂等。
- 请用合成示例报告问题，附上版本、触发动作及预期行为。不要公开真实对话、文件内容、令牌、私有地址或原始日志。

## 许可证

本项目的原创部分采用 [MITNC-1.1（MIT + No Capture）](LICENSE)，标识为 `LicenseRef-MITNC-1.1`。这是一份源码可用许可证。未被第 2 条排除的使用者遵守许可条件后可以商用。复制或再分发时请保留完整许可证、版权和相关声明。具体条件以[许可原文](LICENSE)为准。

[Strata](https://github.com/Niko1221/Strata) 原有代码（含 `server.patch` 中引自上游的片段）继续适用 [MIT 许可](THIRD_PARTY_NOTICES.md)。MITNC-1.1 的限制仅适用于本项目的原创贡献。

从 `v4.0.1` 起，安装器把两份声明保存到 `serve/qwen-loop-guard.LICENSE` 和 `serve/qwen-loop-guard.NOTICES.md`。从公开版 `v4` 升级时会补齐缺少的声明。回退后声明仍会保留。
