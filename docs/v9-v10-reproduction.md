# V9–V10 复现与演示

## 无 GPU 小样

使用 Python 3.11。合成交易、账本向量和故障注入使用本地 SQLite 与固定模型协议响应。此处验证业务逻辑、分母和恢复。

```bash
python -m pip install -e '.[web,test]'
python scripts/setup/prepare_public_demo.py
python -m pytest -q tests/test_v9_efficiency.py tests/test_v9_memory.py tests/test_retail_workload.py tests/test_recovery.py
```

重点观察三个断言：失败的模型尝试仍计入账本；两条无 SQL 的覆盖通知后，销售额追问仍从第 1 轮恢复；先查去重客户数再切换销售发票数，只保留国家和月份，并应用非取消发票谓词。

前端使用 Node.js 24。启动本地 Vite 后可执行只替换浏览器 API 的合成回放，观察结果、单位和来源是否都可见。

```bash
npm --prefix web ci
npm --prefix web run typecheck
npm --prefix web run lint
npm --prefix web run build
npm --prefix web exec -- playwright install chromium
npm --prefix web run dev -- --port 8766
# 另一个终端
npm --prefix web test -- chat-answer.spec.ts
```

## V9 账本和历史读取

从干净检出运行合成状态生成。V9.1 的增长曲线可在 CPU 上重新生成。读取四模式探针还需要实验用 Qwen 的 `tokenizer.json`。

```bash
export PYTHONPATH="$PWD/src"
RUN="$PWD/results/v9-v10-repro"
mkdir -p "$RUN"
python scripts/experiments/replay_v91_growth.py --output "$RUN/growth"
python -m pip install tokenizers==0.23.3
python scripts/experiments/replay_v9_read_candidates.py --growth "$RUN/growth" \
  --tokenizer "$QWEN_DIR/tokenizer.json" --output "$RUN/reads"
```

正式 GPU 对照使用 [锁定的模型、vLLM 与原生 Suffix 环境](v5-reproduction.md)。在 Linux 推理服务器设置 `QWEN_DIR`、`EMBEDDING_DIR`、`VLLM_PYTHON`、`ARCTIC_SITE` 和 `GPU_UUID` 为对应的绝对路径，应用环境安装 `numpy==2.4.6`。下例生成 V2.2.1 冻结负载并加入 V9 长链。历史正式成绩另含早期 V2.2 的 672 轮；持有对应冻结输入时，两条命令都添加 `--previous-v22` 来复现该块。

```bash
python -m pip install numpy==2.4.6
python scripts/experiments/run_v22.py prepare
common=(--model-dir "$QWEN_DIR" --embedding-dir "$EMBEDDING_DIR" \
  --vllm-python "$VLLM_PYTHON" --arctic-site "$ARCTIC_SITE" --gpu-uuid "$GPU_UUID")
v9=(--stage formal --historical "$PWD/results/v2.2.1-memory/frozen/acceptance" \
  --data "$RUN/v9-data" --registration "$RUN/v9-registration.json" \
  --schema "$PWD/data/processed/business_orders_v1/schema.sql" --output "$RUN/v9" "${common[@]}")
python scripts/experiments/run_v9_memory.py freeze "${v9[@]}"
python scripts/experiments/run_v9_memory.py run "${v9[@]}"
```

[账本口径与手算向量](v9-efficiency-results.md) · [增长测量](v9.1-memory-growth.md) · [正式 V9.2 结果](v9-memory-results.md)

## V10 零售双臂复现

在同一个 Linux 服务器设置上述 `common` 和 `RUN`。从 [UCI Online Retail II](https://doi.org/10.24432/C5CG6D) 下载 ZIP 或 XLSX，将 `UCI_ARCHIVE` 指向该文件。数据准备脚本校验全量交易行数。每次配对固定库和 schema 的哈希，在实际预测前从 `retail_lines` 生成独立参考。

```bash
python -m pip install -e '.[retail]'
RETAIL="$PWD/data/databases/online_retail_ii"
python scripts/setup/prepare_online_retail_ii.py "$UCI_ARCHIVE" "$RETAIL"
retail=(--database "$RETAIL/online_retail_ii.sqlite" --schema "$RETAIL/schema.sql")
mkdir "$RUN/v10-freeze"
python scripts/experiments/run_v10_retail.py "$RUN/v10-freeze" --freeze-only \
  "${retail[@]}" "${common[@]}"
python scripts/experiments/v101_retail_cases.py "$RUN/v101-freeze" "$RUN/v10-freeze" \
  "$RETAIL/online_retail_ii.sqlite" "$RETAIL/schema.sql"
trial=(--frozen "$RUN/v101-freeze" --normalize-metadata "${retail[@]}" "${common[@]}")
python scripts/experiments/run_v101_retail.py development "$RUN/v101-development" "${trial[@]}"
python scripts/experiments/run_v101_retail.py holdout "$RUN/v101-holdout" \
  --development "$RUN/v101-development" "${trial[@]}"
```

开发和留出使用不同题集。留出入口要求开发已通过且代码及配对选项指纹相同。检查 `registration.json`、`comparison.json`、各块的 `receipt.json` 及 `engine-closed.json`。验收记录按原运行收据报告。公开重生成的数据与环境指纹由本次注册记录，适合复核同一方法和分母。

## 三分钟工作台演示

按 [安装指南](getting-started.md#6-使用-v101-工作台)启动 V10.1 配置。现场演示使用真实模型和 UCI 库。无 GPU 时采用上面的回归和浏览器回放，演示时标明其合成性质。

| 时间 | 操作与证据 |
| --- | --- |
| 0:00–0:35 | 在中文订单问「2026 年 3 月上海有多少笔订单」，追问「那深圳呢」。说明日期仍来自原轮。 |
| 0:35–1:10 | 重新打开历史会话。用小样展示取消轮不会成为来源，重启继续使用已保存快照。 |
| 1:10–1:45 | 切换 UCI 零售，问丹麦 2011 年 4 月销售额。插问两个超覆盖日期后输入「按上次成功查询的分析，期间改为 2011 年 11 月。」演示沿用第 1 轮和 £2,699.57，再明确指定另一个国家。 |
| 1:45–2:30 | 展示账本手算小样：零模型路径、一次模型请求、一次失败尝试。说明为什么未知用量不能填零，退化记录如何保留。 |
| 2:30–3:00 | 对照 V9.2 长链 Token 和 V10.1 的 68/75 → 72/75。说明仍有三条主题歧义澄清失败，以及如何切回 V8。 |
