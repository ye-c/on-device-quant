# On-Device Quantization Experiment

## 目标
在端侧硬件（Mac M3 16GB 统一内存，高内存压力状态下）进行 LLM 的量化实验。
针对 1.5B 级别模型，度量 PTQ 量化对体积、推理速度 (TTFT / Decode throughput)、峰值内存和模型精度 (困惑度 PPL) 的影响，
并如实给出帕累托前沿与崩点结论。

## 环境与依赖
本项目使用 [uv](https://docs.astral.sh/uv/) 统一管理依赖环境：
```bash
# 安装/同步锁定依赖
uv sync
```

## 实验管线
1. 下载基座模型与评测数据 (`scripts/download.py`)。
2. 将基座量化为不同位宽档位 (`scripts/quantize.py`)。
3. 评测每档位的困惑度退化 (`scripts/evaluate.py`)。
4. 测试各档位的性能与内存消耗 (`scripts/benchmark.py`)。

模型矩阵：

| 档位 | 目录 | 量化方式 |
| --- | --- | --- |
| 原生 bfloat16 | `models/Qwen2.5-1.5B` | 未量化 |
| INT8 | `models/Qwen2.5-1.5B-INT8` | affine, group_size=64, bits=8 |
| INT4 | `models/Qwen2.5-1.5B-INT4` | affine, group_size=64, bits=4 |

## 评测口径（三档完全同条件）

**困惑度（PPL）** — `scripts/evaluate.py`

- 数据集：WikiText-2 raw `test` split（`data/val.txt`，299,078 tokens）
- 纯文本直接 tokenize，**不注入 BOS/EOS**
- 窗口 512、步长 512，尾部不足一窗直接丢弃（`window_starts()` 计算，本数据丢弃 70 tokens）
- shift 对齐：`logits[:, :-1, :]` 预测 `tokens[:, 1:]`
- **精度**：`logits.astype(mx.float32)` 后再 `cross_entropy(..., reduction='sum')`，逐窗总 NLL 用 Python `float` 累加
  —— bfloat16 在千级 NLL 求和上有 0.3%~1% 的截断误差，会污染 INT4 与 INT8 之间的差值判定
- `PPL = exp(total_nll / total_tokens)`，`total_tokens` 按每窗 511 个预测位累加

**延迟与吞吐** — `scripts/benchmark.py`

- Prompt：`The quick brown fox jumps over the lazy dog because`（10 tokens），`--max-tokens 128`
- 采样：`make_sampler(temp=0.0)` 贪婪解码，确定性可复现
- TTFT：首 token 产出时刻 − 推理开始时刻（**含完整 prefill**）
- Decode：`(生成 token 数 − 1) / (结束时刻 − 首 token 时刻)`，严格剔除 prefill 与模型载入

**内存双口径**

- Peak RSS：后台线程 10ms 轮询 `psutil` 进程 RSS 峰值（含 KV Cache 动态增长）
- Metal Peak：`mlx.core.get_peak_memory()`（框架原生分配器峰值，从模型载入前开始计）
- Swap：全系统口径（`psutil.swap_memory`），运行期间净增超 512MB 即熔断中断

**内存安全**：开跑前预检 `swap 已用 ≤ 2.2GB` 且 `保守可用 ≥ 3.5GB`
（保守可用 = `available − 800MB` 预留，`available` 已含 free/inactive/speculative）；
连续评测时预检失败会做 3×12s 复核退避，仍不满足则退出码 1，**不下调阈值硬跑**。

## 帕累托前沿对比

环境：macOS 15.8.4 / Apple M3 / arm64 / python 3.12.9 / mlx 0.32.5 / mlx-lm 0.32.2
条件：PPL = WikiText-2 test split 全量 584 窗（298,424 预测位）；TTFT / Decode / 内存 = 同一 prompt、`--max-tokens 128`、greedy（temp=0），**每档重复 5 次取中位数**（区间见文末原始输出）。

| Model / Precision | Weight Size | WikiText-2 PPL | TTFT (ms) | Decode (tokens/s) | Peak RSS (MB) | Peak Metal (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| bfloat16（原生） | 3.087 GB (2.875 GiB) | **12.0771** | 165.22 | 27.57 | 3206.9 | 2957.2 |
| INT8（affine g64） | 1.640 GB (1.528 GiB) | **12.0770** | 94.55 | 50.93 | 1906.2 | 1585.2 |
| INT4（affine g64） | 0.869 GB (0.809 GiB) | **14.0482** | 66.08 | 92.80 | 1166.9 | 849.4 |

相对原生 bfloat16 的变化：

| 档位 | 体积 | PPL | TTFT | Decode | Peak RSS | Peak Metal | 512-token prefill 吞吐 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| INT8 | −46.9% | −0.001%（噪声级） | −42.8% | **1.85×** | −40.6% | −46.4% | **0.74×（变慢 35%）** |
| INT4 | −71.8% | **+16.3%** | −60.0% | **3.37×** | −63.6% | −71.3% | **0.69×（变慢 46%）** |

> 「512-token prefill 吞吐」来自 PPL 评测全量前向耗时：412.4s（bf16）/ 558.1s（INT8）/ 600.7s（INT4），同一 584 窗 × 512 token、无生成阶段。

## 分析与崩点

### 1. 真相之一是：Decode 的加速来自**内存带宽**，不是低比特点积单元

自回归 decode 每生成一个 token 都要把全部权重从统一内存读一遍，是彻底的带宽受限路径。权重重 4×/8× 变轻，decode 就近似等比例变快。
实测（5 次中位数）：INT8 **1.85×**、INT4 **3.37×**；对应权重体积比（bf16 3.087GB）为 INT8 1.88×、INT4 3.55×，
即实测达到体积比近似的 **98% / 95%** —— decode 几乎完全由带宽解释，剩下的几个百分点是 dequant 与 kernel 开销。
这在 Apple Silicon 上尤其明显：Metal 没有为 INT8/INT4 提供独立的高吞吐点积通路，`mlx` 的量化 matmul 实际是 **dequant → bfloat16 计算**，算力并不增加——收益全部来自“少读字节”。
按 `AGENTS.md` 诚实底线声明：本项目**未观察到**任何低比特算力加速；3.37× 是带宽红利，不是算力红利。

### 2. 真相之二是：算力受限的 Prefill 反而变慢

同一批 584×512 token 前向，INT8 耗时是 bf16 的 1.35 倍、INT4 是 1.46 倍——因为 prefill 是 compute-bound，量化只带来 dequant 开销，没有算力补偿。

TTFT 看上去相反（INT8/INT4 比 bf16 快 43%/60%），原因是那张表的 prompt 只有 10 tokens：TTFT 几乎全是固定开销与权重读取，读得少就快。**两个口径必须并报**，只报其一会得出相反的工程结论。
实用推论：短 prompt 交互 ➜ 量化档全面占优；长上下文 RAG / 批量打分（prefill 主导）➜ bf16 仍是最快。

### 3. PPL：INT8 基本无损，INT4 是真正的拐点

- bf16 → INT8：12.0771 → 12.0770（总 NLL 743 467.56 → 743 464.88，298 424 个预测位上差 2.68，相对 −9×10⁻⁶）。
  这在测量噪声量级，**不是“精度提升”**；正确的陈述是「INT8 PTQ 对 1.5B 基座在 PPL 口径上无可测退化」。
  原严格单调式 `PPL(INT4) ≥ PPL(INT8) ≥ PPL(bfloat16)` 在 INT8 档以 1×10⁻⁴ 的差失败（属于噪声，不是退化），
  经漂移回流协调者后已按科学容差口径定案：
  `PPL(INT4) ≥ PPL(INT8)` 且 `PPL(INT8) ≤ PPL(bfloat16) × 1.01`（容差上限 12.1979）——
  实测 14.0482 ≥ 12.0770 且 12.0770 ≤ 12.1979，**两条均成立**。
- bf16 → INT4：avg loss 2.4913 → 2.6425，PPL **+16.3%**。这是明显的精度退化，不是噪声。

### 4. 崩点：INT4 出现复读循环（单样本观察）

同一 prompt、greedy 128 tokens：

- bf16：`it is a good way to start a sentence. The quick brown fox jumps over the lazy dog because …` 循环回显 prompt
- INT8：输出了一段连贯的 palindrome 解题思路（唯一没有崩的档位）
- INT4：`It is a very short sentence.` 连续复读（脚本 `text.count()` 统计的 5 次样本中为 17 次）直至截断

诚实边界：三档都使用 greedy（temp=0），本就易陷入循环，bf16 自己也循环（只是循环形态不同），因此**不能**据此声称 INT8 质量优于 bf16；n=1 样本也不足以量化崩率。
但 INT4 的复读退化与它的 PPL +16.3% 方向一致，可认为 **INT4(g64) 已越过该模型的可用性拐点**。

### 5. 推荐档位

| 场景 | 推荐 | 理由 |
| --- | --- | --- |
| 默认 / 通用 | **INT8** | 体积 −46.9%、Metal −46.4%、decode 1.85×、PPL 与 bf16 无可测差异 |
| 长上下文 prefill 密集 | bf16 | prefill 比 INT8 快 35%，比 INT4 快 46% |
| 极端内存受限 | INT4，附风险声明 | −71.8% 体积、−71.3% Metal，代价是 PPL +16.3% 与复读风险 |

### 6. 内存安全记录

三轮 PPL 与三轮 benchmark 均为串行执行，各档 swap 净增 **全程 0 MB**，未触发 512MB 熔断；所有档位均通过开跑预检（保守可用 ≥ 3.5GB）。未下调任何阈值。

## 原始评测输出

```text
# bf16  models/Qwen2.5-1.5B
windows=584 tokens=298424 total_nll=743467.5605 avg_loss=2.491313 PPL=12.0771
耗时 412.4s | peak_rss=2866.4MB peak_metal=3596.6MB swap_delta=0.0MB

# INT8  models/Qwen2.5-1.5B-INT8
windows=584 tokens=298424 total_nll=743464.8761 avg_loss=2.491304 PPL=12.0770
耗时 558.1s | peak_rss=2017.9MB peak_metal=2408.9MB swap_delta=0.0MB

# INT4  models/Qwen2.5-1.5B-INT4
windows=584 tokens=298424 total_nll=788584.0730 avg_loss=2.642495 PPL=14.0482
耗时 600.7s | peak_rss=1246.8MB peak_metal=1800.4MB swap_delta=0.0MB

# benchmark（--max-tokens 128，同 prompt，greedy，每档 5 次中位数 [min~max]）
bf16 ttft=165.22ms [158.76~177.12] decode=27.57t/s [27.47~27.74] rss=3206.9MB [3151.7~3224.0] metal=2957.2MB swap_delta=0.0MB
INT8 ttft= 94.55ms [ 86.89~103.46] decode=50.93t/s [50.41~51.92] rss=1906.2MB [1903.9~1907.8] metal=1585.2MB swap_delta=0.0MB
INT4 ttft= 66.08ms [ 63.29~ 77.04] decode=92.80t/s [91.64~92.92] rss=1166.9MB [1162.7~1171.4] metal= 849.4MB swap_delta=0.0MB
```

注 1：上表的 Peak RSS / Metal Peak 亦取 5 次中位数；同档在 PPL 评测中的峰值更高（bf16 metal 3596.6MB），因 512-token 窗口的 activation 与 KV 更大。两个口径都属真实测量，不取最大值也不取最小值掩饰。
注 2：性能类指标一律报中位数而非单次值。首轮曾出现 bf16 decode 单次 19.00 t/s 的离群读数，同条件下 5 次重测紧密聚集在 27.47~27.74 t/s，经审查指出后已弃用该单点（它会把 INT8/INT4 加速倍数高估约 45%）。

## 复现命令

```bash
# 1. 下载基座权重与评测数据
uv run python scripts/download.py

# 2. 串行量化 INT8 / INT4（含幂等自检）
uv run python scripts/quantize.py

# 3. 三档困惑度（标准 512/512 滑窗，全量 584 窗）
uv run python scripts/evaluate.py --model-path models/Qwen2.5-1.5B
uv run python scripts/evaluate.py --model-path models/Qwen2.5-1.5B-INT8
uv run python scripts/evaluate.py --model-path models/Qwen2.5-1.5B-INT4

# 4. 三档延迟 / 吞吐 / 双口径内存
uv run python scripts/benchmark.py --model-path models/Qwen2.5-1.5B      --max-tokens 128
uv run python scripts/benchmark.py --model-path models/Qwen2.5-1.5B-INT8 --max-tokens 128
uv run python scripts/benchmark.py --model-path models/Qwen2.5-1.5B-INT4 --max-tokens 128

# 5. 端到端服务启动与自测试
uv run python scripts/test_client.py --self-test
```

## 本地 Agent Harness 对话服务接入

经综合评测验证，**Qwen2.5-1.5B-INT8** 在端侧表现达到帕累托最优（PPL 相对基座无可测退化，体积与显存减半至 1.6GB，Decode 吞吐翻倍至 51 tokens/s）。项目提供搭载进程内 Bearer Token 鉴权的 OpenAI 兼容 HTTP 服务，方便各类本地 Agent Harness（如 Pi、OpenCode、LlamaIndex 等）无缝接入。

### 1. 启动服务

```bash
# 默认监听 127.0.0.1:8080，加载 INT8 模型，使用默认测试密钥
uv run python scripts/serve.py

# 推荐运行方式：指定持久化日志文件（自动创建父目录），支持 tail -f 实时观测
uv run python scripts/serve.py --port 8080 --log-file logs/server.log

# 实时查阅服务审计与请求耗时日志
tail -f logs/server.log
```

自动化健康、鉴权与功能自测（含日志审计断言）：
```bash
uv run python scripts/test_client.py --self-test
```

### 2. 结构化日志与请求审计

服务通过标准库 `logging` 提供端到端请求审计能力：
- **CLI 参数**：`--log-file <路径>`（如 `logs/server.log`），自动创建目录，同时保留控制台输出。
- **日志格式**：`[YYYY-MM-DD HH:MM:SS] [INFO] [serve] <IP> <METHOD> <PATH> -> <STATUS> (<ELAPSED>ms)`。
- **401 告警与脱敏**：鉴权失败触发 WARNING 告警（如 `Auth FAILED from 127.0.0.1: 401 Unauthorized for GET /v1/models`），日志全程绝不回显任何 Authorization 密钥明文。
- **实时监控**：可直接使用 `tail -f logs/server.log` 观察每笔请求的真实端到端处理耗时（含 SSE 流式）。

### 3. Agent Harness 配置参数

| 配置项 | 推荐值 | 说明 |
| --- | --- | --- |
| `base_url` | `http://127.0.0.1:8080/v1` | OpenAI 兼容接口根路径 |
| `api_key` | `$LOCAL_API_KEY` 或 `sk-local-test-key-only` | Bearer Token 鉴权凭证（缺失或错误拒绝并返回 401） |
| `model` | `Qwen2.5-1.5B-INT8` | 任意非空字符串（服务端单模型固定挂载已选量化档，仅回显不强校验） |

### 4. 调用示例

**curl（命令行）**：

```bash
# 非流式生成
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-local-test-key-only" \
  -d '{
    "model": "Qwen2.5-1.5B-INT8",
    "messages": [{"role": "user", "content": "Explain unified memory in one sentence."}],
    "temperature": 0.0,
    "max_tokens": 64
  }'

# SSE 流式生成 (stream=True)
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-local-test-key-only" \
  -d '{
    "model": "Qwen2.5-1.5B-INT8",
    "messages": [{"role": "user", "content": "Count from 1 to 5."}],
    "stream": true
  }'
```

**Python（OpenAI 官方 SDK）**：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="sk-local-test-key-only",  # 或 os.environ["LOCAL_API_KEY"]
)

response = client.chat.completions.create(
    model="Qwen2.5-1.5B-INT8",
    messages=[{"role": "user", "content": "Hello, local M3 agent!"}],
    max_tokens=64,
    temperature=0.0,
)
print(response.choices[0].message.content)
```

### 5. 本地运行与安全局限声明

- **本地环回限制**：服务默认强制监听 `127.0.0.1` 环回接口，严禁在未加外置加密与隔离保护的情况下对外网或不可信局域网开放。
- **上游基础防护声明**：底层 `mlx_lm.server` 仅实现基础安全性检查与单用户队列调度，不具备生产级多租户鉴权、速率限制（Rate Limit）与抗 DoS 攻击能力。
- **凭证安全原则**：文档与测试代码中一律采用显式声明的虚构占位凭证（`sk-local-test-key-only`），实际多 Agent 联调推荐通过 `$LOCAL_API_KEY` 注入环境变量，服务端日志全程自动脱敏（掩码显示）。
