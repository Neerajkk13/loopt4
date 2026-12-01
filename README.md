# LoopT4

High-throughput custom CUDA (`sm_75`) Tensor-Parallel (`TP=2`) inference engine and OpenAI/Anthropic/Responses HTTP server for **Inkling-2-Mini** (~26B looped MoE) on **2× NVIDIA T4 (16 GB)** GPUs.

## Highlights

- **Custom Turing (`sm_75`) CUDA Kernels (0 register spills):**
  - Tile-split 4-warp `sX` **NVFP4** and **MXFP8** MoE prefill kernels (`M <= 1024`) that split hot experts into 64-pair tiles across `blockIdx.y` to eliminate routing-skew stragglers.
  - **INT8 Tensor-Core global attention** supporting up to **328k context** (`327,680` slots) inside 2×16 GB VRAM.
  - CUDA-Graph-captured lockstep `TP=2` P2P AllReduce + fused short-conv4 decode path.
- **Adaptive Confidence-Truncated TP=2 DSpark Speculative Decoding:**
  - **Greedy (`temperature=0`):** 100% bit-exact match against the `M=1` baseline.
  - **Stochastic (`temperature > 0`) + `--draft-min-p 0.6`:** Inside `dspark_tp2.py`'s CUDA graph, each GPU records `(max_logit, logsumexp)` (`+0.68 ms` overhead) so the host computes exact sharded top-1 softmax probabilities without mid-graph P2P barriers, truncates uncertain tail drafts, and replays the matching target verify CUDA graph (`M = 2 .. K + 1`).
  - **Batched Top-128 Sampling:** Single batched GPU→CPU prefetch per verify step with `logit_softcap`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `seed`, and zero-copy penalty tracking.
- **Zero-Overhead On-Load PEFT LoRA Merging (`--lora-dir` / `LLM_LORA_REPO`):**
  - Supports attention LoRA adapters such as [`harness-hub/Inkling-2-Mini-pi-adapted`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) (`r=32`, `lora_alpha=64`, ~54 MB).
  - Merges $\Delta W = \frac{\alpha}{r}(B \cdot A)$ in FP32 on CPU directly into the 24 physical `q/k/v/o` projections before `TP=2` slicing and W8A16 quantization—automatically propagating across all 3 core loop passes with **0 ms/step runtime overhead**, **0 extra VRAM**, untouched NVFP4/MXFP8 MoE weights, and no `transformers`/`peft` dependency.
- **Multi-Turn Prefix KV Cache:** Snapshots engine + `sconv` + DSpark drafter KV states in CPU RAM for exact prefix reuse across turns, cutting incremental TTFT to **0.6–2.9 s** on 10k–38k coding conversations.
- **Zero-Dependency HTTP Server (`serve/server.py`):**
  - Supports **OpenAI Chat Completions** (`/v1/chat/completions`), **OpenAI Completions** (`/v1/completions`), **OpenAI Responses** (`/v1/responses`), and **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`).
  - Exact token-ID wire parser for Inkling-2-Mini's native thinking (`<|content_thinking|>`), text (`<|content_text|>`), and live-streamed tool-call JSON arguments (`<|content_invoke_tool_json|>`).

---

## Benchmarks (2× NVIDIA T4, P2P Enabled)

Measured on native Inkling-2-Mini safetensors checkpoints (`thinkingmachines/Inkling-2-Mini`, `nokeepai/Inkling-2-Mini-Unbound`, and `harness-hub/Inkling-2-Mini-pi-adapted`) with `INT8` global KV cache and `TP=2` DSpark:

### Prefill & Prefix KV Cache

| Workload | Context / Setting | Throughput / Latency | Peak VRAM / GPU |
| :--- | :--- | :--- | :--- |
| **Prefill (`M=1024`)** | 8k pos | **1,739 tok/s** (588.8 ms / 1024 tok) | 11.99 GB |
| **Prefill (`M=1024`)** | 131k pos | **1,283 tok/s** (798.0 ms / 1024 tok) | 11.99 GB |
| **Prefill (`M=1024`)** | 262k pos | **1,016 tok/s** (1007.4 ms / 1024 tok) | 11.99 GB |
| **Prefill (`M=1024`)** | 328k pos | **871 tok/s** (1176.3 ms / 1024 tok) | 12.64 GB |
| **Multi-Turn Cached Prefill** | 10k → 38k ctx | **0.6 – 2.9 s TTFT** (13k–40k eff tok/s) | ~11.7 GB |

### Adaptive `--draft-min-p` vs. Fixed Draft Horizon (`T=0.6`)

Standalone parity & threshold sweep (`128` generated tokens at `T=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0.05`):

| Configuration | Prose / Reasoning | Code Generation | Avg `k_keep` (Prose / Code) | Step Time (Prose / Code) |
| :--- | :---: | :---: | :---: | :---: |
| Fixed `K=4` (`draft_min_p=0.0`) | `53.1 tok/s` | `98.0 tok/s` | `4.00 / 4.00` | `42.2 / 41.8 ms` |
| Fixed `K=6` (`draft_min_p=0.0`) | `41.2 tok/s` | `100.7 tok/s` | `6.00 / 6.00` | `47.8 / 48.9 ms` |
| Adaptive `K=6, draft_min_p=0.5` | **64.2 tok/s** | `101.7 tok/s` | `2.26 / 4.93` | `37.8 / 46.6 ms` |
| **Adaptive `K=6, draft_min_p=0.6`** | **62.4 tok/s** | **106.4 tok/s** | `2.13 / 4.89` | `37.3 / 46.3 ms` |
| Adaptive `K=6, draft_min_p=0.7` | `55.4 tok/s` | `98.8 tok/s` | `1.25 / 3.93` | `33.1 / 43.5 ms` |

### End-to-End Agentic Coding Sessions (`T=0.6`, `effort=high`, `max_gen=32000`)

Measured across full multi-turn coding sessions (thinking + file `write` + tool calls + final response, up to `38k` context):

| Model & Setting | Thinking / Prose (`2.2–3.3` acc) | Sustained Code `write` (`9k–11.5k` tok) | Peak Burst / Tool Call | Free VRAM / GPU (`262k` slots) |
| :--- | :---: | :---: | :---: | :---: |
| **`thinkingmachines/Inkling-2-Mini` (`K=6, min_p=0.6`)** | `60.9 – 71.4 tok/s` (`40.4–41.2 ms`) | **102.0 tok/s** (`4.98` acc) | **116.5 tok/s** (`6.21` acc) | 2.16 GiB |
| **`thinkingmachines/Inkling-2-Mini` (`K=5, min_p=0.6`)** | **63.3 – 77.3 tok/s** (`38.7–42.4 ms`) | **109.8 tok/s** (`5.68/6.0` acc) | **110.0 tok/s** (`5.69` acc) | 2.20 GiB |
| **`thinkingmachines/Inkling-2-Mini` (`K=4, min_p=0.6`)** | `59.8 – 70.1 tok/s` (**`38.1–39.9 ms`**) | **97.8 tok/s** (`101.5` pure write) | **104.7 tok/s** (`4.39` acc) | **2.24 GiB** |
| **`thinkingmachines/Inkling-2-Mini` + `pi` LoRA (`min_p=0.6`)** | `55.0 – 62.0 tok/s` (**`37.7–43.0 ms`**) | **92.6 tok/s** (`4.40` acc, `47.5 ms`) | **102.4 tok/s** (`5.54` acc) | 2.20 GiB |
| **`nokeepai/Inkling-2-Mini-Unbound` (`K=6, min_p=0.6`)** | `63.0 – 80.0 tok/s` (`40.6–44.6 ms`) | **89.1 tok/s** (`97.2` pure write) | **110.9 tok/s** (`4.11` acc) | 2.16 GiB |
| **`nokeepai/Inkling-2-Mini-Unbound` (`K=5, min_p=0.6`)** | `63.3 – 75.4 tok/s` (`40.4–44.6 ms`) | `87.6 tok/s` (`95.4` pure write) | `104.3 tok/s` (`3.95` acc) | 2.20 GiB |
| **`nokeepai/Inkling-2-Mini-Unbound` (`K=4, min_p=0.6`)** | `64.9 – 68.0 tok/s` (**`38.5–39.4 ms`**) | `85.9 tok/s` (`86.8` pure write) | `92.8 tok/s` (`3.69` acc) | **2.24 GiB** |

### Base vs. `harness-hub/Inkling-2-Mini-pi-adapted` LoRA (Same Coding Task, `T=0.6`, `effort=high`)

| Metric | Base (`K=6`, 15 turns) | Base (`K=5`, 5 turns) | **Base + `pi` LoRA (16 turns)** |
| :--- | :---: | :---: | :---: |
| **End-to-end wall time** | `5m 51s` (`351 s`) | `7m 23s` (`443 s`) | **`4m 24s` (-25% vs `K=6`)** |
| **Total generated tokens** | `22,869` | `34,176` | **`17,436` (-23.8% vs `K=6`)** |
| **Total thinking output** | `25,628 chars` | `63,815 chars` | **`17,835 chars` (-30.4% vs `K=6`)** |
| **Final active context** | `27.9k tok` | `38.3k tok` | **`22.8k tok`** |
| **Prefix cache hits** | `14 / 14` | `4 / 4` | **`15 / 15` (`0.64–1.30 s` tool TTFT)** |

---

## Performance Tuning Guide

### 1. Adaptive Speculative Drafting (`--draft-n` + `--draft-min-p`)

Without confidence truncation, a fixed `K=6` draft horizon forces every verify step through the `M=7` target graph (`~48–54 ms/step`), penalizing reasoning turns where stochastic acceptance averages `2.3–2.8 tok/step`.

With **`--draft-min-p 0.6`**, LoopT4 truncates each draft block at the first token whose sharded top-1 probability drops below `0.6` (minimum `k_keep = 1`, `M_verify = 2`) and replays the matching target verify CUDA graph (`M = 2 .. K + 1`):
- **During `<|content_thinking|>` and prose:** Drafts automatically shrink to `1–2` tokens (`38–41 ms/step`), lifting reasoning throughput by **+51%** (`41.2 → 62.4 tok/s`) over fixed `K=6`.
- **During structured code writes:** High-confidence syntax and identifier streaks keep `4–6` draft tokens (`46–51 ms/step`), sustaining **93–110 tok/s** (and up to **116.5 tok/s** on tool calls).

**Recommended presets:**
- **`--draft-n 6 --draft-min-p 0.6` (Default):** Best all-around setting for agentic coding (`write` / `edit` heavy workflows) and `nokeepai/Inkling-2-Mini-Unbound`, unlocking full 6-token code bursts (`110–116.5 tok/s`).
- **`--draft-n 5 --draft-min-p 0.6`:** Sweet spot for `thinkingmachines/Inkling-2-Mini` (base or `+ pi` LoRA), capturing 95% of max code acceptance (`5.68 / 6.0` tok/step, `109.8 tok/s` sustained file writes) while trimming ~1 ms/step off reasoning turns.
- **`--draft-n 4 --draft-min-p 0.6`:** Lowest per-step latency (`38.1–39.9 ms/step`) and highest free VRAM (`2.24 GiB`/GPU) for chat, Q&A, or reasoning-dominant sessions.

### 2. Using PEFT LoRA Adapters (e.g., `harness-hub/Inkling-2-Mini-pi-adapted`)

LoopT4 merges standard PEFT attention LoRA adapters (`q_proj`, `k_proj`, `v_proj`, `o_proj`, including `use_rslora` and `fan_in_fan_out`) on CPU during `load_real_inkling2_tp2()` directly before `TP=2` sharding and W8A16 quantization.

- **Pair with the exact base checkpoint:** Always load `harness-hub/Inkling-2-Mini-pi-adapted` on top of **`thinkingmachines/Inkling-2-Mini`**, not `nokeepai/Inkling-2-Mini-Unbound`.
- **DSpark compatibility:** The adapter does not modify embeddings, `lm_head`, or `mtp.safetensors`, so LoopT4 keeps the base `TP=2` DSpark drafter with exact rejection sampling. Base-drafter acceptance dips modestly (~9–12%), while `--draft-min-p 0.6` keeps per-step latency flat (`37.7–47.5 ms/step`) and the adapter's tighter planning cuts end-to-end task wall time by **~25%**.
- **Recommended settings for `pi`:**
  - Set `--effort high`, `--max-gen 32000`, and **`--no-concise-tools`** (`LLM_LOOPT4_CONCISE_TOOLS="0"`) so the adapter's RL-trained tool-call pacing runs unmodified without LoopT4's extra system prompt hint.
  - Test `--temperature 0.6` (higher DSpark acceptance) vs. `--temperature 1.0` (the adapter's HF evaluation temperature).
  - In `~/.pi/agent/models.json`, configure `"api": "openai-completions"` (hitting `/v1/chat/completions`), which matches the adapter's RL training format.
- **Adapter scale tuning:** Use `--lora-scale` (`LLM_LORA_SCALE`, default `1.0`) to dial adapter strength up or down on load without modifying weights.

### 3. Sampling, Penalties & Client Overrides

- **Greedy vs. Stochastic:**
  - `LLM_TEMPERATURE="0"` (`--temperature 0`) bypasses stochastic sampling and runs the bit-exact greedy `DSpark` path (`97.5 tok/s`).
  - `LLM_TEMPERATURE="0.6"` (with `top_p=0.95`, `top_k=20`, `min_p=0.05`) uses batched sharded top-128 (`64/GPU`) GPU→CPU prefetching once per verify step with exact DSpark rejection sampling.
- **Keep penalties at `0` / `1.0` for coding:**
  - `repetition_penalty=1.0` and `presence_penalty=0.0` disable per-step `seen_set` tracking completely (zero host overhead).
  - `presence_penalty` applies an additive logit penalty to every previously seen token; values above `0.3` can degrade code quality by penalizing recurring syntax tokens (`\n`, `:`, quotes, indentation).
- **Server defaults vs. client payloads:** `--temperature`, `--top-p`, and `--effort` act as server defaults; OpenAI/Anthropic clients (Claude Code, Cline, pi) can override them per request via JSON fields (`temperature`, `reasoning_effort`, `thinking.budget_tokens`).

### 4. Maximizing Multi-Turn Prefix KV Cache Hits (`--prefix-cache`)

LoopT4 snapshots KV + `sconv` + DSpark drafter states in CPU RAM after each prompt prefill (`>= 256` tokens) and restores the cached prefix whenever the next turn strictly extends the previous prompt.

- **Keep `effort`, `tools`, and the system prompt constant within a conversation.** Inkling-2-Mini's `chat_template.jinja` injects the reasoning effort header (`Thinking effort level: 0.7` vs `0.9`) right after the system prompt—*before* the conversation history. Changing `effort` mid-session alters that early token and invalidates the downstream prefix cache.
- **Check cache reuse in server logs:** Every cached turn logs `[prefill] <new> new tok (cached <reused>/<total>) in <dt>s`. If `cached 0/...` appears mid-conversation, check whether your client changed `reasoning_effort`, rotated tool schemas, or injected a changing timestamp into the system prompt.

### 5. Context Length, Chunk Size & Output Cap

- **`--max-len` (`LLM_MAX_LEN`):** Default is `262144` (262k slots, ~11.71 GiB/GPU, leaving ~2.16–2.24 GiB headroom with `M=2..7` verify graphs). Can be raised up to `327680` (328k slots, ~12.6 GiB/GPU).
- **`--chunk-size` (`LLM_LOOPT4_CHUNK_SIZE`):** Keep at `1024` (maximum) to saturate the tiled `sX` NVFP4/MXFP8 MoE prefill kernels (`1,100–1,739 tok/s`).
- **`--max-gen` (`LLM_LOOPT4_MAX_GEN`):** `kaggle_run.py` defaults to `32000` (`server.py` CLI default `16384`). Keep at `32000` when running `thinkingmachines/Inkling-2-Mini` at `effort=high` so long thinking chains do not truncate before emitting tool calls.
- **`--concise-tools` & `--loop-guard`:** Enabled by default. `--concise-tools` nudges base checkpoints toward modular file edits over giant shell heredocs (disable via `--no-concise-tools` when using the `pi` LoRA); `--loop-guard` halts degenerate periodic repetition loops early.

### 6. Kaggle Runtime, Tunnel & Thermal Notes

- **Clear stale notebook environment variables:** In Kaggle notebooks, `os.environ` persists across cell runs inside the same kernel. Reset `LLM_*` keys at the top of your cell before switching models or adapters:
  ```python
  import os
  for k in [k for k in os.environ if k.startswith("LLM_")]:
      del os.environ[k]

  os.environ["LLM_MODEL"] = "thinkingmachines/Inkling-2-Mini"
  os.environ["LLM_LORA_REPO"] = "harness-hub/Inkling-2-Mini-pi-adapted"
  os.environ["LLM_LOOPT4_DRAFT_N"] = "5"
  os.environ["LLM_LOOPT4_DRAFT_MIN_P"] = "0.6"
  os.environ["LLM_LOOPT4_MAX_GEN"] = "32000"
  os.environ["LLM_LOOPT4_CONCISE_TOOLS"] = "0"
  os.environ["LLM_EFFORT"] = "high"
  os.environ["LLM_TEMPERATURE"] = "0.6"
  ```
- **Cloudflare Tunnel `429` rate limits:** Anonymous `trycloudflare.com` quick tunnels are occasionally rate-limited (`status 429`) on shared Kaggle egress IPs. `kaggle_run.py` retries up to 5 times with backoff; for uninterrupted uptime, create a free Cloudflare Zero Trust named tunnel and set Kaggle Secret `CLOUDFLARE_TUNNEL_TOKEN` alongside `LLM_TUNNEL_URL="https://your-subdomain.example.com"`.
- **GPU P2P & T4 thermal headroom:** LoopT4 requires `torch.cuda.can_device_access_peer(0, 1) == True`. Passive-cooled T4s are 70 W cards; on poorly cooled VMs, die temperatures above `80°C` trigger thermal clock throttling (`SwThermalSlowdown`, `0x20`), slowing prefill and causing step latency to creep upward during 100s+ writes. Restarting the Kaggle session usually lands on a cooler node (`~50–65°C`, flat step latency across 280s+ turns).

---

## Quickstart on Kaggle (2× T4)

1. Create a Kaggle notebook with **Accelerator: GPU T4 x2** and **Internet: On**.
2. *(Optional)* Add Kaggle Secrets:
   - `HF_TOKEN` — faster Hugging Face weight downloads.
   - `LLM_API_KEY` — fixed API key (auto-generated if omitted).
   - `CLOUDFLARE_TUNNEL_TOKEN` + set `LLM_TUNNEL_URL` — free named tunnel to avoid quick-tunnel `429` limits.
3. *(Optional)* Set `LLM_MODEL` / `LLM_LORA_REPO` env vars (see snippet above), then paste [`kaggle_run.py`](kaggle_run.py) into a notebook cell and run it.

The first run clones `https://github.com/Neerajkk13/loopt4.git` and compiles `loopt4_ext` for `sm_75` (~1–2 min).

**Skip rebuilds across sessions:** Save `/kaggle/working/loopt4` (including the compiled `loopt4_ext*.so`) as a Kaggle Dataset and attach it to your notebook. `kaggle_run.py` automatically reuses any valid `loopt4` directory, `.zip`, or prebuilt `.so` found under `/kaggle/working`, `/kaggle/input`, or `/tmp`. Set `LLM_LOOPT4_REBUILD="1"` to force a fresh clone and rebuild from GitHub.

---

## Local / Linux Server Setup

### Requirements
- 2× NVIDIA T4 (`sm_75`) with **GPU P2P enabled** (`torch.cuda.can_device_access_peer(0, 1) == True`)
- CUDA Toolkit (`nvcc`) + PyTorch with CUDA support
- Python packages: `torch`, `tokenizers`, `jinja2`, `safetensors`, `huggingface_hub`
- Native Inkling-2-Mini safetensors checkpoint (`thinkingmachines/Inkling-2-Mini`, `nokeepai/Inkling-2-Mini-Unbound`, or `nokeepai/Inkling-2-Mini-Prime`) and optional PEFT attention LoRA (`harness-hub/Inkling-2-Mini-pi-adapted`)

### Build & Run

```bash
git clone [https://github.com/Neerajkk13/loopt4.git](https://github.com/Neerajkk13/loopt4.git)
cd loopt4

# Compile sm_75 CUDA extension serially
MAX_JOBS=1 TORCH_CUDA_ARCH_LIST="7.5" python3 setup.py build_ext --inplace

# Launch base server (OpenAI + Anthropic + Responses)
python3 -u serve/server.py \
  --model-dir /path/to/Inkling-2-Mini \
  --model-id thinkingmachines/Inkling-2-Mini \
  --host 0.0.0.0 --port 8000 \
  --api-key my-secret-key \
  --max-len 262144 \
  --chunk-size 1024 \
  --dspark --draft-n 6 --draft-min-p 0.6 \
  --max-gen 32000 \
  --temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0.05 \
  --effort high

# Or launch with on-load pi LoRA adapter merged at startup
python3 -u serve/server.py \
  --model-dir /path/to/thinkingmachines_Inkling-2-Mini \
  --model-id thinkingmachines/Inkling-2-Mini \
  --lora-dir /path/to/harness-hub_Inkling-2-Mini-pi-adapted \
  --lora-scale 1.0 \
  --host 0.0.0.0 --port 8000 \
  --api-key my-secret-key \
  --max-len 262144 --chunk-size 1024 \
  --dspark --draft-n 5 --draft-min-p 0.6 \
  --max-gen 32000 \
  --temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0.05 \
  --effort high --no-concise-tools
```

---

## Server CLI & Environment Options

| CLI Flag (`serve/server.py`) | Env Var (`kaggle_run.py`) | Default (`server.py` / `kaggle_run.py`) | Description |
| :--- | :--- | :--- | :--- |
| `--model-dir` / `--model-id` | `LLM_MODEL_DIR` / `LLM_MODEL` | required / `nokeepai/Inkling-2-Mini-Unbound` | Base checkpoint directory and served model ID |
| `--lora-dir` | `LLM_LORA_REPO` / `LLM_LORA_DIR` | `""` | Optional HF repo or local dir of PEFT attention LoRA (`adapter_config.json` + `adapter_model.safetensors`) |
| `--lora-scale` | `LLM_LORA_SCALE` | `1.0` | Multiplier applied on top of `lora_alpha / r` during on-load merge |
| `--max-len` | `LLM_MAX_LEN` | `262144` | Global KV cache slots (up to `327680`) |
| `--chunk-size` | `LLM_LOOPT4_CHUNK_SIZE` | `1024` | Prefill chunk size (`64–1024`) |
| `--dspark` / `--draft-n` | `LLM_LOOPT4_DSPARK` / `LLM_LOOPT4_DRAFT_N` | `False` / `1` · `6` | Enable TP=2 DSpark drafter and max draft horizon `K` (`3–6`) |
| `--draft-min-p` | `LLM_LOOPT4_DRAFT_MIN_P` | `0.0` / `0.6` | Truncate drafts where global top-1 confidence `< p` (`0` = off) |
| `--max-gen` | `LLM_LOOPT4_MAX_GEN` | `16384` / `32000` | Maximum generated tokens per turn (`32000` recommended for `effort=high`) |
| `--temperature` | `LLM_TEMPERATURE` | `0.0` / `0.6` | `0` = bit-exact greedy; `> 0` = batched sharded top-128 sampling |
| `--top-p` / `--top-k` / `--min-p` | `LLM_TOP_P` / `LLM_TOP_K` / `LLM_MIN_P` | `0.95` / `20` / `0.05` | Nucleus, top-k, and min-p probability filters |
| `--repetition-penalty` / `--presence-penalty` | `LLM_REPETITION_PENALTY` / `LLM_PRESENCE_PENALTY` | `1.0` / `0.0` | Multiplicative repeat & additive presence penalties |
| `--seed` | `LLM_SEED` | *(none)* | Optional integer RNG seed for reproducible stochastic sampling |
| `--effort` / `--thinking` | `LLM_EFFORT` / `LLM_THINKING` | `high` / `on` | Inkling reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) |
| `--prefix-cache` / `--no-prefix-cache` | `LLM_LOOPT4_PREFIX_CACHE` | `True` (`1`) | Multi-turn in-memory prefix KV cache |
| `--loop-guard` / `--no-loop-guard` | `LLM_LOOPT4_LOOP_GUARD` | `True` (`1`) | Early stop on cyclic repetition loops |
| `--concise-tools` / `--no-concise-tools` | `LLM_LOOPT4_CONCISE_TOOLS` | `True` (`1`) | System hint favoring modular file write/edit calls (disable for `pi` LoRA) |
| `--log-interval` | `LLM_LOOPT4_LOG_INTERVAL` | `15.0` | Seconds between live prefill/decode progress logs (`0` = off) |
| *(launcher only)* | `LLM_LOOPT4_REPO` / `LLM_LOOPT4_REBUILD` | repo URL / `0` | Git clone URL; set rebuild to `1` to force fresh clone + `sm_75` compile |

---

## Repository Structure

```text
loopt4/
├── README.md
├── setup.py                       # PyTorch CUDA extension build (sm_75)
├── kaggle_run.py                  # One-cell Kaggle 2x T4 launcher + HF LoRA download + Cloudflare tunnel
├── csrc/
│   ├── common_sm75.cuh            # Shared Turing PTX helpers, warp reductions & CUDA macros
│   ├── bindings.cpp               # pybind11 bindings for loopt4_ext
│   ├── hybrid_attn_sm75.cu        # SWA FP16 + INT8-TC global attention kernels
│   ├── nvfp4_mxfp8_moe_sm75.cu    # Tiled NVFP4/MXFP8 MoE + W8A16 + P2P argmax kernels
│   └── attnres_sconv_sm75.cu      # AttnRes + short-conv4 + P2P AllReduce kernels
├── python/
│   ├── __init__.py
│   ├── config.py                  # Inkling-2-Mini model configuration
│   ├── tp2_engine.py              # TP=2 engine, on-load LoRA merge, multi-M verify graphs & batched top-128 sampling
│   └── dspark_tp2.py              # TP=2 sharded DSpark speculative drafter with top-1 confidence output
├── serve/
│   ├── __init__.py
│   └── server.py                  # OpenAI + Anthropic + Responses streaming HTTP server
└── tests/
    └── check_*.py                 # Parity, bit-exactness & kernel verification scripts (run with PYTHONPATH=.)
```
