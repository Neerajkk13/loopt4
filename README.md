# LoopT4

High-throughput custom CUDA (`sm_75`) Tensor-Parallel (`TP=2`) inference engine and OpenAI/Anthropic HTTP server for **Inkling-2-Mini** (~26B total / 3B active looped MoE) on **2× NVIDIA T4 (16 GB)** GPUs.

## Highlights

- **Custom Turing (`sm_75`) CUDA Kernels (0 register spills):**
  - Tile-split 4-warp `sX` **NVFP4** and **MXFP8** MoE prefill kernels (`M <= 1024`) that split hot experts into 64-pair tiles across `blockIdx.y` to prevent routing-skew stragglers.
  - **INT8 Tensor-Core global attention** supporting up to **328k context** (`327,680` slots) in 2×16 GB VRAM.
  - CUDA-Graph-captured lockstep `TP=2` P2P AllReduce + short-conv4 fused decode path.
- **TP=2 DSpark Speculative Decoding (Greedy & Stochastic):**
  - **Greedy (`temperature=0`):** 100% bit-exact match against `M=1` baseline.
  - **Stochastic (`temperature > 0`):** Sharded top-128 (`64/GPU`) CUDA-Graph sampling with `logit_softcap`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`, `seed`, and exact speculative rejection sampling.
- **Multi-Turn Prefix KV Cache:** Snapshots engine + DSpark drafter state in CPU RAM across up to 4 turns, reusing unchanged prefixes for ~1–3s TTFT on 32k–55k coding conversations.
- **Zero-Dependency Production Server (`serve/server.py`):**
  - Supports **OpenAI Chat Completions** (`/v1/chat/completions`), **OpenAI Completions** (`/v1/completions`), **OpenAI Responses** (`/v1/responses`), and **Anthropic Messages** (`/v1/messages`, `/v1/messages/count_tokens`).
  - Exact token-ID wire parser for Inkling-2-Mini's native thinking (`<|content_thinking|>`), text (`<|content_text|>`), and live-streamed tool-call JSON arguments (`<|content_invoke_tool_json|>`).

## Benchmarks (2× NVIDIA T4, P2P Enabled)

Measured on native Inkling-2-Mini safetensors weights with `INT8` global KV cache and `TP=2` DSpark (`K=6`):

| Workload | Context / Length | Throughput / Latency | Peak VRAM / GPU |
| :--- | :--- | :--- | :--- |
| **Prefill (`M=1024`)** | 8k pos | **1,739 tok/s** (588.8 ms / 1024 tok) | 11.99 GB |
| **Prefill (`M=1024`)** | 131k pos | **1,283 tok/s** (798.0 ms / 1024 tok) | 11.99 GB |
| **Prefill (`M=1024`)** | 262k pos | **1,016 tok/s** (1007.4 ms / 1024 tok) | 11.99 GB |
| **Prefill (`M=1024`)** | 328k pos | **871 tok/s** (1176.3 ms / 1024 tok) | 12.64 GB |
| **Real Code Prefill + DSpark KV** | 16k tokens | **1,588 tok/s** (10.31 s) | 12.07 GB |
| **Multi-Turn Cached Prefill** | 32k → 55k ctx | **1.0 – 2.9 s TTFT** (17k–47k eff tok/s) | ~12.0 GB |
| **Decode `M=1` / Verify `M=7`** | 262k ctx | **30.98 ms** / **61.09 ms** (draft `K=6`: 7.58 ms) | 11.99 GB |
| **Code DSpark `K=6` (Greedy `T=0`)** | Short ctx | **97.5 tok/s** (4.32 tok/step, 100% bit-exact) | ~11.8 GB |
| **Code DSpark `K=6` (Sampled `T=0.6–0.7`)** | Short → 33k ctx | **101 – 108 tok/s** (4.75 – 6.29 tok/step) | ~12.0 GB |

> **Context ceiling note:** `262144` (262k) is the default; `327680` (328k) fits cleanly with ~2 GB headroom per GPU. Contexts above ~400k exceed 2×T4 VRAM with INT8 KV + DSpark.

## Quickstart on Kaggle (2× T4)

1. Create a Kaggle notebook with **Accelerator: GPU T4 x2** and **Internet: On**.
2. *(Optional)* Add Kaggle Secrets:
   - `HF_TOKEN` — faster Hugging Face model downloads.
   - `LLM_API_KEY` — fixed API key (auto-generated if omitted).
   - `CLOUDFLARE_TUNNEL_TOKEN` + set `LLM_TUNNEL_URL` — recommended to avoid occasional `429` rate limits on anonymous `trycloudflare.com` quick tunnels.
3. Paste [`kaggle_run.py`](kaggle_run.py) into a cell and run it.

The first run clones `https://github.com/Neerajkk13/loopt4.git` and compiles `loopt4_ext` for `sm_75` (~1–2 min).

**Skipping rebuilds across Kaggle sessions:** Save `/kaggle/working/loopt4` (including the compiled `loopt4_ext*.so`) as a Kaggle Dataset and attach it to your notebook. `kaggle_run.py` automatically detects and reuses `loopt4` or its `.so` from `/kaggle/working`, `/kaggle/input`, or `/tmp`. Set `LLM_LOOPT4_REBUILD=1` to force a fresh clone and rebuild.

## Local / Linux Server Setup

### Requirements
- 2× NVIDIA T4 (`sm_75`) with **GPU P2P enabled** (`torch.cuda.can_device_access_peer(0, 1) == True`)
- CUDA Toolkit (`nvcc`) + PyTorch with CUDA support
- Python packages: `torch`, `tokenizers`, `jinja2`, `safetensors`, `huggingface_hub`
- Native Inkling-2-Mini safetensors checkpoint (e.g. `thinkingmachines/Inkling-2-Mini`, `nokeepai/Inkling-2-Mini-Unbound`, or `nokeepai/Inkling-2-Mini-Prime`)

### Build & Run

```bash
git clone [https://github.com/Neerajkk13/loopt4.git](https://github.com/Neerajkk13/loopt4.git)
cd loopt4

# Compile sm_75 CUDA extension serially
MAX_JOBS=1 TORCH_CUDA_ARCH_LIST="7.5" python setup.py build_ext --inplace

# Launch OpenAI + Anthropic + Responses HTTP server
python -u serve/server.py \
  --model-dir /path/to/Inkling-2-Mini \
  --model-id nokeepai/Inkling-2-Mini-Unbound \
  --host 0.0.0.0 --port 8000 \
  --api-key my-secret-key \
  --max-len 262144 \
  --chunk-size 1024 \
  --dspark --draft-n 6 \
  --max-gen 16384 \
  --temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0.05 \
  --effort high
