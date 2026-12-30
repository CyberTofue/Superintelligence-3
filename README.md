<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo.svg?v=3" />
    <img src="assets/logo.svg?v=3" alt="Superintelligence" width="84" />
  </picture>
</p>

<h1 align="center">Superintelligence 3</h1>

<p align="center">
  471.9M SOTA frontier reasoning language model.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python" />
  <img src="https://img.shields.io/badge/pytorch-2.4%2B-ee4c2c" alt="PyTorch" />
  <img src="https://img.shields.io/badge/params-471.9M-d97706" alt="Params" />
  <img src="https://img.shields.io/badge/tokens-500B-7c3aed" alt="Tokens" />
  <img src="https://img.shields.io/badge/context-16K-0284c7" alt="Context" />
  <img src="https://img.shields.io/badge/license-Apache--2.0-65a30d" alt="License" />
</p>

<p align="center">
  Superintelligence 3 is the third model in the Superintelligence ecosystem, with each model designed to reach the reasoning frontier for its size.
</p>

## Architecture

- 471.9M inference parameter (482.7M with pretraining MTP head; 316.3M non-embedding parameters) deep-and-thin decoder-only transformer (28 layers, d_model 1024, 16Q/4KV 4:1 GQA, Qwen3 151,936 vocab with native `<think>` / `<tool_call>` / `<tool_response>` tokens, 16,384 context)
- Block Attention Residuals (Block AttnRes across 7 depth blocks) replacing fixed residual addition with learned depth-wise softmax attention
- Sandwich RMSNorm (pre- and post-sublayer), SwiGLU (d_ff 2816), and tied embeddings
- Dual-base shared RoPE (theta 10k local / 1M global)
- Grouped-query attention with QK normalization, Value Residual connections, and head-specific Gated Attention
- Hybrid sliding-window (1024) and global attention (every 4th layer, including final layer) with fused intra-document FlexAttention masking
- DeepSeek-V3 style Multi-Token Prediction (MTP) auxiliary head during pretraining (discarded at inference for zero overhead)
- Activation checkpointing (`use_reentrant=False`) and chunked LM-head cross-entropy for memory-efficient 16K context training
- Native KV-cache support for fast generation and RL rollouts
- Final logit soft-capping (30.0)
- NorMuon (neuron-wise normalized) with Polar Switch (PS2-55) orthogonalization and Cautious Weight Decay + fused AdamW, `1-sqrt` WSD schedule (15% cooldown), and native single-GPU and multi-GPU DDP (`torchrun`) support across all 4 stages (`pretrain`, `sft`, `opd`, and `grpo`)

## Training Pipeline

1. **Pretraining**: 500B tokens (`1,048,576` tokens/step) at `16K` context across a 70/30 two-phase curriculum of general, educational (full 1.3T FineWeb-Edu), math, code, and reasoning data with MTP lookahead loss, local `data/` caching, intra-document attention and boundary loss masking, background prefetching, DDP scaling, and instant resume.
2. **Supervised Fine-Tuning**: Adaptive Thinking + multi-source effort-bucketed CoT, multi-turn chat, strict output-constraint/JSON hygiene, and native tool-calling distillation (OpenMathInstruct-2, MetaMathQA, GSM8K, Hendrycks MATH, OpenMathReasoning, OpenCodeReasoning, Llama-Nemotron Science, SciQ, AI2 ARC, Llama-Nemotron Chat, SmolTalk2, Hermes Reasoning Tool Use, SmolAgents Tool Traces, and APIGen Function Calling) supporting native `<think>...</think>` reasoning effort levels (`none`, `low`, `medium`, `high`), empty `<think></think>` direct responses on simple chat, bidirectional multi-turn topic switches, and Hermes/Qwen3-style `<tool_call>` / `<tool_response>` function calling with length-sorted microbatching with token-level step loss normalization, zero weight decay, assistant-only target loss masking, strictly disjoint held-out validation checkpointing, and live greedy benchmark evals.
3. **On-Policy Teacher Distillation**: enabled by default with Apache-2.0 teacher `Qwen/Qwen3-8B` (`opd_teacher_model` in `config.py`; set to `None` on low-VRAM GPUs). Because student and teacher share the exact `Qwen3` tokenizer (`151,936` vocab), `opd.py` runs **multi-GPU DDP dense token-level reverse-KL distillation** normalized across active reasoning and tool-calling tokens (with automatic character-span token projection if a different teacher family is chosen).
4. **Reasoning RL**: budget-aware SAPO (Soft Adaptive Policy Optimization) + CISPO + Dr. GRPO + DAPO (smooth asymmetric temperature-gated trust regions, DAPO token-level normalized loss, DAPO overlong truncation filtering, strict accuracy-only dynamic sampling, parallel multi-prompt KV-cached rollouts, effort-budget rewards, verifiable math + strict JSON tool-call rewards, strictly disjoint train-tail GSM8K/MATH/ARC/Tool + WikiText-103 validation keeping official `test` splits untouched).

## Reasoning Effort Levels

Control reasoning depth at inference time via the system prompt:

- `Reasoning effort: none` (direct final answer with empty `<think></think>`)
- `Reasoning effort: low` (concise reasoning)
- `Reasoning effort: medium` (balanced step-by-step reasoning)
- `Reasoning effort: high` (deep multi-step reasoning up to 16K context)

## Tool Calling & OpenAI Responses API

Superintelligence 3 supports native function calling and the **OpenAI Responses API (`/v1/responses`)** as well as Chat Completions (`/v1/chat/completions`) using the Hermes/Qwen3 `<tool_call>` and `<tool_response>` XML/JSON convention and `<think>...</think>` reasoning blocks.

Serve via vLLM with full `/v1/responses` reasoning + tool-calling support:

```bash
vllm serve <exported-model-dir> \
  --trust-remote-code \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

## Project Structure

| File | Purpose |
|---|---|
| `main.py` | Entry point, DDP setup, and automatic stage orchestration |
| `config.py` | Model, MTP, optimizer, effort-budget, and training configuration |
| `tokenizer.py` | Qwen3 151K tokenizer + unified ChatML Responses/Chat-Completions template loader |
| `data.py` | Streaming data mixture, local caching, prefetching, and validation loader |
| `model.py` | Transformer architecture with Block AttnRes, MTP, FlexAttention, and KV cache |
| `train.py` | Single-GPU / DDP pretraining, NorMuon Polar Switch + CWD, `1-sqrt` WSD, eval, and sampling |
| `sft.py` | Single-GPU / DDP Adaptive Thinking effort-bucketed CoT, chat, and tool-calling SFT |
| `opd.py` | Single-GPU / DDP Reverse-KL on-policy distillation (1:1 & span-projected token-level + sequence fallback) |
| `grpo.py` | Single-GPU / DDP budget-aware SAPO + CISPO + Dr. GRPO + DAPO math and tool-calling RL |
| `checkpoints.py` | Checkpoint saving, loading, and stage tracking |
| `export.py` | Hugging Face export (automatically strips pretraining-only MTP head) |

## Quickstart

Clone the repository:

```bash
git clone https://github.com/CyberTofue/Superintelligence-3.git
cd Superintelligence-3
```

Install dependencies (use a CUDA-enabled PyTorch build for GPU training):

```bash
python -m pip install torch datasets transformers safetensors
```

Optional: set `HF_TOKEN` for higher Hugging Face Hub rate limits and faster dataset downloads.

Run on a single GPU:

```bash
python main.py
```

Or run on an 8-GPU node with DDP:

```bash
torchrun --nproc_per_node=8 main.py
```

All downloaded datasets, stream caches, manifests, and tokenizer files are stored under `data/` and reused across runs.

## Export

```bash
python export.py
```

Exports the latest completed checkpoint in Hugging Face format, ready for inference and `trust_remote_code` loading.

## Configuration

All tuning parameters live in `config.py`. Paths are relative for portability across machines.

## Dataset Licenses

This repository and training code are released under **Apache-2.0**. Training scripts stream public third-party datasets with their own upstream licenses (for example, `allenai/sciq` is CC-BY-NC-3.0); users training for commercial applications should review upstream dataset terms.
