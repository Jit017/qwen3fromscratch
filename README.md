# Qwen3 From Scratch

Build, train, and run a **Qwen3-style** decoder-only language model entirely in PyTorch—no `transformers` model classes, no pretrained weights. This repository is a hands-on educational project: one Jupyter notebook walks from tensor primitives through Grouped-Query Attention (GQA), RoPE, SwiGLU, the **Muon** optimizer, training on real text, and text generation.

**Repository:** [github.com/Jit017/qwen3fromscratch](https://github.com/Jit017/qwen3fromscratch)

---

## What You Will Learn

| Topic | What the notebook covers |
|-------|--------------------------|
| **Grouped-Query Attention (GQA)** | Fewer K/V heads than Q heads; `repeat_kv` to broadcast K/V |
| **QK-Norm** | RMSNorm on query and key per head (Qwen3-style stabilization) |
| **RoPE** | Rotary positional embeddings applied in attention |
| **SwiGLU FFN** | Gated feed-forward: `silu(gate) * up` → down projection |
| **Pre-norm + RMSNorm** | Residual blocks with RMSNorm (not LayerNorm) |
| **Weight tying** | Shared embedding and `lm_head` weights |
| **Muon optimizer** | Newton–Schulz orthogonalized updates for 2D weights + AdamW for the rest |
| **Training stack** | AMP, gradient accumulation, warmup LR, eval checkpoints |
| **Inference** | Top-k / top-p sampling, demo and interactive generation |

Optional **tensor exercises** (sections 4+) help you internalize `expand`, `reshape`, and `repeat_kv` before reading the full attention block.

---

## Model Overview

The default config trains a **~32M parameter** “small Qwen3-like” model suitable for Colab GPUs (e.g. Tesla T4).

| Hyperparameter | Default | Notes |
|----------------|---------|--------|
| `d_model` | 384 | Hidden size |
| `n_layers` | 6 | Transformer blocks |
| `n_heads` | 8 | Query heads |
| `n_kv_heads` | 4 | GQA: 2 query groups per KV head |
| `d_ff` | 1536 | SwiGLU intermediate size (4× `d_model`) |
| `max_seq_len` | 512 | Training sequence length |
| `vocab_size` | From tokenizer | SmolLM-135M tokenizer (~49k) |
| **Parameters** | ~32,150,976 | Printed at train start |

### Architecture diagram (high level)

```mermaid
flowchart TB
    subgraph input [Input]
        TOK[Token IDs]
    end
    subgraph embed [Embeddings]
        EMB[Token Embedding × sqrt d_model]
        DROP[Position Dropout]
    end
    subgraph blocks [× n_layers TransformerBlock]
        N1[RMSNorm]
        ATT[Qwen3Attention: QK-Norm + RoPE + GQA + SDPA]
        N2[RMSNorm]
        FFN[SwiGLU Feed-Forward]
    end
    subgraph head [Output]
        FN[RMSNorm]
        LM[lm_head tied to embedding]
    end
    TOK --> EMB --> DROP --> N1 --> ATT --> N2 --> FFN
    FFN --> blocks
    blocks --> FN --> LM
```

### Qwen3-style attention (simplified)

1. Linear projections: `q_proj`, `k_proj`, `v_proj` (K/V use `n_kv_heads`).
2. Reshape to `(batch, seq, heads, d_k)`.
3. **QK-Norm:** RMSNorm on Q and K per head.
4. **RoPE** on Q and K.
5. **GQA:** `repeat_kv` so K/V match `n_heads`.
6. **Causal** scaled dot-product attention (`F.scaled_dot_product_attention`).
7. Output projection `w_o`.

---

## Data

| Item | Source |
|------|--------|
| **Corpus** | [HuggingFaceTB/smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) — `cosmopedia-v2` split |
| **Tokenizer** | [HuggingFaceTB/SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M) |
| **Default scale** | 2,000 documents, up to 500,000 tokens |
| **Cache** | `data_cache/tokenized_data_{num_documents}_{max_tokens}.pkl` |

Tokenized data is cached locally so reruns skip download/tokenization.

---

## Training

### Default training settings

| Setting | Value |
|---------|--------|
| Optimizer | **Muon** on 2D weights (attention/FFN matrices); **AdamW** on embeddings, norms, etc. |
| `muon_lr` | 0.01 |
| `max_steps` | 2000 |
| `batch_size` | 24 |
| `gradient_accumulation_steps` | 4 (effective batch 96) |
| `use_amp` | `True` |
| `eval_every` | 500 steps |
| Checkpoints | `best_model.pt`, `final_model.pt` |

### Example results (Google Colab, Tesla T4)

After ~2,000 steps on the default data split:

| Metric | Value |
|--------|--------|
| Validation loss | ~1.11 |
| Validation accuracy | ~75% (next-token) |
| Validation perplexity | ~3.05 |
| Wall time | ~12–15 minutes (varies by GPU) |

This is a **small educational model**, not a production Qwen3 checkpoint. Generated text is coherent at the token level but not comparable to full-scale Qwen3.

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/Jit017/qwen3fromscratch.git
cd qwen3fromscratch
```

### 2. Create environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**GPU recommended.** CPU runs are possible but training will be very slow.

### 3. Run the notebook

```bash
jupyter notebook qwen3_from_scratch.ipynb
```

Or open the notebook in [Google Colab](https://colab.research.google.com/) (original metadata targets a T4 GPU).

**Suggested order:**

1. Run sections **1–4** (imports, config, `repeat_kv`, optional exercises).
2. Run **5–15** to define the model, data pipeline, and training loop.
3. Run **16** (`if __name__ == "__main__"`) to train and save checkpoints.
4. Run **17** to load `final_model.pt` and try `demo_inference()` or `interactive_inference()`.

### 4. Hugging Face login (first run only)

The dataset streams from Hugging Face. If required:

```bash
huggingface-cli login
```

---

## Notebook Structure

| Section | Title |
|---------|--------|
| 1 | Setup and Imports |
| 2 | Utility Functions (`set_seed`) |
| 3 | Model Configuration (`ModelConfig`) |
| 4 | Grouped-Query Attention Helper + optional tensor exercises |
| 5 | Muon Optimizer (Newton–Schulz) |
| 6 | Data Loading and Caching |
| 7 | Dataset Class (`TextTokenDataset`) |
| 8 | Rotary Position Embeddings (RoPE) |
| 9 | Grouped-Query Attention (`Qwen3Attention`) |
| 10 | SwiGLU Feed-Forward |
| 11 | Transformer Block |
| 12 | Complete Language Model (`MinimalLLM`) |
| 13 | Evaluation |
| 14 | Optimizer Setup (Muon + AdamW) |
| 15 | Training Loop |
| 16 | Main Training Script |
| 17 | Model Loading and Inference |

---

## Project Layout

```
qwen3fromscratch/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── qwen3_from_scratch.ipynb  # Full implementation + training + inference
├── .gitignore
├── data_cache/               # Created at runtime (tokenized pickle)
├── best_model.pt             # Created after training (best val loss)
└── final_model.pt            # Created after training (final checkpoint)
```

Large artifacts (`*.pt`, `data_cache/`) are gitignored; train locally or upload checkpoints yourself.

---

## Customization

Edit `ModelConfig` in the notebook (section 3):

```python
@dataclass
class ModelConfig:
    d_model: int = 384
    n_heads: int = 8
    n_layers: int = 6
    n_kv_heads: int = 4
    max_steps: int = 2000
    batch_size: int = 24
    max_tokens: int = 500000
    # ...
```

**Scale up (more VRAM):** increase `d_model`, `n_layers`, `max_steps`, or `max_tokens`.  
**Scale down:** reduce `num_documents`, `max_tokens`, or `max_steps` for faster experiments.

---

## Inference

After training, checkpoints include `model_state_dict` and `config`:

```python
model, config = load_trained_model("final_model.pt")
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM-135M")
text = generate_text(model, tokenizer, "The future of AI is", max_length=100, temperature=0.7, top_k=40, top_p=0.85)
```

The notebook also provides:

- `demo_inference()` — fixed prompt gallery  
- `interactive_inference()` — REPL-style prompts  

---

## Requirements

See [`requirements.txt`](requirements.txt). Core stack:

- Python 3.10+
- PyTorch 2.x (CUDA build recommended)
- `transformers`, `datasets`, `tqdm`, `numpy`

---

## Recommended Background Material

The notebook links to supplementary resources (videos, ChatGPT walkthroughs). Helpful external topics:

- [Muon optimizer intuition](https://youtu.be/FbYRZpBgFz4) — orthonormal updates  
- [RoPE explained](https://youtu.be/wiJ-OU-URYg) — rotary embeddings  
- [Qwen3 model family](https://github.com/QwenLM/Qwen3) — official architecture (for comparison only; this repo reimplements a *small* variant from scratch)

---

## Limitations

- **Not** official Qwen3 weights or training recipe; architecture is *inspired by* Qwen3 design choices (GQA, QK-Norm, SwiGLU, RMSNorm, no attention bias).
- Trained on a **subset** of SmolLM Cosmopedia for teaching, not full pretraining.
- Checkpoints are **not** included in git; you must train or supply your own `.pt` files.
- Inference quality reflects model size and data scale (~32M params).

---

## License

Educational use. Third-party data and tokenizer weights are subject to their respective Hugging Face model/dataset licenses ([SmolLM](https://huggingface.co/HuggingFaceTB/SmolLM-135M), [smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus)).

---

## Contributing

Issues and pull requests are welcome on [github.com/Jit017/qwen3fromscratch](https://github.com/Jit017/qwen3fromscratch). Please keep changes focused on clarity, correctness, and reproducibility for learners.

---

## Acknowledgments

Built as an end-to-end “from scratch” LLM tutorial: PyTorch primitives, modern attention/FFN blocks, Muon + AdamW training, and generation—all in one notebook.
