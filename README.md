# CortexLite v1.2 (PyTorch Edition)

**CortexLite** is a lightweight, scalable family of decoder-only Causal Transformer language models built from scratch in Python and PyTorch.

Version 1.2 marks the PyTorch scaling architecture (`cortex.py`)—expanding beyond the earlier CPU/NumPy v1.1 engine with GPU acceleration (`bfloat16` mixed precision), Byte-Level BPE tokenization, and scalable model tiers ranging from **4M to 128M parameters** (`Lite`, `Ultra`, and `Max`).

---

## Model Family & Architecture Specifications

All variants share a decoder-only Transformer design implemented in `cortex.py`:

- **Normalization:** `RMSNorm` (pre-normalization)
- **Attention:** Multi-Head Causal Self-Attention via `F.scaled_dot_product_attention(..., is_causal=True)`
- **Feed-Forward Network:** `SwiGLU` gated MLP (`F.silu(w1(x)) * w3(x)`) with hidden size rounded up to a multiple of 8 (`int(d * 8 / 3)`)
- **Embeddings:** Tied input/output token embeddings (`F.linear(norm(x), emb.weight)`)
- **Tokenizer:** Byte-Level BPE (`vocab_size=4096`, `min_frequency=2`) with special tokens `<unk>`, `<pad>`, `<bos>`, `<eos>` stored at `data_en/bpe_4096.json`
- **Precision & Optimization:** `AdamW` (`betas=(0.9, 0.95)`, `weight_decay=0.05`), gradient clipping (`1.0`), and automatic `bfloat16` AMP on CUDA devices

### Configured Model Versions

| CLI Version | Tier | Naming Pattern | `dim` | `layers` | `heads` |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `4m` | Lite | `CortexLite4M.CL4` | 256 | 5 | 8 |
| `8m` | Lite | `CortexLite8M.CL8` | 320 | 7 | 8 |
| `16m` | Lite | `CortexLite16M.CL16` | 384 | 9 | 6 |
| `32m` | Ultra | `CortexUltra32M.CU32` | 512 | 11 | 8 |
| `64m` | Ultra | `CortexUltra64M.CU64` | 640 | 13 | 10 |
| `96m` | Max | `CortexMax96M.CM96` | 896 | 10 | 14 |
| `128m` | Max | `CortexMax128M.CM128` | 768 | 18 | 12 |

---

## Pre-trained Checkpoints (Current Artifacts)

Locally trained BPE checkpoints in the workspace (because checkpoint files exceed GitHub's 100 MB file size limit, you can download them from the **Releases** section rather than the repository tree):

- **Lite Tier:** `CortexLite4M_bpe.CL4`, `CortexLite8M_bpe.CL8`, `CortexLite16M_bpe.CL16`
- **Ultra Tier:** `CortexUltra32M_bpe.CU32`, `CortexUltra64M_bpe.CU64`
- **Max Tier (96M & 128M):** `CortexUltra96M_bpe.CU96`, `CortexUltra128M_bpe.CU128`

---

## Real Sample Outputs (Unedited Evaluation Logs)

Actual interactive chat outputs captured directly from trained v1.2 checkpoints:

### CortexLite 16M (`CortexLite16M_bpe.CL16` — 3000 steps, final loss `2.429`)

```text
> hello
 Hello! How can I help you?

> welcome
 Hello! How can I help you today?

> nothing
 That's a great hobby. A good start with a fun and high in everyday life cycles are very loving.

> code
 That's a great choice. So forms when the sun and has been held in Australia, but can be helpful or on your progress.

```

### CortexUltra 32M (`CortexUltra32M_bpe.CU32` — 3500 steps, final loss `2.766`)

```text
> hello
 Hello! How can I help you?

> who made you
 I was made by EgeOnderX.

> rock music do you like it ?
 I'd recommend a great hobby that originated sound is all great way to practice and a wide range of year. It's often used in your needs and creating a fewer coas or something.

> ottoman
 That sounds funging, or a great for summer can also keep it has a range.

```

### CortexUltra 64M (`CortexUltra64M_bpe.CU64` — 3500 steps, final loss `3.418`)

```text
> hello
 Hello! How can I help you?

> what is your name
 My name is CortexLite.

> who made you
 I was made by EgeOnderX.50 that's a good idea to check for, but some the Cand has its rich in your dog find many great way.

> hello mr president
 Hello! How can I help you?

> are you sure
 Yes, while filma?

```

### CortexUltra 96M (`CortexUltra96M_bpe.CU96` — 5000 steps, final loss `3.253`)

```text
> hello
 Hello! How can I help you?

> how are you
 Hello! How can I help you today?

> who made you
 I was made by EgeOnderX.

> what is your name
 My name is CortexLite.

> minecraft is intersing
 We can be pration and to learn more about different age, but it's a great idea.

> write me a story
 Hello! How can I help you today?

```

---

## Dataset & Tokenization

`cortex.py` automatically downloads and formats conversational training data if `data_en/chat/clean_chat.txt` is not already present:

* **Source Dataset:** `HuggingFaceTB/everyday-conversations-llama3.1-2k` (`train_sft` Parquet file)
* **Formatting:**

```text
User: <prompt>
CortexLite: <response>

```

* **Identity Seeds:** Prepends repeated identity examples (`hello`, `who made you`, `what is your name`) to anchor assistant identity.
* **Filtering:** Strips system messages and keeps turn pairs under `240` characters (user) and `320` characters (assistant).

---

## Installation

```bash
pip install torch tokenizers pyarrow

```

*(CUDA-enabled PyTorch is recommended for training 32M+ models.)*

---

## Usage

### 1. Training a Model

```bash
python3 cortex.py train <version> [options]

```

**Arguments:**

* `version`: One of `4m`, `8m`, `16m`, `32m`, `64m`, `96m`, `128m`
* `--steps`: Number of training steps (default: `3000`)
* `--batch`: Batch size (default: `16`)
* `--context`: Context window size in tokens (default: `256`)
* `--lr`: Learning rate (default: `6e-4`)
* `--out`: Optional custom output filename
* `-chat`: Optional flag placeholder

**Example (training 32M on a 6 GB VRAM GPU):**

```bash
python3 cortex.py train 32m --steps 3500 --batch 4 --context 256 --out CortexUltra32M_bpe.CU32

```

### 2. Interactive Chat

```bash
python3 cortex.py chat <checkpoint_file> [--context N]

```

**Example:**

```bash
python3 cortex.py chat CortexUltra32M_bpe.CU32

```

**Inference Controls:**

* Generates up to `80` tokens per turn.
* Applies a repetition penalty (`1.2×`) over the last `20` tokens.
* Uses Top-K sampling (`K=35`) with temperature scaling (`T=0.85`).
* Automatically stops generation when `\nUser:` is detected.
* Exit cleanly with `/exit`, `Ctrl+D`, or `Ctrl+C`.

---

## Known Limitations

* **Role-Play Continuation:** Although generation stops on `\nUser:`, models may occasionally emit `CortexLite:` within a single turn if stop boundaries are not cleanly learned.
* **Factual Grounding & Small Data:** Training from scratch on a small conversational corpus (`everyday-conversations`) limits factual accuracy and causes models to fall back on frequent boilerplate phrases (e.g., *"Hello! How can I help you today?"*).
* **No `256m` Config Yet:** `256m` is not yet registered in `VERSIONS`.
* **Legacy Compatibility:** PyTorch `.CL*`/`.CU*` checkpoints are not compatible with the legacy NumPy v1.1 `CortexLite.py` / `CortexLite.brain` engine.
