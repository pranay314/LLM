# M.Tech LLM Course + Tiny GPT From Scratch

This project is a teaching implementation of a small decoder-only Transformer (GPT-style) using PyTorch.
It uses a character-level tokenizer to keep the pipeline transparent. It is **not** intended to reproduce a production LLM.

## Contents
- `model.py`: causal self-attention, multi-head attention, MLP, residuals, Transformer blocks, GPT model.
- `train.py`: training loop, batching, validation, checkpointing.
- `generate.py`: generate text from a checkpoint.
- `data.txt`: tiny starter corpus (replace/add your own text).
- `requirements.txt`: dependencies.
- `course.md`: M.Tech-level course plan, readings, exercises and milestones.

## Quick start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python train.py
python generate.py --prompt "The " --max_new_tokens 300
```

For a larger training corpus, put plain text in `data.txt`. Ensure the file has enough characters for the selected block size.
Run on CPU to begin; CUDA is used automatically when available.

## Defaults
- Character-level vocabulary
- Context length: 128 characters
- Embedding width: 128
- 4 attention heads
- 4 Transformer blocks
- Dropout: 0.1
- AdamW optimizer
- Cross-entropy next-character loss

## How the training targets are aligned
Given a sequence `s[0:T]`, input is `s[0:T-1]`, target is `s[1:T]`.
At every position, the model predicts the next character. Causal masking ensures the position cannot attend to future tokens.

## Educational limitations
- Character-level tokenization is simple but less efficient than BPE/SentencePiece.
- The corpus is tiny; results will not be coherent at scale.
- This implementation omits distributed training, mixed precision, sophisticated tokenizers, RLHF/DPO, retrieval, and production serving.
- The attention implementation is a clear baseline, not an optimized kernel.

## Suggested extensions
1. Replace character tokenizer with a BPE tokenizer.
2. Add sinusoidal or rotary position encodings.
3. Add mixed precision and gradient accumulation.
4. Track perplexity and generate validation samples.
5. Implement weight tying.
6. Add a checkpoint resume mechanism.
7. Implement KV caching for faster inference.
8. Add a tiny RAG pipeline and evaluate retrieval grounding.
