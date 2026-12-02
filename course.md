# M.Tech-Level Course: Large Language Models & Transformer Engineering

## Course outcome
By the end, implement, train, evaluate, fine-tune, and deploy a small GPT; understand the mathematical foundations; and build a retrieval-augmented application.

**Suggested duration:** 12 weeks, 8–12 hours/week. Adjust pace to semester schedule.
**Prerequisites:** Python, basic linear algebra, calculus, probability, and ML fundamentals. Review these as needed.

## Weekly structure
Each week: (1) lecture/theory, (2) notebook implementation, (3) reading, (4) mini assessment, (5) project milestone.

### Week 0 — Prerequisite diagnostic and environment
- Python: functions, classes, modules, virtual environments.
- NumPy, plotting, tensor shapes.
- Linear algebra: matrix multiplication, transpose, dot products, norms.
- Probability: conditional probability, log probabilities.
- PyTorch: tensors, device, autograd.
**Lab:** tensor shape exercises and gradient check.
**Checkpoint:** explain a forward pass and a gradient.

### Week 1 — Neural networks and optimization
- MLP, activations, loss, SGD, Adam/AdamW.
- Backpropagation chain rule; overfitting; train/validation split.
- Gradient clipping and learning-rate schedules.
**Lab:** implement a two-layer classifier; compare optimizers.
**Assessment:** derive gradient intuition for cross-entropy + softmax.

### Week 2 — Language modeling and tokenization
- Language modeling; Markov models; chain rule.
- Character vs word vs subword tokenization.
- Vocabulary, unknown tokens, token IDs.
- Next-token training; teacher forcing; shifted targets.
**Lab:** character tokenizer and data batching.
**Milestone:** produce input/target pairs and verify one-token shift.

### Week 3 — Attention mathematics
- Query, Key, Value; scaled dot-product attention.
- Softmax stability; masking; tensor dimensions.
- Causal vs bidirectional attention.
**Lab:** implement single-head causal attention in pure PyTorch.
**Assessment:** calculate a tiny attention matrix by hand.

### Week 4 — Multi-head attention
- Head dimensions; projections; concatenation and output projection.
- Residual connections; LayerNorm; dropout.
- Pre-LN vs Post-LN at a conceptual level.
**Lab:** multi-head attention, shape assertions, causal-mask tests.
**Milestone:** unit test that future tokens cannot influence earlier logits.

### Week 5 — Transformer decoder and GPT
- Transformer block composition.
- Positional representations: learned, sinusoidal; overview of RoPE.
- Weight tying; parameter counts.
**Lab:** assemble a decoder-only GPT; estimate parameters and memory.
**Milestone:** model forward pass and loss computation.

### Week 6 — Training a small GPT
- Batches, context windows, cross-entropy, NLL.
- Validation loss, perplexity; checkpointing.
- Under/overfitting; data leakage and split hygiene.
**Lab:** train on a corpus; plot train/validation loss; generate samples.
**Milestone:** reproducible training run.

### Week 7 — Generation and inference
- Greedy decoding, sampling, temperature.
- Top-k and top-p sampling; stopping criteria.
- Context limits; inference costs.
- KV cache concept and why it helps.
**Lab:** compare decoding methods; add top-k sampling.
**Milestone:** generation CLI and qualitative evaluation.

### Week 8 — Scaling and efficient training
- Scaling intuition; compute, data, parameters.
- GPU basics; mixed precision; gradient accumulation.
- Memory costs; attention complexity O(T^2).
- Overview of FlashAttention (conceptual).
**Lab:** benchmark batch/context sizes; profile memory and throughput.
**Assessment:** make a cost/memory estimate.

### Week 9 — Data, evaluation and safety
- Data quality, deduplication, contamination, privacy.
- Evaluation: held-out loss, perplexity, task metrics, human review.
- Hallucinations, bias, robustness and limitations.
**Lab:** evaluation protocol and error analysis report.
**Milestone:** model card with data, scope, limitations.

### Week 10 — Fine-tuning
- Supervised fine-tuning (SFT) and instruction formatting.
- Full fine-tuning vs adapters; LoRA intuition.
- Data formats, masking labels, evaluation before/after.
**Lab:** fine-tune an appropriately sized pretrained model using a framework; use a small dataset and document model/data licensing.
**Milestone:** compare base vs tuned model.

### Week 11 — RAG and application architecture
- Embeddings, chunking, retrieval, vector similarity.
- RAG pipeline; citations; grounding and failure modes.
- Prompt design, structured outputs, tool calling (conceptual).
**Lab:** build a small document QA system and evaluate citation faithfulness.
**Milestone:** local or hosted demo with evaluation set.

### Week 12 — Deployment and capstone
- API basics; batching; latency/throughput; observability.
- Prompt injection and untrusted retrieved content.
- Responsible deployment and privacy.
**Capstone:** build a GPT/RAG app, document, test, and demo.

## Core readings (choose portions, not cover-to-cover)
1. *Attention Is All You Need* (Vaswani et al., 2017): Transformer architecture.
2. *Language Models are Few-Shot Learners* (Brown et al., 2020): GPT-3 context and scaling.
3. *Improving Language Understanding by Generative Pre-Training* (Radford et al., 2018): GPT-style pretraining.
4. *The Illustrated Transformer* (Jay Alammar): visual intuition.
5. *Neural Networks and Deep Learning* (Michael Nielsen): backprop foundations.
6. PyTorch documentation: tensors, autograd, nn.Module, optimizers.
7. *LoRA: Low-Rank Adaptation of Large Language Models* (Hu et al., 2021).
8. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (Lewis et al., 2020).

## Weekly study template (8–12 hours)
- 3 hours theory/reading.
- 3 hours implementation.
- 1 hour debugging and shape tracing.
- 1 hour exercises.
- 1–4 hours project/evaluation.

## Assessments
- 10% mathematics and tensor-shape quizzes.
- 20% implementation labs.
- 20% experiments and reports.
- 50% capstone (working code, evaluation, report, demo).

## Capstone rubric
- Correct architecture and code quality: 20%.
- Reproducible training/evaluation: 20%.
- Experiment design and analysis: 20%.
- Application usefulness and testing: 20%.
- Documentation, safety and limitations: 20%.

## Project progression
1. Character-level GPT on small text.
2. Tokenizer upgrade (BPE).
3. Add top-k/top-p and perplexity.
4. Experiment with context length, layers, heads and embedding dimension.
5. Fine-tune a small open model with LoRA.
6. Build RAG with an evaluation set.
7. Deploy a demo and write a model card.

## Questions for self-testing
- Why does causal masking matter?
- Why divide attention logits by sqrt(d_k)?
- Why is cross-entropy a suitable next-token objective?
- What are logits and how do they differ from probabilities?
- Why use residual connections?
- What is perplexity and what can it not tell us?
- Why does self-attention scale quadratically with sequence length?
- What does weight tying change?
- How do train/validation splits prevent misleading evaluation?
- What are RAG's failure modes?
