# NEXUS AI — pretraining from scratch

This pipeline initializes a new decoder-only Transformer with random weights. It does **not** load Qwen, Llama, Gemma, Claude, Gemini, or any pretrained checkpoint.

## Pipeline

1. Put legally usable plain-text training documents in `training/corpus/` (one or more `.txt` files).
2. Train a new SentencePiece BPE tokenizer.
3. Encode the corpus into token IDs.
4. Train the randomly initialized GPT-style Transformer with next-token prediction.
5. Evaluate on a held-out corpus and save checkpoints.

## Important

A small run only proves that the pipeline works; it will not produce Claude-level intelligence. General reasoning and coding ability require a very large, diverse, high-quality corpus, extensive compute, careful evaluation, and repeated training. Do not expect useful assistant quality from a tiny dataset.

Only use data you own, have permission to use, or that is appropriately licensed. Exclude personal data, secrets, and copyrighted material without permission. Keep validation and test data separate from training data.

## Install

Python 3.11+ is recommended. Install a PyTorch build matching your machine/GPU from the official PyTorch installation selector, then:

```bash
pip install -r requirements.txt
```

## Prepare corpus

Create `training/corpus/` and add UTF-8 `.txt` files. The first tokenizer run uses those files to build a fresh tokenizer:

```bash
python -m training.train_tokenizer
python -m training.encode_corpus
python -m training.train
```

Run commands from the repository root. Training defaults are intentionally small for a pipeline smoke test. Increase model size, sequence length, batch size, and training tokens only after confirming available GPU memory and throughput. For real pretraining, use dedicated multi-GPU compute.

## Model

The initial architecture is a GPT-style decoder-only Transformer initialized from random weights. It is a research prototype, not yet a competitive foundation model.
