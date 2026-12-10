# NEXUS AI

NEXUS AI is an independently developed language-model research project. It does not call Gemini, Claude, Qwen, or another hosted model for inference.

## Training approach
- A GPT-style decoder-only Transformer initialized with random weights.
- A SentencePiece BPE tokenizer trained on the NEXUS corpus.
- Next-token prediction pretraining.
- Separate validation data to monitor training.

This is genuine from-scratch pretraining, not fine-tuning. The current implementation is a small research prototype, not comparable to Claude or ChatGPT. Competitive general reasoning and coding require much larger high-quality datasets, substantial GPU compute, and extensive evaluation.

## GitHub-only workflow
- GitHub Actions can run the training workflow and save the resulting checkpoint as a workflow artifact.
- GitHub Pages hosts the static web preview in `docs/`.
- GitHub Pages cannot run a persistent Python/PyTorch API server. Therefore, the Pages chat preview currently explains that model inference is not yet connected; it does not pretend to generate answers from the trained checkpoint.
- No Render or other external inference hosting is configured.

## Train
The training workflow is in `.github/workflows/nexus-train.yml`. You can start it from the **Actions** tab using **NEXUS AI Training**. It trains the small starter configuration and uploads a checkpoint artifact.

For local development after installing requirements:

```bash
pip install -r requirements.txt
python -m training.train_tokenizer
python -m training.encode_corpus
python -m training.train
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Data and safety
Use only data you own, have permission to use, or that is properly licensed. Do not include private chats, credentials, or personal records without permission. Keep validation/test data separate.

## Current status
The tokenizer, Transformer, training pipeline, and GitHub Actions training workflow are committed. The starter training workflow has completed successfully before, but its checkpoint artifact is not automatically served by GitHub Pages. Browser-side inference is a separate implementation task.


## Training v2 (NEXUS-Nano-v0.1)

A separate v2 pipeline is being built under `training/v2/`. It requires reviewed JSONL examples with category, source, and verification metadata; performs duplicate checks and deterministic train/validation/test separation; trains BPE only on the train split; and saves step-numbered checkpoints with validation-loss early stopping.

The existing v1 corpus is not automatically imported because it lacks the required per-example provenance and verification metadata. The v2 workflow runs syntax checks now, but deliberately skips model training until a reviewed dataset is supplied. No v2 model or evaluation pass is claimed yet. See [training/v2/README.md](training/v2/README.md).
