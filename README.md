# NEXUS AI

NEXUS AI is being developed as an independently pretrained language model. It will not call Gemini, Claude, Qwen, or another hosted model for inference.

## Training approach
- A GPT-style decoder-only Transformer initialized with random weights.
- A new SentencePiece BPE tokenizer trained on the NEXUS corpus.
- Next-token prediction pretraining on licensed, curated text.
- Separate validation and evaluation data for measuring progress.

This is genuine from-scratch pretraining, not fine-tuning. The current implementation is a small research prototype. It is not yet comparable to Claude: competitive general reasoning and coding require enormous high-quality datasets, substantial GPU compute, and extensive evaluation.

## Training pipeline
See [training/README.md](training/README.md). Add approved UTF-8 text files to `training/corpus/`, then run:

```bash
pip install -r requirements.txt
python -m training.train_tokenizer
python -m training.encode_corpus
python -m training.train
```

The first training configuration is deliberately small and intended to validate the pipeline, not create a production assistant. A GPU is strongly recommended; serious pretraining needs dedicated GPU infrastructure.

## Run the NEXUS model server

After training creates `training/checkpoints/nexus-latest.pt`:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`. The API returns a clear not-trained response until a checkpoint and tokenizer exist.

## Data and safety
Use only data you own, have permission to use, or that is properly licensed. Do not include private chats, credentials, personal records, or copyrighted material without permission. Keep validation/test data separate.

## Current status
The from-scratch Transformer, tokenizer training, corpus encoding, and training loop are committed. No model has been trained yet; training data and GPU compute are still needed.
