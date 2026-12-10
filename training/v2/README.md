# NEXUS AI Training v2 — NEXUS-Nano-v0.1

This is the v2 pipeline specification. It does not claim that a model trained with v2 exists or has passed evaluation.

## Data layout

- Add reviewed JSONL examples to `training/v2/source/examples.jsonl`.
- Each row must contain `input`, `output`, `kategori`, `sumber`, and `verifikasi`.
- Allowed categories: `id_general`, `en_general`, `programming`, `math`, `logic`, `science`.
- `verifikasi` must be `manual` or `otomatis`.
- Only owned, permissioned, or clearly licensed data is allowed. Do not use third-party model outputs.
- Math and code examples must have verifiable answers. Unknown answers are rejected by policy.

Run `python -m training.v2.prepare_data`. It normalizes text, rejects exact and near duplicates, checks required metadata and category distribution, then creates deterministic train/validation/test splits (90/5/5). The test split is immutable during training and must not be used for model selection.

## Training

Run:

```bash
python -m training.v2.train_tokenizer
python -m training.v2.encode_data
python -m training.v2.train
```

SentencePiece BPE is trained only on the train split. Vocabulary target is 8,000–16,000. The run fails rather than silently reducing the target if the corpus cannot support it.

The decoder-only Transformer starts from random weights and learns next-token prediction over serialized input/output examples. Checkpoints are named `nexus-nano-v0.1-step-XXXX.pt`. Training stops after three consecutive evaluation intervals with rising validation loss.

## Evaluation

The locked evaluation JSONL files live under `training/v2/evaluation/`. They are not read by data preparation, tokenizer training, encoding, or model training. Populate them with independently authored questions and verified expected answers before evaluation. Evaluation results must be recorded; no performance is claimed until the evaluator runs.

## Current limitation

The existing v1 text corpus has no per-example source/verification metadata and is not automatically imported into v2. The v2 pipeline intentionally refuses to train until a sufficiently large, reviewed dataset is supplied.
