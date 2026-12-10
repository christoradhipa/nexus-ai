# Locked evaluation sets

Create separate JSONL files for math, logic, python, Indonesian, English, honesty, and context evaluation. Each row should include a stable id, prompt, expected answer or rubric, and verification notes.

These files are intentionally not consumed by the training pipeline. Author them independently from training examples. Do not tune the model on test questions or answers. Record a checksum before the first evaluation and keep the test set unchanged.
