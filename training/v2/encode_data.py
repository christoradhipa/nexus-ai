"""Encode train and validation only; the locked test split is never opened."""
import json
from pathlib import Path
import numpy as np
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent
processor = spm.SentencePieceProcessor(model_file=str(ROOT / "tokenizer" / "nexus-v2.model"))
for split in ("train", "validation"):
    source = ROOT / "data" / f"{split}.jsonl"
    if not source.exists():
        raise SystemExit(f"Missing {source}; run prepare_data first.")
    ids = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = f"User: {row['input']}\nAssistant: {row['output']}"
        ids.extend(processor.encode(text, out_type=int))
        ids.append(processor.eos_id())
    if len(ids) < 1024:
        raise SystemExit(f"{split} split contains only {len(ids)} tokens; need at least 1,024.")
    np.save(ROOT / "data" / f"{split}.npy", np.asarray(ids, dtype=np.uint32))
    print(f"{split}: {len(ids):,} tokens")
