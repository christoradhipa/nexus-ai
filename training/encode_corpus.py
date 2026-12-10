from pathlib import Path
import numpy as np
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent
processor = spm.SentencePieceProcessor(model_file=str(ROOT / "tokenizer" / "nexus.model"))
files = sorted((ROOT / "corpus").glob("*.txt"))
if not files:
    raise SystemExit("No corpus .txt files found.")
ids = []
for path in files:
    text = path.read_text(encoding="utf-8")
    ids.extend(processor.encode(text, out_type=int))
if len(ids) < 256:
    raise SystemExit(f"Corpus terlalu kecil ({len(ids)} token). Tambahkan minimal 256 token untuk eksperimen awal.")
out = ROOT / "data"
out.mkdir(exist_ok=True)
np.save(out / "train.npy", np.asarray(ids, dtype=np.uint32))
print(f"Saved {len(ids):,} tokens to training/data/train.npy")
