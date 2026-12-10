"""Train SentencePiece BPE using only the prepared training split."""
import json
from pathlib import Path
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data" / "train.jsonl"
OUT = ROOT / "tokenizer"
if not TRAIN.exists():
    raise SystemExit("Run python -m training.v2.prepare_data first.")
rows = [json.loads(line) for line in TRAIN.read_text(encoding="utf-8").splitlines() if line.strip()]
if len(rows) < 1000:
    raise SystemExit(f"Only {len(rows)} training rows; at least 1,000 are required for v2 tokenizer training.")
OUT.mkdir(parents=True, exist_ok=True)
corpus = OUT / "train-only.txt"
with corpus.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write("User: " + row["input"].replace("\n", " ") + "\n")
        handle.write("Assistant: " + row["output"].replace("\n", " ") + "\n")
spm.SentencePieceTrainer.train(
    input=str(corpus),
    model_prefix=str(OUT / "nexus-v2"),
    vocab_size=8000,
    hard_vocab_limit=False,
    model_type="bpe",
    character_coverage=0.9995,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3,
)
processor = spm.SentencePieceProcessor(model_file=str(OUT / "nexus-v2.model"))
actual = processor.get_piece_size()
if not 8000 <= actual <= 16000:
    raise SystemExit(f"Tokenizer vocabulary {actual} is outside the required 8,000–16,000 range.")
print(f"Tokenizer trained on train split only: {actual} pieces")
