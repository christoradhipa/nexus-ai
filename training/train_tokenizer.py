from pathlib import Path
import sentencepiece as spm

ROOT = Path(__file__).resolve().parent
corpus = ROOT / "corpus"
files = sorted(corpus.glob("*.txt"))
if not files:
    raise SystemExit("Add UTF-8 .txt training documents to training/corpus/ first.")
ROOT.joinpath("tokenizer").mkdir(exist_ok=True)
spm.SentencePieceTrainer.train(
    input=",".join(str(p) for p in files),
    model_prefix=str(ROOT / "tokenizer" / "nexus"),
    vocab_size=512,
    hard_vocab_limit=False,
    model_type="bpe",
    character_coverage=0.9995,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3,
)
print("Tokenizer created under training/tokenizer/")
