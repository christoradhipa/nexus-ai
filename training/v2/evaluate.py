"""Evaluate locked test cases; never called by the training loop."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
FILES = {
    "math": "math.jsonl",
    "logic": "logic.jsonl",
    "python": "python.jsonl",
    "indonesia": "indonesia.jsonl",
    "english": "english.jsonl",
    "honesty": "honesty.jsonl",
    "context": "context.jsonl",
}

def main():
    missing = [name for name in FILES.values() if not (ROOT / "evaluation" / name).exists()]
    if missing:
        raise SystemExit("Evaluation sets not ready: " + ", ".join(missing))
    total = 0
    for category, filename in FILES.items():
        rows = [json.loads(line) for line in (ROOT / "evaluation" / filename).read_text(encoding="utf-8").splitlines() if line.strip()]
        total += len(rows)
        print(f"{category}: {len(rows)} cases loaded; category-specific scoring rubric must be applied.")
    print(f"Loaded {total} locked evaluation cases. This script does not claim a pass score.")
    
if __name__ == "__main__":
    main()
