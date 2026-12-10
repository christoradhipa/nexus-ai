"""Validate v2 JSONL and create deterministic, leakage-checked 90/5/5 splits."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source" / "examples.jsonl"
OUT = ROOT / "data"
CATEGORIES = {"id_general", "en_general", "programming", "math", "logic", "science"}
TARGET = {"id_general": .30, "en_general": .20, "programming": .20,
          "math": .15, "logic": .10, "science": .05}
NEAR_DUPLICATE_THRESHOLD = .92


def normalize(value):
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"[^\\w]+", " ", value, flags=re.UNICODE).strip()


def read_rows():
    if not SOURCE.exists():
        raise SystemExit(f"Missing source file: {SOURCE}")
    rows = []
    for line_no, line in enumerate(SOURCE.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSON on line {line_no}: {exc}")
        required = ("input", "output", "kategori", "sumber", "verifikasi")
        missing = [key for key in required if not isinstance(row.get(key), str) or not row[key].strip()]
        if missing:
            raise SystemExit(f"Line {line_no}: missing/empty fields: {', '.join(missing)}")
        if row["kategori"] not in CATEGORIES:
            raise SystemExit(f"Line {line_no}: unsupported kategori {row['kategori']!r}")
        if row["verifikasi"] not in {"manual", "otomatis"}:
            raise SystemExit(f"Line {line_no}: verifikasi must be manual or otomatis")
        if row["kategori"] in {"math", "programming"} and row["verifikasi"] != "otomatis":
            raise SystemExit(f"Line {line_no}: math/programming answers require otomatis verification")
        rows.append({key: row[key].strip() for key in required})
    if not rows:
        raise SystemExit("No reviewed examples yet. Add examples to training/v2/source/examples.jsonl.")
    return rows


def reject_duplicates(rows):
    seen = {}
    normalized = []
    for index, row in enumerate(rows, 1):
        key = normalize(row["input"]) + " => " + normalize(row["output"])
        if key in seen:
            raise SystemExit(f"Duplicate examples on rows {seen[key]} and {index}")
        for previous_index, previous in normalized:
            if SequenceMatcher(None, key, previous).ratio() >= NEAR_DUPLICATE_THRESHOLD:
                raise SystemExit(f"Near-duplicate examples on rows {previous_index} and {index}")
        seen[key] = index
        normalized.append((index, key))


def main():
    rows = read_rows()
    reject_duplicates(rows)
    counts = Counter(row["kategori"] for row in rows)
    total = len(rows)
    missing = CATEGORIES - set(counts)
    if missing:
        raise SystemExit("Missing categories: " + ", ".join(sorted(missing)))
    if total < 2000:
        raise SystemExit(f"Only {total} reviewed rows. Add a substantially larger dataset before tokenizer training.")
    # Enforce requested category mix with a 3 percentage-point tolerance.
    for category, target in TARGET.items():
        actual = counts[category] / total
        if abs(actual - target) > .03:
            raise SystemExit(f"Category {category}: {actual:.1%}; target {target:.0%} (tolerance ±3pp)")
    buckets = defaultdict(list)
    for row in rows:
        digest = hashlib.sha256((row["input"] + "\\0" + row["output"]).encode()).hexdigest()
        buckets[row["kategori"]].append((digest, row))
    splits = {"train": [], "validation": [], "test": []}
    for category, items in buckets.items():
        items.sort(key=lambda item: item[0])
        n = len(items)
        n_test = max(1, round(n * .05))
        n_val = max(1, round(n * .05))
        if n - n_test - n_val < 1:
            raise SystemExit(f"Not enough rows in category {category} to split.")
        splits["test"].extend(row for _, row in items[:n_test])
        splits["validation"].extend(row for _, row in items[n_test:n_test+n_val])
        splits["train"].extend(row for _, row in items[n_test+n_val:])
    OUT.mkdir(parents=True, exist_ok=True)
    for name, split_rows in splits.items():
        path = OUT / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\\n" for row in split_rows), encoding="utf-8")
        print(f"{name}: {len(split_rows)} rows -> {path}")
    print("Category counts:", dict(counts))
    print("Duplicate check: passed")


if __name__ == "__main__":
    main()
