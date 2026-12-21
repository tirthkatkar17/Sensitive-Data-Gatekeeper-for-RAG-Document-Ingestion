"""Generate the Week 1 synthetic evaluation corpus (55 labeled documents)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from gatekeeper.eval.synthetic_gen import generate_synthetic_dataset


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "synthetic"
    records = generate_synthetic_dataset(out_dir, seed=42)

    cat_counts: Counter[str] = Counter()
    lookalike_counts: Counter[str] = Counter()
    for rec in records:
        for sp in rec.spans:
            cat_counts[sp.category] += 1
        for lk in rec.benign_lookalikes:
            lookalike_counts[lk.lookalike_for] += 1

    print(f"Generated {len(records)} synthetic documents in {out_dir}")
    print("\nPlanted sensitive spans by category:")
    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat:<18} {count}")
    print("\nBenign look-alike spans by target category:")
    for cat, count in sorted(lookalike_counts.items()):
        print(f"  {cat:<18} {count}")


if __name__ == "__main__":
    main()
