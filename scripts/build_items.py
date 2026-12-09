"""Build data/items.csv: human in/on shares from the xlsx joined with hand annotations.

The human numbers are read straight from "in-on overlap.xlsx" (never retyped).
Figure/ground nouns and picture links come from data/item_annotations.csv.

Usage:  python scripts/build_items.py
"""

import csv
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
XLSX = ROOT / "in-on overlap.xlsx"
ANNOTATIONS = ROOT / "data" / "item_annotations.csv"
OUT = ROOT / "data" / "items.csv"

# Participants per item. 1/28 = 0.0357 is the smallest share in most rows;
# the cow item works out to 27 (20/27 = 0.7407).
DEFAULT_N = 28
N_OVERRIDES = {"The cow is on the farm.": 27}


def load_human():
    ws = openpyxl.load_workbook(XLSX, data_only=True).active
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h).strip() for h in rows[0]]
    assert header[:3] == ["pictures", "on", "in"], header
    return [(str(c).strip(), float(on), float(in_)) for c, on, in_ in rows[1:] if c]


def to_count(share, n):
    count = share * n
    if abs(count - round(count)) > 0.01:
        raise ValueError(f"share {share} is not a whole count out of {n}")
    return round(count)


def main():
    with ANNOTATIONS.open(newline="", encoding="utf-8") as f:
        annotations = {row["caption"]: row for row in csv.DictReader(f)}

    human = load_human()
    missing = [c for c, _, _ in human if c not in annotations]
    extra = set(annotations) - {c for c, _, _ in human}
    if missing or extra:
        raise SystemExit(f"Caption mismatch. Not annotated: {missing}. Not in xlsx: {sorted(extra)}")

    fields = [
        "item_id", "caption", "source", "picture_no", "image_path", "match_confidence",
        "figure", "copula", "ground", "frame",
        "n", "on_count", "in_count", "on_share", "in_share", "share_sum", "in_ratio", "notes",
    ]
    out_rows = []
    for i, (caption, on, in_) in enumerate(human, start=1):
        a = annotations[caption]
        n = N_OVERRIDES.get(caption, DEFAULT_N)
        on_count, in_count = to_count(on, n), to_count(in_, n)
        figure = a["figure"]
        frame = f"{figure[0].upper()}{figure[1:]} {a['copula']} ___ {a['ground']}."
        image = a["image_path"]
        if image and not (ROOT / image).is_file():
            raise SystemExit(f"Image not found for '{caption}': {image}")
        out_rows.append({
            "item_id": f"i{i:02d}",
            "caption": caption,
            "source": a["source"],
            "picture_no": a["picture_no"],
            "image_path": image,
            "match_confidence": a["match_confidence"],
            "figure": figure,
            "copula": a["copula"],
            "ground": a["ground"],
            "frame": frame,
            "n": n,
            "on_count": on_count,
            "in_count": in_count,
            "on_share": round(on, 4),
            "in_share": round(in_, 4),
            "share_sum": round(on + in_, 4),
            # Binary measure the models are compared against: in / (in + on).
            "in_ratio": round(in_count / (in_count + on_count), 4),
            "notes": a["notes"],
        })

    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Wrote {len(out_rows)} items to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
