"""Build data/control_items.csv: 43 pictures English speakers describe consistently.

Zhang (2013) sorted pictures into groups by how consistently people described them: at
least 90% of speakers used IN or ON, with a significant majority for one of them. These are
the pictures from her IN-IN group (Figure 2-2, 22 pictures) and ON-ON group (Figure 2-3, 35
pictures) that are not already in data/items.csv. They serve as a positive control: can a
model tell clear containment from clear support? Only the majority class is published, so
there are no response shares for them.

Object names come from the BowPed manual or Zhang's text where these give one ("manual",
"zhang"), otherwise from looking at the picture ("ours").

Usage:  python scripts/build_control_items.py
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ITEMS = ROOT / "data" / "items.csv"
OUT = ROOT / "data" / "control_items.csv"

# picture number: (figure, copula, ground, where the names come from, note)
IN = {
    2: ("the apple", "is", "the bowl", "ours", ""),
    14: ("the box", "is", "the bag", "zhang", ""),
    19: ("the apple", "is", "the ring", "manual", "Manual: a ring, not a plate or dish"),
    32: ("the fish", "is", "the bowl", "manual", "Manual also accepts 'water' as the ground"),
    54: ("the rabbit", "is", "the cage", "zhang", ""),
    60: ("the house", "is", "the fence", "ours", "Manual has the fence as the arrowed object, but the arrow points to the house"),
    67: ("the owl", "is", "the tree", "manual", ""),
    71: ("the dog", "is", "the doghouse", "ours", ""),
    80: ("the squirrel", "is", "the grass", "zhang", ""),
    84: ("the man", "is", "the picture", "ours", "Person drawn on a sheet with a curled corner; ground name uncertain"),
    89: ("the girls", "are", "the line", "zhang", ""),
    90: ("the planets", "are", "the solar system", "ours", "Ground name uncertain (could be 'orbit')"),
    95: ("the oasis", "is", "the desert", "ours", ""),
    117: ("the driver and passenger", "are", "the car", "ours", ""),
    120: ("the bookmark", "is", "the book", "zhang", ""),
    127: ("the house", "is", "the woods", "zhang", ""),
}
ON = {
    1: ("the cup", "is", "the table", "zhang", ""),
    3: ("the stamp", "is", "the envelope", "zhang", ""),
    5: ("the hat", "is", "the man's head", "ours", ""),
    7: ("the spider", "is", "the ceiling", "manual", "Zhang calls it a fly"),
    8: ("the book", "is", "the shelf", "ours", ""),
    9: ("the coat", "is", "the hook", "manual", "Figure name from the manual"),
    10: ("the ring", "is", "the finger", "zhang", ""),
    12: ("the butter", "is", "the knife", "manual", ""),
    17: ("the tree", "is", "the hill", "ours", "Same names as 65 (side vs. top of the hill)"),
    21: ("the shoe", "is", "the foot", "manual", ""),
    22: ("the papers", "are", "the spike", "zhang", ""),
    23: ("the hose", "is", "the tree stump", "manual", "Figure name from the manual"),
    29: ("the tablecloth", "is", "the table", "ours", ""),
    34: ("the man", "is", "the roof", "ours", ""),
    35: ("the bandage", "is", "the leg", "manual", "Ground name from the manual"),
    37: ("the clothes", "are", "the clothesline", "ours", ""),
    40: ("the cat", "is", "the mat", "ours", ""),
    41: ("the leaves", "are", "the branch", "ours", ""),
    44: ("the picture", "is", "the wall", "ours", ""),
    48: ("the raindrops", "are", "the window", "manual", ""),
    56: ("the flag", "is", "the flagpole", "manual", ""),
    57: ("the pendant", "is", "the necklace", "zhang", ""),
    61: ("the handle", "is", "the cupboard door", "manual", ""),
    65: ("the tree", "is", "the hill", "ours", "Same names as 17 (side vs. top of the hill)"),
    66: ("the strap", "is", "the bag", "zhang", ""),
    68: ("the writing", "is", "the shirt", "manual", "Figure name from the manual"),
    106: ("the freckles", "are", "the face", "zhang", ""),
}

FIELDS = ["item_id", "source", "picture_no", "image_path", "figure", "copula", "ground", "frame",
          "human_class", "names_from", "notes"]


def image_path(no):
    if no <= 71:
        return f"data/1992_Topological_relations_picture_series/M{no:02d}_Arrow.jpg"
    return f"data/stimuli/zhang2013/Z{no:03d}.png"


def main():
    with ITEMS.open(newline="", encoding="utf-8") as f:
        used = {r["image_path"] for r in csv.DictReader(f) if r["image_path"]}
    rows = []
    for human_class, pictures in [("IN", IN), ("ON", ON)]:
        for no, (figure, copula, ground, names_from, notes) in pictures.items():
            path = image_path(no)
            if path in used:
                raise SystemExit(f"Picture {no} is already in {ITEMS.name}")
            if not (ROOT / path).is_file():
                raise SystemExit(f"Image not found: {path}")
            rows.append(dict(
                item_id=f"c{no:03d}", source="BowPed1992" if no <= 71 else "Zhang2013", picture_no=no,
                image_path=path, figure=figure, copula=copula, ground=ground,
                frame=f"{figure[0].upper()}{figure[1:]} {copula} ___ {ground}.",
                human_class=human_class, names_from=names_from, notes=notes))
    with OUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} items ({len(IN)} IN, {len(ON)} ON) to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
