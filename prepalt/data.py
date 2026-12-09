"""Items, candidate prepositions, prompts and images."""

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ITEMS_CSV = ROOT / "data" / "items.csv"
DESCRIPTIONS_CSV = ROOT / "data" / "descriptions.csv"

# Every candidate is scored; the analysis derives the closed {in, on} set from these.
CANDIDATES = ["in", "on", "inside", "at", "through", "from", "around", "over", "under", "near"]

CONDITIONS = {
    # name: (needs_image, uses_description)
    "text": (False, False),             # nouns only
    "description": (False, True),       # preposition-free description, then the blank
    "image": (True, False),             # the item's own picture
    "blank_image": (True, False),       # control: plain white picture of the same size
    "mismatched_image": (True, False),  # control: another item's picture
}


@dataclass
class Item:
    item_id: str
    figure: str
    copula: str
    ground: str
    frame: str
    image_path: str
    in_ratio: float

    def sentence(self, prep: str) -> str:
        return self.frame.replace("___", prep)

    def question(self) -> str:
        return f"Where {self.copula} {self.figure}?"

    @property
    def has_image(self) -> bool:
        return bool(self.image_path)


def load_items(path: Path = ITEMS_CSV) -> list[Item]:
    with path.open(newline="", encoding="utf-8") as f:
        return [
            Item(
                item_id=r["item_id"],
                figure=r["figure"],
                copula=r["copula"],
                ground=r["ground"],
                frame=r["frame"],
                image_path=r["image_path"],
                in_ratio=float(r["in_ratio"]),
            )
            for r in csv.DictReader(f)
        ]


def load_descriptions(path: Path = DESCRIPTIONS_CSV) -> dict[str, list[tuple[str, str]]]:
    """item_id -> [(desc_id, text), ...]. Expected columns: item_id, desc_id, description."""
    if not path.is_file():
        return {}
    out: dict[str, list[tuple[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["item_id"], []).append((r["desc_id"], r["description"].strip()))
    return out


def load_image(rel_path: str) -> Image.Image:
    """Open a stimulus as RGB, flattening any transparency onto white."""
    img = Image.open(ROOT / rel_path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return img.convert("RGB")


def blank_like(img: Image.Image) -> Image.Image:
    return Image.new("RGB", img.size, (255, 255, 255))


def mismatch_map(items: list[Item], seed: int = 0) -> dict[str, str]:
    """Fixed derangement among pictured items: item_id -> item_id whose picture it gets."""
    ids = [it.item_id for it in items if it.has_image]
    rng = random.Random(seed)
    while True:
        shuffled = ids[:]
        rng.shuffle(shuffled)
        if all(a != b for a, b in zip(ids, shuffled)):
            return dict(zip(ids, shuffled))


def condition_image(item: Item, condition: str, by_id: dict[str, Item], mismatch: dict[str, str]):
    """The picture shown in a condition, or None for text-only conditions."""
    if not CONDITIONS[condition][0]:
        return None
    own = load_image(item.image_path)
    if condition == "image":
        return own
    if condition == "blank_image":
        return blank_like(own)
    if condition == "mismatched_image":
        return load_image(by_id[mismatch[item.item_id]].image_path)
    raise ValueError(condition)
