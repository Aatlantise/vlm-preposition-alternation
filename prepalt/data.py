"""Items, candidate prepositions, prompts and images."""

import csv
import random
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ITEMS_CSV = ROOT / "data" / "items.csv"
CONTROL_CSV = ROOT / "data" / "control_items.csv"
# overlap: the 46 pictures where people used both in and on. control: 43 clear-cut pictures.
ITEM_SETS = {"overlap": ITEMS_CSV, "control": CONTROL_CSV}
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
    # The same sentence for every item ("The object the arrow points to is ___ the other
    # object."), so only the picture can tell items apart. There is no mismatched version:
    # with constant text it would be the nounfree_image scores in another order.
    "nounfree_image": (True, False),
    "nounfree_blank": (True, False),    # control: the model's default with nothing to see
}
NOUNFREE = ("nounfree_image", "nounfree_blank")


@dataclass
class Item:
    item_id: str
    figure: str
    copula: str
    ground: str
    frame: str
    image_path: str
    in_ratio: float  # human in / (in + on); NaN for the control items (only a majority class)
    question_override: str = ""  # replaces both questions below (used by the arrow check)

    def sentence(self, prep: str) -> str:
        return self.frame.replace("___", prep)

    def question(self) -> str:
        """Chat prompt for the blank-filling test (the sentence answers it)."""
        return self.question_override or f"Where {self.copula} {self.figure}?"

    def production_question(self) -> str:
        """Free-production prompt. Names both objects, as participants had both names
        printed under each picture (Zhang 2013, sec. 2.2.2)."""
        return self.question_override or f"Where {self.copula} {self.figure} in relation to {self.ground}?"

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
                in_ratio=float(r.get("in_ratio") or "nan"),
            )
            for r in csv.DictReader(f)
        ]


def condition_item(item: Item, condition: str) -> Item:
    """The item as worded in a condition: unchanged, or with both nouns removed."""
    if condition not in NOUNFREE:
        return item
    figure, ground = "the object the arrow points to", "the other object"
    return replace(item, figure=figure, copula="is", ground=ground,
                   frame=f"{figure[0].upper()}{figure[1:]} is ___ {ground}.")


def load_descriptions(path: Path = DESCRIPTIONS_CSV) -> dict[str, list[tuple[str, str]]]:
    """item_id -> [(desc_id, text), ...]. Expected columns: item_id, desc_id, description."""
    if not path.is_file():
        return {}
    out: dict[str, list[tuple[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["item_id"], []).append((r["desc_id"], r["description"].strip()))
    return out


# Where Zhang's drawings have their picture number printed (left, top, right, bottom), checked
# by eye. Models sometimes answer that the arrow points to "the number 131", so load_image
# paints these boxes white; the files themselves are unchanged. 109 (not used) has its number
# on a blue background and is left as it is.
PRINTED_NUMBERS = {
    72: (247, 270, 284, 295), 73: (204, 292, 241, 317), 74: (35, 297, 74, 322), 75: (98, 206, 136, 231),
    76: (219, 235, 257, 260), 77: (200, 233, 239, 258), 78: (243, 222, 281, 247), 79: (195, 295, 233, 320),
    80: (191, 247, 229, 272), 83: (22, 261, 59, 286), 84: (111, 245, 136, 261), 85: (161, 255, 199, 280),
    86: (212, 306, 250, 331), 87: (210, 288, 249, 313), 88: (215, 337, 253, 362), 89: (100, 249, 121, 264),
    90: (197, 256, 235, 281), 91: (146, 177, 181, 202), 93: (141, 259, 178, 284), 95: (21, 352, 59, 377),
    97: (207, 224, 246, 249), 98: (105, 209, 143, 234), 99: (207, 425, 245, 450), 100: (230, 225, 285, 250),
    101: (254, 289, 306, 314), 104: (124, 290, 180, 315), 105: (209, 312, 264, 337),
    106: (95, 285, 150, 310), 107: (224, 366, 280, 391), 108: (98, 329, 153, 354), 110: (63, 178, 111, 200),
    116: (221, 352, 270, 375), 117: (122, 250, 152, 264), 119: (209, 362, 264, 387),
    120: (158, 330, 213, 355), 121: (119, 318, 171, 342), 122: (178, 359, 232, 383),
    123: (31, 385, 85, 410), 124: (186, 342, 242, 366), 126: (235, 296, 291, 321),
    127: (110, 388, 166, 413), 129: (63, 243, 98, 257), 130: (155, 252, 194, 270),
    131: (174, 176, 226, 201), 132: (76, 149, 133, 173), 133: (89, 232, 122, 247),
    134: (101, 264, 137, 280), 135: (90, 267, 126, 282), 136: (262, 356, 317, 381),
    137: (131, 262, 167, 286),
}
NUMBER_MARGIN = 3  # pixels around the box, for the digits' soft edges


def load_image(rel_path: str, mask_number: bool = True) -> Image.Image:
    """Open a stimulus as RGB, flattening any transparency onto white and (by default)
    painting over the printed picture number in Zhang's drawings."""
    img = Image.open(ROOT / rel_path)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    img = img.convert("RGB")
    name = Path(rel_path).stem  # Z072 etc.; the BowPed files are M01_Arrow etc.
    if mask_number and name[0] == "Z" and int(name[1:]) in PRINTED_NUMBERS:
        left, top, right, bottom = PRINTED_NUMBERS[int(name[1:])]
        m = NUMBER_MARGIN
        ImageDraw.Draw(img).rectangle((left - m, top - m, right + m - 1, bottom + m - 1), fill=(255, 255, 255))
    return img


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
    if condition in ("image", "nounfree_image"):
        return own
    if condition in ("blank_image", "nounfree_blank"):
        return blank_like(own)
    if condition == "mismatched_image":
        return load_image(by_id[mismatch[item.item_id]].image_path)
    raise ValueError(condition)
