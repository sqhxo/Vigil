"""Recognize common object names and aliases in short descriptions."""

import re

_COCO = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)
_ALIASES = {
    "human": "person",
    "adult": "person",
    "child": "person",
    "children": "person",
    "worker": "person",
    "pedestrian": "person",
    "individual": "person",
    "man": "person",
    "men": "person",
    "woman": "person",
    "women": "person",
    "people": "person",
    "boy": "person",
    "girl": "person",
    "cyclist": "person",
    "biker": "person",
    "bike": "bicycle",
    "sedan": "car",
    "suv": "car",
    "automobile": "car",
    "motorbike": "motorcycle",
    "lorry": "truck",
    "lorries": "truck",
    "plane": "airplane",
    "aircraft": "airplane",
    "aeroplane": "airplane",
    "sofa": "couch",
    "television": "tv",
    "phone": "cell phone",
    "mobile phone": "cell phone",
    "teddybear": "teddy bear",
    "doughnut": "donut",
    "knives": "knife",
    "mice": "mouse",
    "hair dryer": "hair drier",
}
_CLOTHING = {"vest", "shirt", "jacket", "hat", "pants", "dress", "coat", "shorts", "uniform"}
_CLAUSE = re.compile(r"[.;!?]+|\b(?:but|however|while|whereas)\b")
_NEGATED = re.compile(r"\b(?:no(?! one\b)|not any|without|neither|zero|lack of)\b")
_WORD = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def _plural(term: str) -> str:
    if term.endswith(("s", "x", "sh", "ch")):
        return term + "es"
    if term.endswith("y") and term[-2] not in "aeiou":
        return term[:-1] + "ies"
    return term + "s"


_NAMES = {word: label for label in _COCO for word in (label, _plural(label))}
_NAMES.update({word: label for term, label in _ALIASES.items() for word in (term, _plural(term))})
_MAX_WORDS = max(len(word.split()) for word in _NAMES)


def mentions(text: str) -> set[str]:
    labels = set()
    for clause in _CLAUSE.split(text.lower()):
        clause = _NEGATED.split(clause, maxsplit=1)[0]
        words = _WORD.findall(clause)
        i = 0
        while i < len(words):
            remaining = words[i:]
            for width in range(min(len(remaining), _MAX_WORDS), 0, -1):
                name = " ".join(remaining[:width])
                label = _NAMES.get(name)
                following = remaining[width] if width < len(remaining) else ""
                if label is None:
                    continue
                if name == "orange" and following.rstrip("s") in _CLOTHING:
                    continue
                if name == "adult" and following in _NAMES:
                    continue
                labels.add(label)
                i += width
                break
            else:
                i += 1
    return labels
