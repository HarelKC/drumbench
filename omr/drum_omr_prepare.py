"""Download/convert the DeepScoresV2 dense subset to YOLO format.

The dense subset (1,714 pages) is hosted on Hugging Face as
``zzsi/deep-scores-v2-dense`` (CC BY 4.0).  DeepScores classes are mapped
onto drum_omr_synth.CLASSES so both sources can be mixed in one YOLO run.
Unmapped categories (slurs, accidentals, pitched clefs, ...) are ignored.
"""

from __future__ import annotations

from pathlib import Path

from drum_omr_synth import CLASS_TO_ID, write_yolo_label

DEEPSCORES_TO_DRUM: dict[str, str] = {
    "noteheadBlackOnLine": "notehead_normal_filled",
    "noteheadBlackInSpace": "notehead_normal_filled",
    "noteheadHalfOnLine": "notehead_normal_open",
    "noteheadHalfInSpace": "notehead_normal_open",
    "noteheadWholeOnLine": "notehead_normal_open",
    "noteheadWholeInSpace": "notehead_normal_open",
    "noteheadXBlack": "notehead_x",
    "noteheadXHalf": "notehead_x",
    "noteheadXWhole": "notehead_x",
    "noteheadCircleX": "notehead_circle_x",
    "noteheadCircleXHalf": "notehead_circle_x",
    "noteheadCircleXWhole": "notehead_circle_x",
    "noteheadDiamondBlack": "notehead_diamond",
    "noteheadDiamondHalf": "notehead_diamond",
    "noteheadDiamondWhole": "notehead_diamond",
    "noteheadTriangleUpBlack": "notehead_triangle",
    "noteheadTriangleUpHalf": "notehead_triangle",
    "noteheadTriangleUpWhole": "notehead_triangle",
    "stem": "stem",
    "beam": "beam",
    "augmentationDot": "dot",
    "restQuarter": "rest_quarter",
    "rest8th": "rest_eighth",
    "rest16th": "rest_other",
    "rest32nd": "rest_other",
    "rest64th": "rest_other",
    "restHalf": "rest_other",
    "restWhole": "rest_other",
    "restDoubleWhole": "rest_other",
    "restHBar": "rest_other",
    "restMultiMeasure": "rest_other",
    "articAccentAbove": "accent",
    "articAccentBelow": "accent",
    "articMarcatoAbove": "accent",
    "articMarcatoBelow": "accent",
    "barline": "barline",
    "systemicBarline": "barline",
    "clefUnpitchedPercussion": "percussion_clef",
}


def map_deepscores_category(category: str) -> str | None:
    if category in DEEPSCORES_TO_DRUM:
        return DEEPSCORES_TO_DRUM[category]
    if category.startswith("flag"):
        return "flag"
    if category.startswith("dynamic"):
        return "dynamic"
    if category.startswith("tuplet"):
        return "tuplet_number"
    return None


def _boxes_from_sample(sample: dict) -> list[tuple[str, float, float, float, float]]:
    image = sample["image"]
    width, height = image.size
    objects = sample["objects"]
    cats = objects.get("category", [])
    bboxes = objects.get("bbox", [])
    out: list[tuple[str, float, float, float, float]] = []
    for cat, box in zip(cats, bboxes):
        mapped = map_deepscores_category(str(cat))
        if mapped is None:
            continue
        try:
            x, y, w, h = (float(v) for v in box)
        except (TypeError, ValueError):
            continue
        x1 = max(0.0, x)
        y1 = max(0.0, y)
        x2 = min(float(width), x + w)
        y2 = min(float(height), y + h)
        if x2 - x1 < 2.0 or y2 - y1 < 2.0:
            continue
        out.append((mapped, x1, y1, x2, y2))
    return out


def convert_deepscores(
    out_dir: str | Path,
    n_train: int = 180,
    n_val: int = 40,
    seed: int = 42,
    verbose: bool = True,
) -> dict[str, int]:
    """Add a subset of DeepScoresV2 pages into an existing YOLO directory."""
    from datasets import load_dataset

    root = Path(out_dir)
    counts = {"train": 0, "val": 0}
    n_train = max(0, int(n_train))
    n_val = max(0, int(n_val))
    if n_train == 0 and n_val == 0:
        return counts

    for split, split_spec, count in (
        ("train", f"train[:{n_train}]", n_train),
        ("val", f"test[:{n_val}]", n_val),
    ):
        if count == 0:
            continue
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        dataset = load_dataset(
            "zzsi/deep-scores-v2-dense",
            split=split_spec,
        )
        for idx, sample in enumerate(dataset):
            image = sample["image"].convert("RGB")
            labels = _boxes_from_sample(sample)
            stem = f"ds2_{split}_{idx:05d}"
            image.save(root / "images" / split / f"{stem}.jpg", quality=92)
            write_yolo_label(
                root / "labels" / split / f"{stem}.txt",
                labels,
                image.width,
                image.height,
            )
            counts[split] += 1
            if verbose and (idx + 1) % 50 == 0:
                print(f"[{split}] {idx + 1}/{count} DeepScoresV2 pages")
    return counts


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="Dataset root directory")
    parser.add_argument("--train", type=int, default=180)
    parser.add_argument("--val", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print("Converted:", convert_deepscores(args.out, args.train, args.val, args.seed))


if __name__ == "__main__":
    main()
