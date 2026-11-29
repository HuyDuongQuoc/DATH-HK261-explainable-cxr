"""
Content-level verification of the train / validation / external-test data.

Unlike verify_data_protocol.py, this does not rely on file hashes stored in the
protocol metadata. It re-derives everything from the raw CSVs, raw JPGs and the
preprocessed images/masks, and fails hard on any inconsistency. It also writes a
fingerprint (hashes of decoded pixels, masks and label tables) so that data
prepared on two machines (e.g. local vs Kaggle) can be shown to be identical.

    python scripts/verify_dataset_content.py --config configs/default.yaml \
        --output outputs/data_fingerprint.json [--compare other_fingerprint.json]
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.annotations import read_annotations, validate_bbox
from src.data.protocol_splitting import assignment_sha256
from src.utils.config import load_config

FAILURES = []


def check(condition, message):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {message}")
    if not condition:
        FAILURES.append(message)
    return condition


def table_hash(table, columns):
    ordered = table.sort_values("image_id")[["image_id", *columns]]
    return hashlib.sha256(ordered.to_csv(index=False).encode()).hexdigest()


def load_split(path, findings, expected, name):
    table = pd.read_csv(path, dtype={"image_id": str})
    check(len(table) == expected, f"{name}: {len(table)} rows (expected {expected})")
    check(table["image_id"].is_unique, f"{name}: image IDs unique")
    labels = table[findings].to_numpy()
    check(np.isin(labels, [0, 1]).all(), f"{name}: labels are binary")
    missing = [f for f in findings if not (0 < table[f].sum() < len(table))]
    check(not missing, f"{name}: every finding has positives and negatives {missing or ''}")
    return table


def scan_materialized(table, root, findings, name, binary_masks):
    """Check every processed image/mask; return pixel and mask digests."""
    root = Path(root)
    pixel_digest, mask_digest = hashlib.sha256(), hashlib.sha256()
    problems = {"missing": 0, "image_shape": 0, "label": 0, "mask_shape": 0,
                "class_order": 0, "nonbinary": 0, "pos_empty_mask": 0, "neg_nonempty_mask": 0}
    shape = (len(findings), 224, 224)
    for row in table.sort_values("image_id").to_dict("records"):
        image_path, mask_path = root / row["image_path"], root / row["mask_path"]
        if not (image_path.is_file() and mask_path.is_file()):
            problems["missing"] += 1
            continue
        with Image.open(image_path) as image:
            pixels = np.asarray(image)
            if image.mode != "L" or image.size != (224, 224):
                problems["image_shape"] += 1
        pixel_digest.update(pixels.tobytes())
        labels = np.array([row[f] for f in findings], dtype=np.uint8)
        with np.load(mask_path, allow_pickle=False) as stored:
            if stored["class_names"].tolist() != list(findings):
                problems["class_order"] += 1
            if not np.array_equal(stored["labels"].astype(np.uint8), labels):
                problems["label"] += 1
            union, soft = stored["union_masks"], stored["soft_masks"]
            if union.shape != shape or soft.shape != shape:
                problems["mask_shape"] += 1
                continue
            if binary_masks and not (np.isin(union, [0, 1]).all() and np.isin(soft, [0, 1]).all()):
                problems["nonbinary"] += 1
            area = union.reshape(len(findings), -1).sum(1)
            problems["pos_empty_mask"] += int(((labels == 1) & (area == 0)).sum())
            if binary_masks:
                problems["neg_nonempty_mask"] += int(((labels == 0) & (area > 0)).sum())
            mask_digest.update(np.ascontiguousarray(union, dtype=np.float32).tobytes())
            mask_digest.update(np.ascontiguousarray(soft, dtype=np.float32).tobytes())
    for key, count in problems.items():
        if key == "neg_nonempty_mask" and not binary_masks:
            continue
        check(count == 0, f"{name}: {key} = {count}")
    return pixel_digest.hexdigest(), mask_digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--compare", default=None, help="fingerprint JSON from another machine")
    parser.add_argument("--skip-pixels", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    data, external = config["data"], config["data"]["external_test"]
    findings = list(data["target_findings"])
    protocol_dir = Path(data["protocol_dir"])
    raw_root = Path(data["raw_root"])

    print("== Train / validation split")
    train = load_split(data["train_manifest_path"], findings, 12_750, "train")
    val = load_split(data["val_manifest_path"], findings, 2_250, "val")
    train_ids, val_ids = set(train["image_id"]), set(val["image_id"])
    check(train_ids.isdisjoint(val_ids), "train/val disjoint")

    raw_train_jpg = {p.stem for p in (raw_root / "train").glob("*.jpg")}
    raw_train_csv = set(read_annotations(data["annotation_csv"])["image_id"])
    check(train_ids | val_ids == raw_train_jpg, f"train+val == raw train JPGs ({len(raw_train_jpg)})")
    check(raw_train_jpg == raw_train_csv, "raw train JPGs == image IDs in train.csv")

    validation_ids = set(pd.read_csv(data["validation_ids_path"], dtype={"image_id": str})["image_id"])
    check(validation_ids == val_ids, "val manifest == validation_ids.csv")
    assignments = pd.read_csv(protocol_dir / "split_assignments.csv", dtype={"image_id": str})
    check(set(assignments.loc[assignments.split.eq("train"), "image_id"]) == train_ids, "assignments(train) == train manifest")
    check(set(assignments.loc[assignments.split.eq("val"), "image_id"]) == val_ids, "assignments(val) == val manifest")
    split_metadata = json.loads((protocol_dir / "split_metadata.json").read_text(encoding="utf-8"))
    tables = {s: assignments.loc[assignments.split.eq(s), ["image_id"]] for s in ("train", "val")}
    check(split_metadata["assignment_sha256"] == assignment_sha256(tables), "assignment hash == split_metadata")

    rebuilt = pd.read_csv(data["manifest_path"], dtype={"image_id": str}).set_index("image_id")
    for name, table in (("train", train), ("val", val)):
        diff = rebuilt.loc[table["image_id"], findings].to_numpy() != table[findings].to_numpy()
        check(not diff.any(), f"{name}: labels re-derived from raw train.csv match protocol ({int(diff.any(1).sum())} images differ)")

    summary = pd.read_csv(protocol_dir / "split_summary.csv")
    for name, table in (("train", train), ("val", val)):
        expected = summary[summary.split.eq(name)].set_index("finding")["positive"]
        observed = table[findings].sum()
        bad = [f for f in findings if int(observed[f]) != int(expected[f])]
        check(not bad, f"{name}: per-finding positives == split_summary.csv {bad or ''}")

    print("== External test")
    test = load_split(external["manifest_path"], findings, 3_000, "test")
    test_ids = set(test["image_id"])
    check(test_ids.isdisjoint(train_ids | val_ids), "test disjoint from train/val")
    raw_test_jpg = {p.stem for p in Path(external["image_dir"]).glob("*.jpg")}
    check(raw_test_jpg == test_ids, f"test manifest == raw test JPGs ({len(raw_test_jpg)})")
    annotations = read_annotations(external["annotation_csv"])
    check(set(annotations["image_id"]) == test_ids, "test.csv image IDs == test manifest")
    check(set(annotations["rad_id"].astype(str)) == {"consensus"}, "test.csv uses only the consensus reader")
    boxes = annotations.dropna(subset=["x_min", "y_min", "x_max", "y_max"])
    bad_boxes = 0
    for row in boxes.itertuples(index=False):
        with Image.open(Path(external["image_dir"]) / f"{row.image_id}.jpg") as image:
            width, height = image.size
        try:
            validate_bbox(row, width=width, height=height)
        except ValueError:
            bad_boxes += 1
    check(bad_boxes == 0, f"test: {len(boxes)} boxes within image bounds ({bad_boxes} invalid)")
    boxed = boxes[boxes.class_name.isin(findings)].groupby(["image_id", "class_name"]).size()
    label_pairs = {(i, f) for i, row in test.set_index("image_id")[findings].iterrows() for f in findings if row[f] == 1}
    check(set(boxed.index) == label_pairs, f"test: positive labels == (image, finding) pairs with a consensus box ({len(label_pairs)})")

    external_metadata = json.loads((protocol_dir / "external_test_metadata.json").read_text(encoding="utf-8"))
    observed = test[findings].sum()
    bad = [f for f in findings if int(observed[f]) != int(external_metadata["positive_images"][f])]
    check(not bad, f"test: per-finding positives == external_test_metadata.json {bad or ''}")
    normal = int((test[findings].sum(axis=1) == 0).sum())
    check(normal == external_metadata["normal_images"], f"test: normal images = {normal}")

    fingerprint = {
        "labels": {
            "train": table_hash(train, findings),
            "val": table_hash(val, findings),
            "test": table_hash(test, findings),
        },
        "test_boxes": table_hash(boxes.assign(**{c: boxes[c].round(3) for c in ["x_min", "y_min", "x_max", "y_max"]}),
                                 ["class_name", "x_min", "y_min", "x_max", "y_max"]),
    }

    if not args.skip_pixels:
        print("== Preprocessed images and masks (all samples)")
        for name, table, root, binary in (
            ("train", train, data["processed_root"], False),
            ("val", val, data["processed_root"], False),
            ("test", test, external["processed_root"], True),
        ):
            pixels, masks = scan_materialized(table, root, findings, name, binary)
            fingerprint[f"{name}_pixels"], fingerprint[f"{name}_masks"] = pixels, masks

    if args.compare:
        other = json.loads(Path(args.compare).read_text())
        print("== Compare with", args.compare)
        for key, value in fingerprint.items():
            check(other.get(key) == value, f"fingerprint {key} identical")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(fingerprint, indent=2))
        print("Fingerprint written to", args.output)

    print(json.dumps(fingerprint, indent=2))
    if FAILURES:
        print(f"\n{len(FAILURES)} CHECK(S) FAILED")
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
