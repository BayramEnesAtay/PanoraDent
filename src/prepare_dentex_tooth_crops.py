import argparse
import csv
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from PIL import Image

splits = ("train", "val", "test")
label_names = ("impacted", "caries", "periapical_lesion", "deep_caries")
padding = 0.25


def yolo_to_xyxy(box):
    x, y, w, h = box
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def envelope(boxes):
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap)


def minimum_pair_iou(boxes):
    return min((iou(a, b) for index, a in enumerate(boxes) for b in boxes[index + 1:]), default=1.0)


def crop_coordinates(box, width, height):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * padding, (y2 - y1) * padding
    crop = (
        max(0, math.floor((x1 - dx) * width)),
        max(0, math.floor((y1 - dy) * height)),
        min(width, math.ceil((x2 + dx) * width)),
        min(height, math.ceil((y2 + dy) * height)),
    )
    if crop[2] <= crop[0] or crop[3] <= crop[1]:
        raise ValueError(f"Invalid crop: {crop}")
    return crop


def read_enumeration(enumeration_json):
    raw = json.loads(enumeration_json.read_bytes())
    quadrants = {c["id"]: int(c["name"]) for c in raw["categories_1"]}
    numbers = {c["id"]: int(c["name"]) for c in raw["categories_2"]}
    metadata = {image["id"]: image for image in raw["images"]}
    teeth = defaultdict(lambda: defaultdict(list))
    for ann in raw["annotations"]:
        image_id = ann["image_id"]
        width, height = metadata[image_id]["width"], metadata[image_id]["height"]
        points, = ann["segmentation"]
        box = (min(points[::2]) / width, min(points[1::2]) / height,
               max(points[::2]) / width, max(points[1::2]) / height)
        fdi = 10 * quadrants[ann["category_id_1"]] + numbers[ann["category_id_2"]]
        teeth[image_id][fdi].append(box)
    return teeth


def record_plan(parent, references, reference_teeth):
    positives = defaultdict(list)
    for finding in parent["findings"]:
        positives[finding["fdi"]].append(finding)
    all_positive_boxes = [yolo_to_xyxy(f["bbox_yolo"]) for f in parent["findings"]]

    candidates = defaultdict(list)
    for record in references:
        for fdi, boxes in reference_teeth[record["image_id"]].items():
            candidates[fdi].extend(boxes)

    planned, excluded = [], []

    def exclude(fdi, reason):
        excluded.append({"image_id": parent["image_id"], "name": parent["name"],
                         "split": parent["split"], "fdi": fdi, "reason": reason})

    for fdi, findings in sorted(positives.items()):
        boxes = [yolo_to_xyxy(f["bbox_yolo"]) for f in findings]
        if minimum_pair_iou(boxes) < 0.2:
            exclude(fdi, "inconsistent_positive_regions")
            continue
        disease_region = envelope(boxes)
        region, source = disease_region, "diagnosis_bbox"
        if fdi in candidates:
            closest = max(candidates[fdi], key=lambda box: iou(box, disease_region))
            if iou(closest, disease_region) >= 0.5:
                region, source = closest, "enumeration_polygon"
        labels = [0, 0, 0, 0]
        for finding in findings:
            labels[finding["class_id"]] = 1
        planned.append((fdi, region, source, labels))

    if references:
        # Use teeth present in all reference annotation records for this exact image.
        agreed = set.intersection(*(set(reference_teeth[r["image_id"]]) for r in references))
        for fdi in sorted(agreed - set(positives)):
            boxes = candidates[fdi]
            if minimum_pair_iou(boxes) < 0.4:
                exclude(fdi, "ambiguous_reference_tooth")
                continue
            region = max(boxes, key=lambda candidate: sum(iou(candidate, other) for other in boxes))
            if max((iou(region, positive) for positive in all_positive_boxes), default=0.0) >= 0.5:
                exclude(fdi, "overlap_with_annotated_finding")
                continue
            planned.append((fdi, region, "enumeration_polygon", [0, 0, 0, 0]))
    return planned, excluded


def write_csv(rows):
    buffer = io.StringIO(newline="")
    columns = ("image", "parent_image", "parent_image_id", "parent_pixel_sha256", "fdi", "crop_source",
               "x1", "y1", "x2", "y2", *label_names)
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def dataset_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build_package(findings_zip, enumeration_zip, enumeration_json, output_zip):
    if output_zip.exists():
        raise FileExistsError(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    reference_teeth = read_enumeration(enumeration_json)
    with ZipFile(enumeration_zip) as reference:
        reference_manifest = json.loads(reference.read("splits.json"))["images"]
    reference_by_hash = defaultdict(list)
    for record in reference_manifest:
        reference_by_hash[record["pixel_sha256"]].append(record)

    rows = {split: [] for split in splits}
    matched = Counter()
    parents = Counter()
    excluded = []
    source_counts = {split: Counter() for split in splits}
    label_counts = {split: Counter() for split in splits}
    negative_counts = Counter()
    multi_counts = Counter()

    with ZipFile(findings_zip) as source:
        parent_manifest = json.loads(source.read("splits.json"))["images"]
        if len({parent["pixel_sha256"] for parent in parent_manifest}) != len(parent_manifest):
            raise ValueError("Unexpected duplicate disease image")
        partial = output_zip.with_suffix(".zip.part")
        stream = partial.open("xb")
        try:
            with stream, ZipFile(stream, "w", compression=ZIP_STORED) as package:
                for index, parent in enumerate(parent_manifest, 1):
                    split = parent["split"]
                    parents[split] += 1
                    references = sorted(reference_by_hash[parent["pixel_sha256"]], key=lambda row: row["image_id"])
                    if references:
                        if {r["split"] for r in references} != {split}:
                            raise ValueError("Existing enumeration split was not preserved")
                        matched[split] += 1
                    planned, skipped = record_plan(parent, references, reference_teeth)
                    excluded.extend(skipped)
                    if not planned:
                        continue
                    parent_member = f"images/{split}/{parent['name']}"
                    with Image.open(io.BytesIO(source.read(parent_member))) as raw_image:
                        image = raw_image.convert("RGB")
                    for fdi, box, origin, labels in planned:
                        crop = crop_coordinates(box, *image.size)
                        crop_image = image.crop(crop)
                        member = f"images/{split}/{Path(parent['name']).stem}_fdi{fdi}.png"
                        buffer = io.BytesIO()
                        crop_image.save(buffer, format="PNG", compress_level=3)
                        package.writestr(member, buffer.getvalue())
                        x1, y1, x2, y2 = crop
                        rows[split].append({
                            "image": member, "parent_image": parent_member, "parent_image_id": parent["image_id"],
                            "parent_pixel_sha256": parent["pixel_sha256"], "fdi": fdi, "crop_source": origin,
                            "x1": x1, "y1": y1, "x2": x2, "y2": y2, **dict(zip(label_names, labels)),
                        })
                        source_counts[split][origin] += 1
                        label_counts[split].update(name for name, label in zip(label_names, labels) if label)
                        negative_counts[split] += not any(labels)
                        multi_counts[split] += sum(labels) > 1
                    if index % 50 == 0 or index == len(parent_manifest):
                        print(f"Processed {index}/{len(parent_manifest)} panoramas; {sum(map(len,rows.values()))} crops", flush=True)
                for split in splits:
                    package.writestr(f"{split}.csv", write_csv(rows[split]))
                metadata = {
                    "task": "multilabel_tooth_findings_classification",
                    "labels": list(label_names),
                    "parent_findings_sha256": dataset_hash(findings_zip),
                    "enumeration_package_sha256": dataset_hash(enumeration_zip),
                    "parent_images": dict(parents),
                    "matched_reference_images": dict(matched),
                    "crop_padding_fraction_per_side": padding,
                    "crop_coordinates": "original-image xyxy, right and bottom exclusive",
                    "crop_format": "PNG RGB at original crop resolution without resizing",
                    "label_semantics": "1=annotated target finding, 0=target finding absent from the disease annotations",
                    "all_zero_labels": "only enumerated teeth on images shared with the diagnosis subset",
                    "source": {"positives": "diagnosis FDI plus available matching enumeration polygons",
                               "negatives": "agreement between available enumeration labels with no target finding annotation"},
                    "split_counts": {split: len(rows[split]) for split in splits},
                    "label_counts": {split: dict(label_counts[split]) for split in splits},
                    "all_zero_counts": dict(negative_counts),
                    "multi_label_counts": dict(multi_counts),
                    "crop_source_counts": {split: dict(source_counts[split]) for split in splits},
                    "excluded_counts": dict(Counter(r["reason"] for r in excluded)),
                    "excluded": excluded,
                }
                package.writestr("dataset_info.json", json.dumps(metadata, indent=2))
            with ZipFile(partial) as package:
                expected = {row["image"] for values in rows.values() for row in values}
                actual = {name for name in package.namelist() if name.startswith("images/")}
                if expected != actual or sum(map(len, rows.values())) != len(expected):
                    raise ValueError("Missing or duplicated crop")
                if package.testzip() is not None:
                    raise ValueError("Archive CRC validation failed")
            partial.rename(output_zip)
        finally:
            partial.unlink(missing_ok=True)

    print("Metadata:", json.dumps({k:v for k,v in metadata.items() if k not in {"excluded"}}, indent=2))
    print("Output:", output_zip, "bytes:", output_zip.stat().st_size)
    print("SHA-256:", dataset_hash(output_zip))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build DENTEX multilabel tooth crops.")
    parser.add_argument("findings_zip", type=Path)
    parser.add_argument("enumeration_zip", type=Path)
    parser.add_argument("enumeration_json", type=Path)
    parser.add_argument("output_zip", type=Path)
    args = parser.parse_args()
    build_package(args.findings_zip, args.enumeration_zip, args.enumeration_json, args.output_zip)
