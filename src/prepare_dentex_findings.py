import argparse
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

splits = ("train", "val", "test")
seed = 42


def image_hash(data, meta):
    with Image.open(io.BytesIO(data)) as image:
        width, height = image.size
        if (width, height) != (meta["width"], meta["height"]):
            raise ValueError(f"Unexpected image dimensions: {meta['file_name']}")
        pixels = image.convert("RGB")
        digest = hashlib.sha256(f"{width}x{height}:".encode())
        digest.update(pixels.tobytes())
        return digest.hexdigest()



class DiseaseImages:
    def __init__(self, archive):
        self.archive = archive
        images = [info.filename for info in archive.infolist()
                  if "/quadrant-enumeration-disease/" in info.filename
                  and info.filename.lower().endswith(".png")]
        self.members = {Path(name).name: {"name": name} for name in images}
        if len(self.members) != len(images):
            raise ValueError("Duplicate DENTEX disease filenames")

    def read(self, filename):
        return self.archive.read(self.members[Path(filename).name]["name"])


def parse_findings(raw):
    quadrants = {item["id"]: int(item["name"]) for item in raw["categories_1"]}
    numbers = {item["id"]: int(item["name"]) for item in raw["categories_2"]}
    classes = {str(item["id"]): item["name"] for item in raw["categories_3"]}
    expected = {"0": "Impacted", "1": "Caries", "2": "Periapical Lesion", "3": "Deep Caries"}
    if classes != expected:
        raise ValueError("Unexpected disease class mapping")
    by_image = {row["id"]: [] for row in raw["images"]}
    metadata = {row["id"]: row for row in raw["images"]}
    for annotation in raw["annotations"]:
        image = metadata[annotation["image_id"]]
        x, y, w, h = annotation["bbox"]
        width, height = image["width"], image["height"]
        if not (0 <= x < width and 0 <= y < height and w > 0 and h > 0
                and x + w <= width and y + h <= height):
            raise ValueError(f"Invalid bounding box: {annotation['id']}")
        normalized = [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
        finding = {
            "annotation_id": annotation["id"],
            "class_id": annotation["category_id_3"],
            "fdi": 10 * quadrants[annotation["category_id_1"]] + numbers[annotation["category_id_2"]],
            "bbox_yolo": normalized,
        }
        by_image[annotation["image_id"]].append(finding)
    return classes, by_image


def assign_splits(groups, fixed, class_totals):
    fractions = (0.70, 0.15, 0.15)
    total_images = sum(len(group) for group in groups.values())
    size_targets = dict(zip(splits, [total_images - 2 * round(total_images * 0.15),
                                    round(total_images * 0.15), round(total_images * 0.15)]))
    class_targets = {split: {cls: class_totals[cls] * fraction for cls in class_totals}
                     for split, fraction in zip(splits, fractions)}
    size_counts = Counter()
    class_counts = {split: Counter() for split in splits}
    assignments = {}
    active_counts = {
        key: Counter(int(label.split()[0]) for row in rows for label in row["labels"])
        for key, rows in groups.items()
    }
    if -1 in class_totals:
        for key, rows in groups.items():
            active_counts[key][-1] = sum(not row["labels"] for row in rows)

    def put(key, split):
        assignments[key] = split
        size_counts[split] += len(groups[key])
        class_counts[split].update(active_counts[key])

    for key, split in fixed.items():
        put(key, split)
    free = [key for key in groups if key not in fixed]
    generator = random.Random(seed)
    generator.shuffle(free)
    free.sort(key=lambda key: (
        min((class_totals[cls] for cls in active_counts[key]), default=float("inf")),
        -len(groups[key]), -sum(active_counts[key].values()),
    ))

    def penalty(key, split):
        size = len(groups[key])
        remaining = size_counts[split] - size_targets[split]
        delta = 2 * ((remaining + size)**2 - remaining**2) / size_targets[split]**2
        for cls, value in active_counts[key].items():
            target = class_targets[split][cls]
            difference = class_counts[split][cls] - target
            delta += ((difference + value)**2 - difference**2) / max(target, 1)**2
        return delta

    for key in free:
        possible = [split for split in splits
                    if size_counts[split] + len(groups[key]) <= size_targets[split]]
        put(key, min(possible or splits, key=lambda split: penalty(key, split)))

    # Improve class balance with equal-sized group swaps while preserving the
    # image counts and the reference splits of every matched group.
    for _ in range(6):
        improved = False
        for i, left in enumerate(free):
            for right in free[i + 1:]:
                a, b = assignments[left], assignments[right]
                if a == b or len(groups[left]) != len(groups[right]):
                    continue
                delta = 0.0
                for cls in class_totals:
                    change = active_counts[right][cls] - active_counts[left][cls]
                    if not change:
                        continue
                    for split, sign in ((a, 1), (b, -1)):
                        target = class_targets[split][cls]
                        before = class_counts[split][cls] - target
                        delta += ((before + sign * change)**2 - before**2) / max(target, 1)**2
                if delta < -1e-12:
                    class_counts[a].subtract(active_counts[left])
                    class_counts[a].update(active_counts[right])
                    class_counts[b].subtract(active_counts[right])
                    class_counts[b].update(active_counts[left])
                    assignments[left], assignments[right] = b, a
                    improved = True
        if not improved:
            break
    return assignments, size_counts, class_counts


def write_package(training_archive, reference_zip, output_zip):
    if output_zip.exists():
        raise FileExistsError(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(training_archive) as archive, ZipFile(reference_zip) as reference:
        annotation, = [name for name in archive.namelist()
                       if name.endswith("/train_quadrant_enumeration_disease.json")]
        raw = json.loads(archive.read(annotation))
        classes, by_image = parse_findings(raw)
        reference_manifest = json.loads(reference.read("splits.json"))["images"]
        old_splits = defaultdict(set)
        for record in reference_manifest:
            old_splits[record["pixel_sha256"]].add(record["split"])
        if any(len(values) != 1 for values in old_splits.values()):
            raise ValueError("Reference dataset already has cross-split duplicate pixels")
        reader = DiseaseImages(archive)
        if set(reader.members) != {Path(image["file_name"]).name for image in raw["images"]}:
            raise ValueError("Disease images do not match annotation filenames")

        groups = defaultdict(list)
        class_totals = Counter()
        label_total, duplicates_removed = 0, 0
        for index, image in enumerate(raw["images"], 1):
            data = reader.read(image["file_name"])
            digest = image_hash(data, image)
            findings = by_image[image["id"]]
            labels = sorted({f"{f['class_id']} " + " ".join(f"{value:.8f}" for value in f["bbox_yolo"])
                             for f in findings})
            duplicates_removed += len(findings) - len(labels)
            label_total += len(labels)
            # Stratification counts the emitted YOLO labels.
            class_totals.update(int(line.split()[0]) for line in labels)
            groups[digest].append({
                "image_id": image["id"], "source": reader.members[Path(image["file_name"]).name]["name"],
                "name": f"finding_{image['id']:05d}.png", "pixel_sha256": digest,
                "findings": findings, "labels": labels, "file_name": image["file_name"],
            })
            if index % 100 == 0 or index == len(raw["images"]):
                print(f"Hashed {index}/{len(raw['images'])} images", flush=True)

        fixed = {key: next(iter(old_splits[key])) for key in groups if key in old_splits}
        stratification_totals = class_totals.copy()
        stratification_totals[-1] = sum(not row["labels"] for rows in groups.values() for row in rows)
        assignments, size_counts, _ = assign_splits(groups, fixed, stratification_totals)
        overlap_counts = Counter(assignments[key] for key in fixed for row in groups[key])
        print("Reference matches by existing split:", dict(overlap_counts), flush=True)
        print("New split sizes:", dict(size_counts), flush=True)
        records = []
        label_counts = {split: Counter() for split in splits}
        negative_counts = Counter()
        listings = {split: [] for split in splits}
        header = "".join(f"{split}: ./{split}.txt\n" for split in splits)
        yaml = header + "names:\n" + "".join(f"  {key}: '{value}'\n" for key, value in classes.items())

        partial = output_zip.with_suffix(".zip.part")
        stream = partial.open("xb")
        try:
            with stream, ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as package:
                for group_key in sorted(groups):
                    split = assignments[group_key]
                    for row in groups[group_key]:
                        member = f"images/{split}/{row['name']}"
                        label_member = f"labels/{split}/{Path(row['name']).stem}.txt"
                        data = reader.read(row["file_name"])
                        package.writestr(member, data)
                        text = "".join(f"{label}\n" for label in row["labels"])
                        package.writestr(label_member, text)
                        listings[split].append(f"./{member}")
                        label_counts[split].update(int(line.split()[0]) for line in row["labels"])
                        if not row["labels"]:
                            negative_counts[split] += 1
                        records.append({
                            key: row[key] for key in ("image_id","source","name","pixel_sha256","findings")
                        } | {"split": split, "reference_split": fixed.get(group_key)})
                for split in splits:
                    listing = sorted(listings[split])
                    package.writestr(f"{split}.txt", "".join(f"{line}\n" for line in listing))
                package.writestr("data.yaml", yaml)
                package.writestr("class_mapping.json", json.dumps(classes, indent=2))
                manifest = {
                    "annotation_source": "training_data/quadrant-enumeration-disease/train_quadrant_enumeration_disease.json",
                    "seed": seed, "images": sorted(records, key=lambda record: record["image_id"]),
                    "reference_overlap": dict(overlap_counts), "split_counts": dict(size_counts),
                    "label_counts": {split: dict(label_counts[split]) for split in splits},
                    "images_without_findings": {split: negative_counts[split] for split in splits},
                    "raw_annotations": len(raw["annotations"]), "yolo_labels": label_total,
                    "identical_labels_removed": duplicates_removed,
                }
                package.writestr("splits.json", json.dumps(manifest, indent=2))

            with ZipFile(partial) as package:
                if package.testzip() is not None:
                    raise ValueError("Invalid output archive")
                for split in splits:
                    paths = package.read(f"{split}.txt").decode().splitlines()
                    if len(paths) != size_counts[split]:
                        raise ValueError(f"Unexpected split size: {split}")
                    for path in paths:
                        name = Path(path).stem
                        for line in package.read(f"labels/{split}/{name}.txt").decode().splitlines():
                            cls, *coords = line.split()
                            if cls not in classes or len(coords) != 4 or any(not 0 <= float(v) <= 1 for v in coords):
                                raise ValueError(f"Invalid YOLO row: {line}")
                if sum(size_counts.values()) != len(raw["images"]) or any(not label_counts[s] for s in splits):
                    raise ValueError("Unexpected split coverage")
            partial.rename(output_zip)
        finally:
            partial.unlink(missing_ok=True)

    print("Images:", dict(size_counts))
    print("Class counts:", {split: dict(counts) for split, counts in label_counts.items()})
    print("No-finding label files:", dict(negative_counts))
    print("Raw annotations:", len(raw["annotations"]), "YOLO labels:", label_total, "identical removed:", duplicates_removed)
    with output_zip.open("rb") as handle:
        print("SHA-256:", hashlib.file_digest(handle, "sha256").hexdigest())
    print("Package:", output_zip, "bytes:", output_zip.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build DENTEX abnormal-tooth detection data.")
    parser.add_argument("training_archive", type=Path)
    parser.add_argument("reference_zip", type=Path)
    parser.add_argument("output_zip", type=Path)
    args = parser.parse_args()
    write_package(args.training_archive, args.reference_zip, args.output_zip)
