import argparse
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZIP_STORED, ZipFile


def normalize_polygons(raw):
    quadrants = {c["id"]: int(c["name"]) for c in raw["categories_1"]}
    teeth = {c["id"]: int(c["name"]) for c in raw["categories_2"]}
    if set(quadrants.values()) != set(range(1, 5)) or set(teeth.values()) != set(range(1, 9)):
        raise ValueError("Unexpected DENTEX category definitions")
    names = {str(i): str(10 * (i // 8 + 1) + i % 8 + 1) for i in range(32)}
    images = {image["id"]: image for image in raw["images"]}
    rows = defaultdict(list)

    for ann in raw["annotations"]:
        image_id = ann["image_id"]
        image = images[image_id]
        class_id = 8 * (quadrants[ann["category_id_1"]] - 1) + teeth[ann["category_id_2"]] - 1
        segmentation = ann["segmentation"]
        if not isinstance(segmentation, list) or len(segmentation) != 1:
            raise ValueError(f"Expected one polygon for annotation {ann['id']}")
        polygon, = segmentation
        if len(polygon) < 6 or len(polygon) % 2:
            raise ValueError(f"Invalid coordinates in annotation {ann['id']}")
        axes = (image["width"], image["height"])
        coords = [value / axes[index % 2] for index, value in enumerate(polygon)]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in coords):
            raise ValueError(f"Out-of-range coordinate in annotation {ann['id']}")
        points = list(zip(coords[::2], coords[1::2]))
        area_twice = sum(a*d - b*c for (a, b), (c, d) in zip(points, points[1:] + points[:1]))
        if abs(area_twice) <= 1e-12:
            raise ValueError(f"Empty polygon in annotation {ann['id']}")
        rows[image_id].append(str(class_id) + " " + " ".join(f"{value:.8f}" for value in coords))

    if len(images) != len(raw["images"]) or set(rows) != set(images):
        raise ValueError("Raw image IDs or annotation coverage do not match")
    return images, names, rows


def build_package(source_zip, annotation_file, output_zip):
    images, names, rows = normalize_polygons(json.loads(annotation_file.read_bytes()))
    if output_zip.exists():
        raise FileExistsError(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    partial = output_zip.with_name(output_zip.name + ".part")
    count_by_split = {}
    scanned_annotations = 0
    with ZipFile(source_zip) as source:
        manifest = json.loads(source.read("splits.json"))
        records = {record["image_id"]: record for record in manifest["images"]}
        if len(records) != len(manifest["images"]) or set(records) != set(images):
            raise ValueError("The raw annotations and existing dataset do not have identical image IDs")
        if json.loads(source.read("class_mapping.json")) != names:
            raise ValueError("The prepared dataset uses a different FDI class mapping")

        labels = {}
        listed_images = set()
        for split in ("train", "val", "test"):
            expected = set()
            for image_id, record in records.items():
                if record["split"] != split:
                    continue
                if PurePosixPath(record["source"]).name != PurePosixPath(images[image_id]["file_name"]).name:
                    raise ValueError(f"Original filename mismatch for image ID {image_id}")
                image_name = record["name"]
                image_member = f"images/{split}/{image_name}"
                label_member = f"labels/{split}/{PurePosixPath(image_name).stem}.txt"
                existing_classes = Counter(line.split()[0].decode() for line in source.read(label_member).splitlines())
                new_classes = Counter(line.split()[0] for line in rows[image_id])
                if new_classes != existing_classes:
                    raise ValueError(f"FDI counts differ for {image_member}")
                labels[label_member] = "\n".join(rows[image_id]) + "\n"
                scanned_annotations += sum(new_classes.values())
                expected.add(image_member)

            listing = [str(PurePosixPath(line)) for line in source.read(f"{split}.txt").decode().splitlines()]
            if len(listing) != len(expected) or set(listing) != expected:
                raise ValueError(f"Split list differs from manifest: {split}")
            listed_images.update(listing)
            count_by_split[split] = len(listing)

        files = [member for member in source.infolist() if not member.is_dir()]
        image_members = {m.filename for m in files if m.filename.startswith("images/")}
        label_members = {m.filename for m in files if m.filename.startswith("labels/")}
        if image_members != listed_images or label_members != set(labels):
            raise ValueError("Archive contents differ from the verified lists")
        required = sum(m.file_size for m in files if m.filename not in labels)
        if shutil.disk_usage(output_zip.parent).free < required + 16 * 1024**2:
            raise OSError("Insufficient free space for the segmentation archive")

        header = "".join(f"{split}: ./{split}.txt\n" for split in count_by_split)
        yaml = header + "names:\n" + "".join(f"  {key}: '{name}'\n" for key, name in names.items())
        stream = partial.open("xb")
        try:
            with stream, ZipFile(stream, "w", compression=ZIP_STORED) as output:
                for member in files:
                    data = labels[member.filename] if member.filename in labels else source.read(member)
                    output.writestr(member.filename, data)
                output.writestr("data.yaml", yaml)
            with ZipFile(partial) as output:
                for member in files:
                    converted = output.getinfo(member.filename)
                    if member.filename in labels:
                        if output.read(converted).decode() != labels[member.filename]:
                            raise ValueError(f"Written label differs: {member.filename}")
                    elif (converted.CRC, converted.file_size) != (member.CRC, member.file_size):
                        raise ValueError(f"Original file differs: {member.filename}")
                bad_member = output.testzip()
                if bad_member is not None:
                    raise ValueError(f"Unreadable archive member: {bad_member}")
            if output_zip.exists():
                raise FileExistsError(output_zip)
            partial.rename(output_zip)
        finally:
            partial.unlink(missing_ok=True)

    with output_zip.open("rb") as archive:
        digest = hashlib.file_digest(archive, "sha256").hexdigest()
    print(f"Images by split: {count_by_split}")
    print(f"Verified mask labels: {scanned_annotations}; FDI classes: {len(names)}")
    print(f"Archive: {output_zip} ({output_zip.stat().st_size:,} bytes)")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add DENTEX polygon labels to an existing YOLO split.")
    parser.add_argument("source_zip", type=Path)
    parser.add_argument("annotation_json", type=Path)
    parser.add_argument("output_zip", type=Path)
    args = parser.parse_args()
    build_package(args.source_zip, args.annotation_json, args.output_zip)
