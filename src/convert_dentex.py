"""DENTEX COCO JSON anotasyonlarını YOLO ve diş crop formatına çevirir.

DENTEX sürümleri küçük isim farklarıyla gelebileceği için JSON dosyaları
recursive olarak aranır. Ham veriyi değiştirmez.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image


FDI_CODES = [
    11, 12, 13, 14, 15, 16, 17, 18,
    21, 22, 23, 24, 25, 26, 27, 28,
    31, 32, 33, 34, 35, 36, 37, 38,
    41, 42, 43, 44, 45, 46, 47, 48,
]
FDI_TO_CLASS = {code: index for index, code in enumerate(FDI_CODES)}
DIAGNOSIS = {
    0: "caries",
    1: "deep_caries",
    2: "periapical_lesion",
    3: "impacted_tooth",
}


def find_json(root: Path, keywords: tuple[str, ...], excluded: tuple[str, ...] = ()) -> Path | None:
    candidates = []
    for path in root.rglob("*.json"):
        name = path.name.lower().replace("-", "_")
        if all(keyword in name for keyword in keywords) and not any(word in name for word in excluded):
            candidates.append(path)
    return sorted(candidates)[0] if candidates else None


def image_lookup(root: Path) -> dict[str, Path]:
    lookup: dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            lookup.setdefault(path.name, path)
    return lookup


def zero_based(value: object, maximum: int) -> int | None:
    """DENTEX COCO category ids are normally zero-based.

    The bounds check also keeps malformed annotations from crashing conversion.
    """
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if 0 <= number < maximum:
        return number
    if 1 <= number <= maximum:
        return number - 1
    return None


def fdi_from_annotation(annotation: dict) -> int | None:
    q = zero_based(annotation.get("category_id_1"), 4)
    n = zero_based(annotation.get("category_id_2"), 8)
    if q is None or n is None:
        return None
    return (q + 1) * 10 + (n + 1)


def xywh_to_yolo(box: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = box
    xc = (x + w / 2) / width
    yc = (y + h / 2) / height
    return xc, yc, w / width, h / height


def safe_crop(image: Image.Image, box: list[float], padding: float = 0.10) -> Image.Image:
    x, y, w, h = box
    px, py = w * padding, h * padding
    left = max(0, int(x - px))
    top = max(0, int(y - py))
    right = min(image.width, int(x + w + px))
    bottom = min(image.height, int(y + h + py))
    if right <= left or bottom <= top:
        return image.copy()
    return image.crop((left, top, right, bottom))


def convert_tooth_json(json_path: Path, lookup: dict[str, Path], output: Path) -> int:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    image_by_id = {item["id"]: item for item in payload.get("images", [])}
    anns_by_image: dict[object, list[dict]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        anns_by_image[ann.get("image_id")].append(ann)

    for split in ("train", "val"):
        (output / split / "images").mkdir(parents=True, exist_ok=True)
        (output / split / "labels").mkdir(parents=True, exist_ok=True)

    count = 0
    for image_id, image_info in image_by_id.items():
        filename = Path(image_info["file_name"]).name
        source = lookup.get(filename)
        if source is None:
            continue
        try:
            with Image.open(source) as image:
                width, height = image.size
        except Exception:
            continue

        stem = Path(filename).stem
        # Aynı isimli dosyalar her çalıştırmada aynı split'e düşer.
        digest = hashlib.md5(stem.encode("utf-8")).hexdigest()
        split = "val" if int(digest[:8], 16) % 10 < 2 else "train"
        destination = output / split / "images" / f"{stem}.png"
        if not destination.exists():
            shutil.copy2(source, destination)
        lines = []
        for ann in anns_by_image.get(image_id, []):
            fdi = fdi_from_annotation(ann)
            if fdi not in FDI_TO_CLASS or "bbox" not in ann:
                continue
            values = xywh_to_yolo(ann["bbox"], width, height)
            lines.append(f"{FDI_TO_CLASS[fdi]} " + " ".join(f"{v:.8f}" for v in values))
        (output / split / "labels" / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        count += 1

    return count


def convert_diagnosis_json(json_path: Path, lookup: dict[str, Path], output: Path) -> int:
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    image_by_id = {item["id"]: item for item in payload.get("images", [])}
    rows = []
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    for image_id, image_info in image_by_id.items():
        filename = Path(image_info["file_name"]).name
        source = lookup.get(filename)
        if source is None:
            continue
        try:
            with Image.open(source) as original:
                image = original.convert("L")
                for index, ann in enumerate([a for a in payload.get("annotations", []) if a.get("image_id") == image_id]):
                    if "bbox" not in ann:
                        continue
                    diagnosis_id = ann.get("category_id_3")
                    try:
                        diagnosis_id = int(diagnosis_id)
                    except (TypeError, ValueError):
                        continue
                    diagnosis_name = DIAGNOSIS.get(diagnosis_id)
                    if diagnosis_name is None:
                        diagnosis_name = DIAGNOSIS.get(diagnosis_id - 1)
                    if diagnosis_name is None:
                        continue
                    crop_name = f"{Path(filename).stem}_{index}.png"
                    crop_path = image_dir / crop_name
                    safe_crop(image, ann["bbox"]).save(crop_path)
                    labels = [0, 0, 0, 0]
                    labels[list(DIAGNOSIS.values()).index(diagnosis_name)] = 1
                    rows.append([crop_name, *labels, fdi_from_annotation(ann) or ""])
        except Exception as exc:
            print(f"[WARN] Crop üretilemedi: {source} -> {exc}")

    csv_path = output / "labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", *DIAGNOSIS.values(), "fdi"])
        writer.writerows(rows)
    return len(rows)


def diagnosis_index(annotation: dict) -> int | None:
    """DENTEX category_id_3 değerini 0..3 aralığına çevirir."""
    try:
        value = int(annotation.get("category_id_3"))
    except (TypeError, ValueError):
        return None
    if 0 <= value <= 3:
        return value
    if 1 <= value <= 4:
        return value - 1
    return None


def convert_finding_json(json_path: Path, lookup: dict[str, Path], output: Path) -> int:
    """DENTEX hastalık anotasyonlarını 4 sınıflı YOLO formatına çevirir."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    image_by_id = {item["id"]: item for item in payload.get("images", [])}
    anns_by_image: dict[object, list[dict]] = defaultdict(list)
    for ann in payload.get("annotations", []):
        anns_by_image[ann.get("image_id")].append(ann)

    for split in ("train", "val"):
        (output / split / "images").mkdir(parents=True, exist_ok=True)
        (output / split / "labels").mkdir(parents=True, exist_ok=True)

    count = 0
    for image_id, image_info in image_by_id.items():
        filename = Path(image_info["file_name"]).name
        source = lookup.get(filename)
        if source is None:
            continue
        try:
            with Image.open(source) as image:
                width, height = image.size
        except Exception:
            continue

        stem = Path(filename).stem
        digest = hashlib.md5(stem.encode("utf-8")).hexdigest()
        split = "val" if int(digest[:8], 16) % 10 < 2 else "train"
        shutil.copy2(source, output / split / "images" / f"{stem}.png")
        lines = []
        for ann in anns_by_image.get(image_id, []):
            label = diagnosis_index(ann)
            if label is None or "bbox" not in ann:
                continue
            values = xywh_to_yolo(ann["bbox"], width, height)
            lines.append(f"{label} " + " ".join(f"{v:.8f}" for v in values))
        (output / split / "labels" / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        count += 1
    return count


def write_yaml(output: Path) -> None:
    text = (
        f"path: {output.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "names:\n"
        + "\n".join(f"  {i}: '{code}'" for i, code in enumerate(FDI_CODES))
        + "\n"
    )
    (output / "data.yaml").write_text(text, encoding="utf-8")


def write_finding_yaml(output: Path) -> None:
    text = (
        f"path: {output.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "names:\n"
        "  0: caries\n"
        "  1: deep_caries\n"
        "  2: periapical_lesion\n"
        "  3: impacted_tooth\n"
    )
    (output / "data.yaml").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lookup = image_lookup(args.input_dir)
    # Temel enumeration JSON'ında diagnosis/disease kelimesi bulunmaz.
    enum_json = find_json(args.input_dir, ("quadrant", "enumeration"), ("diagnosis", "disease"))
    # DENTEX sürümlerinde son katman "disease" veya "diagnosis" diye adlandırılabilir.
    disease_json = (
        find_json(args.input_dir, ("quadrant", "enumeration", "disease"))
        or find_json(args.input_dir, ("quadrant", "enumeration", "diagnosis"))
    )

    if enum_json:
        n = convert_tooth_json(enum_json, lookup, args.output_dir / "tooth_yolo")
        write_yaml(args.output_dir / "tooth_yolo")
        print(f"[OK] Diş veri seti: {n} görüntü -> {enum_json}")
    else:
        print("[WARN] quadrant-enumeration JSON bulunamadı.")

    if disease_json:
        n = convert_diagnosis_json(disease_json, lookup, args.output_dir / "diagnosis_crops")
        print(f"[OK] Bulgu crop'ları: {n} adet -> {disease_json}")
        n = convert_finding_json(disease_json, lookup, args.output_dir / "finding_yolo")
        write_finding_yaml(args.output_dir / "finding_yolo")
        print(f"[OK] Bulgu YOLO verisi: {n} görüntü -> {disease_json}")
    else:
        print("[WARN] quadrant-enumeration-disease JSON bulunamadı.")


if __name__ == "__main__":
    main()
