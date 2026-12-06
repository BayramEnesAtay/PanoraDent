"""DENTEX JSON dosyalarını hızlıca inceleyen komut satırı aracı."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def describe_json(path: Path) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN] Okunamadı: {path} -> {exc}")
        return

    images = payload.get("images", [])
    annotations = payload.get("annotations", [])
    categories = payload.get("categories", [])
    keys = sorted(annotations[0].keys()) if annotations else []
    print(f"\n{path}")
    print(f"  görüntü sayısı : {len(images)}")
    print(f"  anotasyon sayısı: {len(annotations)}")
    print(f"  kategori sayısı : {len(categories)}")
    print(f"  annotation keys : {keys}")
    if images:
        print(f"  ilk görüntü     : {images[0]}")
    if annotations:
        print(f"  ilk annotation   : {annotations[0]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    json_files = sorted(args.data_dir.rglob("*.json"))
    if not json_files:
        print(f"JSON bulunamadı: {args.data_dir.resolve()}")
        print("Önce DENTEX training_data.zip dosyasını data/raw içine çıkartın.")
        return

    print(f"Toplam JSON: {len(json_files)}")
    for path in json_files:
        describe_json(path)


if __name__ == "__main__":
    main()
