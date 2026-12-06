"""DENTEX category_id_3 etiketleriyle bulgu dedektörü eğitimi."""

from __future__ import annotations

import argparse

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/finding_yolo/data.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="0", help="GPU için 0, CPU için cpu")
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/finding_detector",
        name="baseline",
        patience=10,
        pretrained=True,
        fliplr=0.0,
    )


if __name__ == "__main__":
    main()
