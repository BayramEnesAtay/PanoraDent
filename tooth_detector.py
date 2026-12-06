from dataclasses import dataclass
from math import isfinite
from pathlib import Path


WEIGHTS = Path(__file__).resolve().with_name("tooth_best.pt")
FDI_CODES = {str(quadrant * 10 + position)
             for quadrant in range(1, 5) for position in range(1, 9)}


@dataclass(frozen=True)
class ToothDetection:
    tooth: str
    confidence: float
    box: tuple[float, float, float, float]


class ToothDetector:
    def __init__(self, weights=WEIGHTS):
        self.weights = weights
        self.model = None

    def predict(self, image):
        if self.model is None:
            if not self.weights.is_file():
                raise FileNotFoundError(f"Model ağırlığı bulunamadı: {self.weights.name}")
            try:
                from ultralytics import YOLO
            except ImportError as error:
                raise RuntimeError("Model paketleri yüklenemedi. README'deki kurulum adımlarını kontrol edin.") from error
            model = YOLO(str(self.weights), task="detect")
            if {str(name) for name in model.names.values()} != FDI_CODES:
                raise ValueError("Modelin etiketleri beklenen 32 FDI diş numarasıyla uyuşmuyor.")
            self.model = model

        result, = self.model.predict(
            source=image, imgsz=960, conf=0.25, device="cpu", max_det=64,
            verbose=False, save=False,
        )
        height, width = result.orig_shape
        if (width, height) != image.size:
            raise ValueError("Model çıktısının boyutu açık görüntüyle uyuşmuyor.")
        detections = []
        for x1, y1, x2, y2, confidence, class_id in result.boxes.data.cpu().tolist():
            if not all(map(isfinite, (x1, y1, x2, y2, confidence, class_id))):
                continue
            x1, x2 = max(0., x1), min(float(width), x2)
            y1, y2 = max(0., y1), min(float(height), y2)
            if x2 > x1 and y2 > y1:
                detections.append(ToothDetection(
                    str(result.names[int(class_id)]), confidence, (x1, y1, x2, y2)))
        return tuple(sorted(detections, key=lambda item: (int(item.tooth), -item.confidence)))
