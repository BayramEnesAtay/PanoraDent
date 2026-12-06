import sys
import logging
from collections import Counter
from pathlib import Path

from PySide6.QtCore import QRectF, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QImageReader, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QFileDialog, QFrame, QGraphicsScene,
    QGraphicsView, QHBoxLayout, QLabel, QListWidget, QMainWindow,
    QMessageBox, QPushButton, QSizePolicy, QSplitter, QStyle, QVBoxLayout, QWidget,
)

from tooth_detector import ToothDetector


ASSETS = Path(__file__).parent / "assets"
LOGO_PATH = ASSETS / "scan-orbit.png"


def detection_rect(detection):
    x1, y1, x2, y2 = detection.box
    return QRectF(x1, y1, x2 - x1, y2 - y1)


class AnalysisThread(QThread):
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, image, detector, parent):
        super().__init__(parent)
        self.image = image
        self.detector = detector

    def run(self):
        try:
            from PIL import Image
            rgb = self.image.convertToFormat(QImage.Format.Format_RGB888)
            source = Image.frombytes("RGB", (rgb.width(), rgb.height()), bytes(rgb.constBits()),
                                     "raw", "RGB", rgb.bytesPerLine(), 1)
            self.succeeded.emit(self.detector.predict(source))
        except Exception as error:
            logging.exception("Diş analizi başarısız")
            self.failed.emit(str(error))


PALETTES = {
    "Açık": ("#F1F4F6", "#FFFFFF", "#23303A", "#526472", "#CED8E0",
             "#F7F9FA", "#E1EEF6", "#28668D"),
    "Koyu": ("#272F32", "#303B3E", "#F1F5F4", "#BDCDCB", "#4C5E60",
             "#39474A", "#3B5757", "#276B65"),
}


def stylesheet(theme):
    bg, panel, fg, muted, border, control, selection, accent = PALETTES[theme]
    return f"""
    QWidget {{ background: {bg}; color: {fg}; font-family: "Segoe UI"; font-size: 10pt; }}
    QFrame#header, QFrame#toolbar, QFrame#inspector, QFrame#footer {{ background: {panel}; }}
    QLabel, QCheckBox {{ background: transparent; }}
    QFrame#header, QFrame#toolbar {{ border-bottom: 1px solid {border}; }}
    QFrame#inspector {{ border: 1px solid {border}; border-radius: 6px; }}
    QFrame#footer {{ border-top: 1px solid {border}; }}
    QLabel#title {{ font-size: 13pt; font-weight: 700; }}
    QLabel#section {{ font-size: 11pt; font-weight: 650; }}
    QLabel#tooth {{ font-size: 19pt; font-weight: 650; }}
    QLabel#muted {{ color: {muted}; }}
    QPushButton {{ background: {control}; border: 1px solid {border};
        border-radius: 5px; min-height: 32px; padding: 0 11px; }}
    QPushButton:hover {{ background: {selection}; }}
    QPushButton:focus, QListWidget:focus {{ border-color: {accent}; }}
    QFrame#themeSwitch {{ background: {bg}; border: 1px solid {border}; border-radius: 7px; }}
    QPushButton#themeOption {{ min-width: 44px; min-height: 26px; padding: 0 8px;
        background: transparent; border: 1px solid transparent; color: {muted}; }}
    QPushButton#themeOption:hover {{ background: {selection}; color: {fg}; }}
    QPushButton#themeOption:checked {{ background: {panel}; border-color: {border};
        color: {fg}; font-weight: 650; }}
    QPushButton#themeOption:focus {{ border-color: {accent}; }}
    QPushButton:disabled {{ color: {muted}; background: {bg}; }}
    QPushButton#primary:enabled {{ background: {accent}; color: white; font-weight: 650; }}
    QPushButton#primary:hover {{ background: {accent}; border-color: {fg}; }}
    QListWidget {{ background: {panel}; border: 1px solid {border}; border-radius: 5px;
        outline: 0; }}
    QListWidget::item {{ min-height: 33px; padding-left: 12px;
        border-bottom: 1px solid {border}; }}
    QListWidget::item:hover, QListWidget::item:selected {{ background: {selection}; color: {fg}; }}
    QListWidget::item:selected {{ border-left: 3px solid {accent}; }}
    QGraphicsView#viewer {{ background: {bg}; }}
    QLabel#crop {{ background: transparent; color: {muted}; }}
    QSplitter::handle {{ background: {bg}; }}
    """


def label(text="", role=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(role)
    return widget


def frame(name, horizontal=False):
    widget = QFrame()
    widget.setObjectName(name)
    layout = QHBoxLayout(widget) if horizontal else QVBoxLayout(widget)
    layout.setContentsMargins(14, 10, 14, 10)
    layout.setSpacing(9)
    return widget, layout


class PanoramaView(QGraphicsView):
    scale_changed = Signal(float)
    clicked = Signal(object)

    def __init__(self):
        super().__init__()
        self.setObjectName("viewer")
        self.setAccessibleName("Panoramik görüntü")
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.image_item = None
        self.overlays = []
        self.fitted = True
        self.press_position = None

    def set_image(self, image):
        self.scene().clear()
        self.overlays.clear()
        self.image_item = self.scene().addPixmap(image)
        self.scene().setSceneRect(self.image_item.boundingRect())
        self.fit_image()

    def fit_image(self):
        if self.image_item is None:
            return
        self.fitted = True
        self.resetTransform()
        size = self.viewport().size()
        rect = self.sceneRect()
        if size.isEmpty():
            return
        factor = min(size.width() / rect.width(), size.height() / rect.height())
        self.scale(factor, factor)
        self.centerOn(rect.center())
        self.scale_changed.emit(self.transform().m11())

    def zoom(self, factor):
        if self.image_item is None:
            return
        current = self.transform().m11()
        target = max(min(current, .05), min(8., current * factor))
        if target == current:
            return
        self.fitted = False
        self.scale(target / current, target / current)
        self.scale_changed.emit(target)

    def set_overlays(self, detections, selected_index):
        for overlay in self.overlays:
            self.scene().removeItem(overlay)
        self.overlays.clear()
        for index, detection in enumerate(detections):
            selected = index == selected_index
            pen = QPen(QColor("#6BB9E0" if selected else "#B4C9D3"), 2 if selected else 1)
            pen.setCosmetic(True)
            overlay = self.scene().addRect(detection_rect(detection), pen)
            overlay.setZValue(2 if selected else 1)
            self.overlays.append(overlay)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitted:
            self.fit_image()

    def wheelEvent(self, event):
        if event.angleDelta().y():
            self.zoom(1.2 ** (event.angleDelta().y() / 120))
        event.accept()

    def mousePressEvent(self, event):
        self.press_position = event.position() if event.button() == Qt.MouseButton.LeftButton else None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        position = self.press_position
        self.press_position = None
        super().mouseReleaseEvent(event)
        if position is not None and (event.position() - position).manhattanLength() < 4:
            self.clicked.emit(self.mapToScene(event.position().toPoint()))


class MainWindow(QMainWindow):
    def __init__(self, settings=None, detector=None):
        super().__init__()
        self.settings = settings if settings is not None else QSettings("Panoramik", "İnceleme")
        self.image = QPixmap()
        self.detections = ()
        self.detector = detector if detector is not None else ToothDetector()
        self.analysis = None
        self.setWindowTitle("Panoramik İnceleme")
        self.setWindowIcon(QIcon(str(LOGO_PATH)))
        self.resize(1280, 850)
        self.setMinimumSize(920, 640)

        root, layout = frame("workspace")
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setCentralWidget(root)

        header, top = frame("header", True)
        logo = label()
        logo.setFixedSize(30, 30)
        logo.setPixmap(QPixmap(str(LOGO_PATH)).scaled(
            logo.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        top.addWidget(logo)
        top.addWidget(label("Panoramik İnceleme", "title"))
        top.addWidget(label("Diş Odaklı İnceleme", "muted"))
        top.addStretch()
        top.addWidget(label("Tema", "muted"))
        switch, segments = frame("themeSwitch", True)
        switch.setAccessibleName("Tema seçimi")
        segments.setContentsMargins(3, 3, 3, 3)
        segments.setSpacing(2)
        self.theme_group = QButtonGroup(switch)
        self.theme_buttons = {}
        for name in PALETTES:
            button = QPushButton(name)
            button.setObjectName("themeOption")
            button.setAccessibleName(f"{name} tema")
            button.setCheckable(True)
            self.theme_group.addButton(button)
            self.theme_buttons[name] = button
            segments.addWidget(button)
        self.theme_group.buttonClicked.connect(lambda button: self.apply_theme(button.text()))
        top.addWidget(switch)
        layout.addWidget(header)

        toolbar, tools = frame("toolbar", True)
        self.open_button = self.button(tools, "Görüntü aç", self.open_dialog,
                                       icon=QStyle.StandardPixmap.SP_DialogOpenButton)
        self.zoom_out = self.button(tools, "Uzaklaştır", lambda: self.viewer.zoom(1 / 1.2))
        self.zoom_readout = label("—", "muted")
        self.zoom_readout.setMinimumWidth(48)
        self.zoom_readout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tools.addWidget(self.zoom_readout)
        self.zoom_in = self.button(tools, "Yakınlaştır", lambda: self.viewer.zoom(1.2))
        self.fit_button = self.button(tools, "Ekrana sığdır", lambda: self.viewer.fit_image())
        tools.addStretch()
        self.analyze = self.button(tools, "Analiz et", self.analyze_image, "primary",
                                   QStyle.StandardPixmap.SP_MediaPlay)
        layout.addWidget(toolbar)

        body, body_layout = frame("body", True)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)
        body_layout.addWidget(splitter)
        layout.addWidget(body, 1)

        left, left_layout = frame("left")
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.viewer = PanoramaView()
        left_layout.addWidget(self.viewer, 1)
        self.image_note = label("Dişleri tespit etmek için panoramik röntgen açın.", "muted")
        left_layout.addWidget(self.image_note)
        detections_bar = QHBoxLayout()
        detections_bar.addWidget(label("Tespit edilen dişler", "section"))
        detections_bar.addStretch()
        self.markers = QCheckBox("İşaretleme")
        self.markers.setChecked(True)
        detections_bar.addWidget(self.markers)
        left_layout.addLayout(detections_bar)
        self.list = QListWidget()
        self.list.setAccessibleName("Tespit edilen dişler")
        self.list.setFixedHeight(150)
        left_layout.addWidget(self.list)
        splitter.addWidget(left)

        inspector, right = frame("inspector")
        inspector.setMinimumWidth(275)
        self.tooth = label("Diş seçilmedi", "tooth")
        right.addWidget(self.tooth)
        self.detail = label("Seçili dişe ait görüntü burada gösterilir.", "muted")
        self.detail.setWordWrap(True)
        right.addWidget(self.detail)
        self.crop = label("Diş yakın görünümü", "crop")
        self.crop.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.crop.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        right.addWidget(self.crop, 1)
        navigation = QHBoxLayout()
        self.previous = self.button(navigation, "Önceki", lambda: self.list.setCurrentRow(self.list.currentRow() - 1))
        navigation.addStretch()
        self.next = self.button(navigation, "Sonraki", lambda: self.list.setCurrentRow(self.list.currentRow() + 1))
        right.addLayout(navigation)
        splitter.addWidget(inspector)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([820, 390])

        footer, bottom = frame("footer", True)
        bottom.addWidget(label("Araştırma prototipi", "muted"))
        bottom.addStretch()
        self.status = label("Görüntü bekleniyor", "muted")
        bottom.addWidget(self.status)
        layout.addWidget(footer)

        self.viewer.scale_changed.connect(
            lambda scale: self.zoom_readout.setText(f"%{scale * 100:.0f}"))
        self.viewer.clicked.connect(self.select_at)
        self.list.currentRowChanged.connect(self.update_selection)
        self.markers.toggled.connect(lambda: self.update_selection(self.list.currentRow()))
        self.apply_theme(self.settings.value("theme", "Koyu"))
        self.crop.installEventFilter(self)
        self.open_shortcut = QShortcut(QKeySequence.StandardKey.Open, self)
        self.open_shortcut.activated.connect(self.open_dialog)
        self.update_controls()
        self.update_selection(-1)

    def button(self, layout, text, callback, role="", icon=None):
        button = QPushButton(text)
        button.setObjectName(role)
        if icon is not None:
            button.setIcon(self.style().standardIcon(icon))
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def apply_theme(self, theme):
        if theme not in PALETTES:
            theme = "Koyu"
        self.theme_buttons[theme].setChecked(True)
        self.setStyleSheet(stylesheet(theme))
        self.viewer.setBackgroundBrush(QColor(PALETTES[theme][0]))
        self.settings.setValue("theme", theme)

    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Panoramik görüntü aç", "", "Görüntüler (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if path:
            self.open_image(path)

    def open_image(self, path):
        if self.analysis is not None:
            return False
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        image = reader.read()
        if image.isNull():
            QMessageBox.warning(self, "Görüntü açılamadı",
                                "Dosya okunamadı. Desteklenen ve geçerli bir görüntü seçin.")
            return False
        self.detections = ()
        self.list.clear()
        self.image = QPixmap.fromImage(image)
        self.viewer.set_image(self.image)
        self.image_note.setText(f"{Path(path).name} · {image.width()} × {image.height()} px")
        self.status.setText("Analize hazır")
        self.update_controls()
        self.update_selection(-1)
        return True

    def update_controls(self):
        for control in (self.zoom_out, self.zoom_in, self.fit_button):
            control.setEnabled(not self.image.isNull())
        idle = self.analysis is None
        self.open_button.setEnabled(idle)
        self.open_shortcut.setEnabled(idle)
        self.analyze.setEnabled(idle and not self.image.isNull())

    def analyze_image(self):
        if self.image.isNull() or self.analysis is not None:
            return
        self.detections = ()
        self.list.clear()
        self.update_selection(-1)
        self.status.setText("Dişler analiz ediliyor…")
        self.analysis = AnalysisThread(self.image.toImage(), self.detector, self)
        self.analysis.succeeded.connect(self.show_detections)
        self.analysis.failed.connect(self.show_analysis_error)
        self.analysis.finished.connect(self.analysis_finished)
        self.update_controls()
        self.analysis.start()

    def show_detections(self, detections):
        self.detections = detections
        counts = Counter(item.tooth for item in detections)
        for item in detections:
            repeated = "  ·  Tekrarlanan FDI" if counts[item.tooth] > 1 else ""
            self.list.addItem(f"Diş {item.tooth}  ·  Skor {item.confidence:.2f}{repeated}")
        if detections:
            self.list.setCurrentRow(0)
        self.status.setText(f"{len(detections)} kutu · {len(counts)} farklı FDI"
                            if detections else "Diş tespit edilemedi")

    def show_analysis_error(self, message):
        self.status.setText("Analiz tamamlanamadı")
        dialog = QMessageBox(QMessageBox.Icon.Warning, "Analiz tamamlanamadı",
                             "Diş modeli bu görüntüde çalıştırılamadı.", parent=self)
        dialog.setDetailedText(message)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def analysis_finished(self):
        self.analysis.deleteLater()
        self.analysis = None
        self.update_controls()

    def closeEvent(self, event):
        if self.analysis is not None:
            self.status.setText("Pencereyi kapatmadan önce analizin bitmesini bekleyin.")
            event.ignore()
            return
        super().closeEvent(event)

    def select_at(self, point):
        if not self.markers.isChecked():
            return
        matches = [(index, item.confidence) for index, item in enumerate(self.detections)
                   if detection_rect(item).contains(point)]
        if matches:
            self.list.setCurrentRow(max(matches, key=lambda match: match[1])[0])

    def update_selection(self, index):
        selected = self.detections[index] if 0 <= index < len(self.detections) else None
        self.previous.setEnabled(selected is not None and index > 0)
        self.next.setEnabled(selected is not None and index + 1 < len(self.detections))
        self.markers.setEnabled(bool(self.detections))
        self.tooth.setText(f"Diş {selected.tooth}" if selected else "Diş seçilmedi")
        self.detail.setText(f"FDI {selected.tooth} · Model skoru {selected.confidence:.2f}" if selected else
                            "Seçili dişe ait görüntü burada gösterilir.")
        self.viewer.set_overlays(self.detections if self.markers.isChecked() else (), index)
        self.refresh_crop()

    def refresh_crop(self):
        index = self.list.currentRow()
        if not 0 <= index < len(self.detections):
            self.crop.setText("Diş yakın görünümü")
            return
        rect = detection_rect(self.detections[index])
        dx, dy = rect.width() * .32, rect.height() * .20
        area = rect.adjusted(-dx, -dy, dx, dy).toAlignedRect().intersected(self.image.rect())
        self.crop.setPixmap(self.image.copy(area).scaled(
            self.crop.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def eventFilter(self, watched, event):
        if watched is self.crop and event.type() == event.Type.Resize:
            self.refresh_crop()
        return super().eventFilter(watched, event)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
