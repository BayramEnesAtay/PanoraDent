import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app_desktop import MainWindow, detection_rect
from tooth_detector import FDI_CODES, ToothDetection, ToothDetector


TEST_IMAGE = Path(__file__).parent / "assets" / "demo-panorama.png"
SAMPLE_DETECTIONS = (
    ToothDetection("36", .91, (1130, 480, 1240, 690)),
    ToothDetection("46", .82, (500, 480, 620, 690)),
)


class TestDetector:
    def predict(self, image):
        assert image.mode == "RGB"
        return SAMPLE_DETECTIONS


class DesktopFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setStyle("Fusion")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.settings = QSettings(str(Path(temp.name) / "test.ini"), QSettings.Format.IniFormat)
        self.window = MainWindow(self.settings, TestDetector())
        self.addCleanup(self.window.close)
        self.window.show()
        self.app.processEvents()

    def run_analysis(self, path=TEST_IMAGE):
        self.assertFalse(self.window.analyze.isEnabled())
        self.assertTrue(self.window.open_image(path))
        QTest.mouseClick(self.window.analyze, Qt.MouseButton.LeftButton)
        self.assertIn("analiz ediliyor", self.window.status.text())
        self.assertFalse(self.window.open_button.isEnabled())
        self.assertFalse(self.window.analyze.isEnabled())
        deadline = time.monotonic() + 90
        while self.window.analysis is not None and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.02)
        self.assertIsNone(self.window.analysis)
        self.assertTrue(self.window.analyze.isEnabled())

    def test_selection_detail_and_markers(self):
        self.run_analysis()
        self.assertEqual(self.window.list.count(), 2)
        self.assertEqual(self.window.tooth.text(), "Diş 36")
        self.assertFalse(self.window.crop.pixmap().isNull())
        QTest.mouseClick(self.window.next, Qt.MouseButton.LeftButton)
        self.assertEqual(self.window.tooth.text(), "Diş 46")
        QTest.mouseClick(self.window.previous, Qt.MouseButton.LeftButton)
        self.assertEqual(self.window.tooth.text(), "Diş 36")
        target = detection_rect(self.window.detections[1]).center()
        QTest.mouseClick(self.window.viewer.viewport(), Qt.MouseButton.LeftButton,
                         pos=self.window.viewer.mapFromScene(target))
        self.assertEqual(self.window.tooth.text(), "Diş 46")
        self.window.markers.setChecked(False)
        self.assertFalse(self.window.viewer.overlays)
        self.window.markers.setChecked(True)
        self.assertEqual(len(self.window.viewer.overlays), 2)

    def test_new_image_clears_results_and_zoom_works(self):
        self.run_analysis()
        with patch("app_desktop.QFileDialog.getOpenFileName", return_value=(str(TEST_IMAGE), "")):
            QTest.mouseClick(self.window.open_button, Qt.MouseButton.LeftButton)
        self.assertEqual(self.window.list.count(), 0)
        self.assertTrue(self.window.analyze.isEnabled())
        self.assertFalse(self.window.viewer.overlays)
        self.assertTrue(self.window.crop.pixmap().isNull())
        zoom = self.window.viewer.transform().m11()
        QTest.mouseClick(self.window.zoom_in, Qt.MouseButton.LeftButton)
        self.assertGreater(self.window.viewer.transform().m11(), zoom)
        self.assertEqual(self.window.zoom_readout.text(), f"%{zoom * 120:.0f}")
        QTest.mouseClick(self.window.fit_button, Qt.MouseButton.LeftButton)
        self.assertAlmostEqual(self.window.viewer.transform().m11(), zoom)

    def test_invalid_file_preserves_open_image(self):
        self.run_analysis()
        prior = self.window.image.cacheKey()
        with patch("app_desktop.QMessageBox.warning") as warning:
            self.assertFalse(self.window.open_image(TEST_IMAGE.with_suffix(".missing")))
        warning.assert_called_once()
        self.assertEqual(self.window.image.cacheKey(), prior)
        self.assertEqual(self.window.list.count(), 2)

    def test_theme_survives_reopen_and_preserves_selection(self):
        self.run_analysis()
        self.window.resize(1440, 1024)
        for theme, filename in (("Koyu", "panoramik-koyu.png"), ("Açık", "panoramik-acik.png")):
            QTest.mouseClick(self.window.theme_buttons[theme], Qt.MouseButton.LeftButton)
            self.app.processEvents()
            self.assertEqual(self.window.tooth.text(), "Diş 36")
            capture = os.environ.get("PANORAMIK_CAPTURE_DIR")
            if capture:
                self.assertTrue(self.window.grab().save(str(Path(capture) / filename)))
        self.settings.sync()
        reopened = MainWindow(self.settings)
        self.addCleanup(reopened.close)
        self.assertTrue(reopened.theme_buttons["Açık"].isChecked())

    def test_fit_fills_one_axis_without_cropping_or_stretching(self):
        self.window.open_image(TEST_IMAGE)
        for width, height in ((940, 640), (1440, 1024)):
            self.window.resize(width, height)
            self.app.processEvents()
            view = self.window.viewer
            image = view.mapFromScene(view.sceneRect()).boundingRect()
            viewport = view.viewport().rect()
            self.assertLessEqual(image.width(), viewport.width() + 1)
            self.assertLessEqual(image.height(), viewport.height() + 1)
            self.assertLessEqual(min(abs(image.width() - viewport.width()),
                                     abs(image.height() - viewport.height())), 1)
            self.assertEqual(view.transform().m11(), view.transform().m22())

    def test_empty_output(self):
        with patch.object(self.window.detector, "predict", return_value=()):
            self.run_analysis()
        self.assertEqual(self.window.status.text(), "Diş tespit edilemedi")
        self.assertEqual(self.window.list.count(), 0)
        self.assertFalse(self.window.markers.isEnabled())

    def test_missing_model_reports_error_and_allows_retry(self):
        self.window.detector = ToothDetector(TEST_IMAGE.with_suffix(".missing"))
        with self.assertLogs(level="ERROR"), patch("app_desktop.QMessageBox") as dialog:
            self.run_analysis()
        self.assertEqual(self.window.status.text(), "Analiz tamamlanamadı")
        dialog.return_value.open.assert_called_once()
        self.assertEqual(self.window.list.count(), 0)

    @unittest.skipUnless(os.environ.get("PANORAMIK_REAL_MODEL") == "1", "Ağırlık testi isteğe bağlı")
    def test_real_checkpoint_from_analysis_button(self):
        self.window.detector = ToothDetector()
        image = Path(os.environ.get("PANORAMIK_TEST_IMAGE", TEST_IMAGE))
        self.run_analysis(image)
        self.assertGreater(self.window.list.count(), 0, self.window.status.text())
        self.assertEqual(self.window.list.count(), len(self.window.viewer.overlays))
        self.assertFalse(self.window.crop.pixmap().isNull())
        for detection in self.window.detections:
            x1, y1, x2, y2 = detection.box
            self.assertIn(detection.tooth, FDI_CODES)
            self.assertTrue(0 <= x1 < x2 <= self.window.image.width())
            self.assertTrue(0 <= y1 < y2 <= self.window.image.height())
            self.assertTrue(0.25 <= detection.confidence <= 1)
        capture = os.environ.get("PANORAMIK_CAPTURE_DIR")
        if capture:
            self.assertTrue(self.window.grab().save(str(Path(capture) / "panoramik-model.png")))
        print(f"Gerçek ağırlık ile arayüz: {len(self.window.detections)} diş tespiti")


if __name__ == "__main__":
    unittest.main()
