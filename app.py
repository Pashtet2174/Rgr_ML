import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QApplication, QComboBox, QFileDialog, QFrame, QHBoxLayout,
    QLabel, QListWidget, QMainWindow, QMessageBox, QPushButton, QSlider, QVBoxLayout, QWidget)

CONFIDENCE_THRESHOLD = 0.25


class Worker(QThread):
    frame_ready = Signal(object, object, float, int, int)
    problem = Signal(str)
    ended = Signal()

    def __init__(self, model, source, mode):
        super().__init__()
        self.model, self.source, self.mode = model, source, mode
        self.running = True
        self.paused = False
        self.seek_to = None

    def run(self):
        capture = None
        try:
            if self.mode == 'Фото':
                raw = np.fromfile(self.source, dtype=np.uint8)
                picture = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if picture is None:
                    raise ValueError('Не удалось открыть изображение.')
            else:
                capture = cv2.VideoCapture(self.source)
                if not capture.isOpened():
                    raise ValueError('Не удалось открыть видео или камеру.')
                fps = capture.get(cv2.CAP_PROP_FPS) or 25
                if fps < 1 or fps > 240:
                    fps = 25
                total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if self.mode == 'Видео' else 0
            while self.running:
                if self.paused:
                    self.msleep(40)
                    continue
                start = time.monotonic()
                if capture is not None:
                    if self.seek_to is not None:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, self.seek_to)
                        self.seek_to = None
                    ok, picture = capture.read()
                    if not ok:
                        break
                result = self.model.predict(picture, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]
                detections = []
                if result.boxes is not None:
                    for box in result.boxes:
                        index = int(box.cls.item())
                        detections.append((str(result.names[index]), float(box.conf.item())))
                annotated = result.plot()
                elapsed = max(time.monotonic() - start, 0.001)
                position = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) if capture is not None else 0
                self.frame_ready.emit(annotated, detections, 1 / elapsed, position, total if capture is not None else 0)
                if self.mode == 'Фото':
                    break
                if self.mode == 'Видео':
                    self.msleep(max(0, int((1 / fps - elapsed) * 1000)))
        except Exception as exc:
            self.problem.emit(str(exc))
        finally:
            if capture is not None:
                capture.release()
            self.ended.emit()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = None
        self.worker = None
        self.source = None
        self.image = None
        self.setWindowTitle('Road Vision — распознавание дорожных знаков')
        self.resize(1320, 780)
        self.setMinimumSize(980, 600)
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(26, 22, 26, 22)
        outer.setSpacing(18)
        header = QHBoxLayout()
        brand = QVBoxLayout()
        title = QLabel('ROAD VISION')
        title.setObjectName('brand')
        subtitle = QLabel('Распознавание дорожных знаков')
        subtitle.setObjectName('muted')
        brand.addWidget(title)
        brand.addWidget(subtitle)
        header.addLayout(brand)
        header.addStretch()
        self.model_status = QLabel('Модель не загружена')
        self.model_status.setObjectName('muted')
        header.addWidget(self.model_status)
        self.model_button = QPushButton('Загрузить модель')
        self.model_button.setObjectName('primary')
        self.model_button.clicked.connect(self.load_model)
        header.addWidget(self.model_button)
        outer.addLayout(header)
        content = QHBoxLayout()
        content.setSpacing(16)
        outer.addLayout(content, 1)
        sidebar = QFrame()
        sidebar.setObjectName('card')
        sidebar.setFixedWidth(235)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(20, 22, 20, 20)
        side.setSpacing(12)
        heading = QLabel('Источник')
        heading.setObjectName('heading')
        side.addWidget(heading)
        self.mode = QComboBox()
        self.mode.addItems(['Фото', 'Видео', 'Веб-камера'])
        self.mode.currentTextChanged.connect(self.change_mode)
        side.addWidget(self.mode)
        self.choose = QPushButton('Выбрать фото')
        self.choose.clicked.connect(self.select_source)
        side.addWidget(self.choose)
        self.camera = QComboBox()
        for i in range(5):
            self.camera.addItem(f'Камера {i}', i)
        self.camera.hide()
        side.addWidget(self.camera)
        self.start_button = QPushButton('Распознать')
        self.start_button.setObjectName('primary')
        self.start_button.clicked.connect(self.start)
        side.addWidget(self.start_button)
        self.pause_button = QPushButton('Пауза')
        self.pause_button.clicked.connect(self.pause)
        self.pause_button.hide()
        side.addWidget(self.pause_button)
        self.stop_button = QPushButton('Остановить')
        self.stop_button.clicked.connect(self.stop)
        self.stop_button.hide()
        side.addWidget(self.stop_button)
        side.addStretch()
        self.device = QLabel('Устройство: ' + ('CUDA' if torch.cuda.is_available() else 'CPU'))
        self.device.setObjectName('muted')
        side.addWidget(self.device)
        content.addWidget(sidebar)
        center = QFrame()
        center.setObjectName('card')
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(18, 18, 18, 18)
        bar = QHBoxLayout()
        self.preview_title = QLabel('Просмотр · Фото')
        self.preview_title.setObjectName('heading')
        bar.addWidget(self.preview_title)
        bar.addStretch()
        self.fps_label = QLabel('')
        self.fps_label.setObjectName('muted')
        bar.addWidget(self.fps_label)
        center_layout.addLayout(bar)
        self.preview = QLabel('Выберите модель и изображение\nдля начала работы')
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setObjectName('preview')
        self.preview.setMinimumSize(320, 240)
        center_layout.addWidget(self.preview, 1)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderReleased.connect(self.seek)
        self.slider.hide()
        center_layout.addWidget(self.slider)
        content.addWidget(center, 1)
        results = QFrame()
        results.setObjectName('card')
        results.setFixedWidth(260)
        result_layout = QVBoxLayout(results)
        result_layout.setContentsMargins(20, 22, 20, 20)
        label = QLabel('Обнаружено')
        label.setObjectName('heading')
        result_layout.addWidget(label)
        self.count = QLabel('Объектов: 0')
        self.count.setObjectName('muted')
        result_layout.addWidget(self.count)
        self.list = QListWidget()
        result_layout.addWidget(self.list)
        content.addWidget(results)
        self.statusBar().showMessage('Выберите файл весов модели .pt')

    def load_model(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Выберите веса модели', '', 'Веса YOLO (*.pt)')
        if not path:
            return
        self.stop()
        try:
            model = YOLO(path)
            if model.task != 'detect':
                raise ValueError('Требуется модель обнаружения объектов (detect).')
            self.model = model
            self.model_status.setText(Path(path).name)
            self.statusBar().showMessage('Модель загружена')
        except Exception as exc:
            QMessageBox.critical(self, 'Ошибка загрузки модели', str(exc))

    def change_mode(self, mode):
        self.stop()
        self.source = None
        self.image = None
        self.list.clear()
        self.count.setText('Объектов: 0')
        self.fps_label.clear()
        self.preview.clear()
        self.preview.setText('Выберите источник для начала работы')
        self.preview_title.setText('Просмотр · ' + mode)
        self.choose.setVisible(mode != 'Веб-камера')
        self.choose.setText('Выбрать фото' if mode == 'Фото' else 'Выбрать видео')
        self.camera.setVisible(mode == 'Веб-камера')
        self.start_button.setText('Распознать' if mode == 'Фото' else 'Запустить')
        self.slider.setVisible(mode == 'Видео')
        self.slider.setValue(0)

    def select_source(self):
        mode = self.mode.currentText()
        filters = 'Изображения (*.jpg *.jpeg *.png *.bmp *.webp)' if mode == 'Фото' else 'Видео (*.mp4 *.avi *.mov *.mkv *.m4v)'
        path, _ = QFileDialog.getOpenFileName(self, 'Выберите файл', '', filters)
        if path:
            self.stop()
            self.source = path
            self.statusBar().showMessage('Выбрано: ' + path)
            if mode == 'Фото':
                data = np.fromfile(path, dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is not None:
                    self.show_frame(img, [], 0, 0, 0)

    def start(self):
        if self.worker and self.worker.isRunning():
            return
        if self.model is None:
            QMessageBox.information(self, 'Модель', 'Сначала загрузите веса модели .pt')
            return
        mode = self.mode.currentText()
        source = self.camera.currentData() if mode == 'Веб-камера' else self.source
        if source is None:
            QMessageBox.information(self, 'Источник', 'Сначала выберите файл.')
            return
        self.worker = Worker(self.model, source, mode)
        self.worker.frame_ready.connect(self.show_frame)
        self.worker.problem.connect(lambda message: QMessageBox.warning(self, 'Ошибка обработки', message))
        self.worker.ended.connect(self.finished)
        self.start_button.setEnabled(False)
        self.model_button.setEnabled(False)
        self.choose.setEnabled(False)
        self.mode.setEnabled(False)
        self.camera.setEnabled(False)
        self.stop_button.setVisible(mode != 'Фото')
        self.pause_button.setVisible(mode == 'Видео')
        self.worker.start()
        self.statusBar().showMessage('Идёт обработка')

    def show_frame(self, frame, detections, fps, position, total):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        self.image = QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()
        self.update_preview()
        self.list.clear()
        for name, confidence in detections:
            self.list.addItem(f'{name}   ·   {confidence:.0%}')
        self.count.setText(f'Объектов: {len(detections)}')
        self.fps_label.setText(f'{fps:.1f} кадр/с' if self.mode.currentText() != 'Фото' and fps else '')
        if total > 0 and not self.slider.isSliderDown():
            self.slider.setRange(0, total - 1)
            self.slider.setValue(min(position, total - 1))

    def update_preview(self):
        if self.image is not None:
            self.preview.setPixmap(QPixmap.fromImage(self.image).scaled(self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_preview()

    def seek(self):
        if self.worker and self.worker.isRunning():
            self.worker.seek_to = self.slider.value()

    def pause(self):
        if self.worker and self.worker.isRunning():
            self.worker.paused = not self.worker.paused
            self.pause_button.setText('Продолжить' if self.worker.paused else 'Пауза')

    def stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.running = False
            self.worker.wait()
        self.finished()

    def finished(self):
        self.start_button.setEnabled(True)
        self.model_button.setEnabled(True)
        self.choose.setEnabled(True)
        self.mode.setEnabled(True)
        self.camera.setEnabled(True)
        self.pause_button.hide()
        self.pause_button.setText('Пауза')
        self.stop_button.hide()
        self.statusBar().showMessage('Готово')

    def closeEvent(self, event):
        self.stop()
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    app.setStyleSheet('''
        QWidget { font-family: "Segoe UI"; font-size: 13px; color: #23334c; background: #f3f6fb; }
        QFrame#card { background: white; border: 1px solid #e4eaf3; border-radius: 16px; }
        QFrame#card QLabel, QFrame#card QComboBox, QFrame#card QListWidget { background: transparent; }
        QLabel#brand { font-size: 22px; font-weight: 800; color: #2563eb; letter-spacing: 1px; }
        QLabel#heading { font-size: 16px; font-weight: 700; }
        QLabel#muted { color: #78889e; }
        QLabel#preview { background: #edf2f9; border: 1px solid #e1e9f4; border-radius: 12px; color: #8292a8; font-size: 15px; }
        QPushButton, QComboBox { background: #f4f7fc; border: 1px solid #dfe7f3; border-radius: 9px; padding: 11px; }
        QPushButton:hover { background: #e8effb; }
        QPushButton#primary { background: #3975ed; color: white; border: none; font-weight: 600; }
        QPushButton#primary:hover { background: #2863da; }
        QPushButton:disabled { background: #dce5f2; color: #98a7bb; }
        QListWidget { border: none; outline: none; }
        QListWidget::item { padding: 10px 4px; border-bottom: 1px solid #eef2f8; }
        QStatusBar { color: #78889e; }
    ''')
    window = Window()
    window.show()
    sys.exit(app.exec())
