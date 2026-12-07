import sys
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

CLASS_LABELS = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No tumor",
    "pituitary": "Pituitary tumor",
}

PERFORMANCE_ROWS = [
    ["Glioma", "0.9839", "0.9414", "0.9621", "324"],
    ["Meningioma", "0.9439", "0.9675", "0.9556", "400"],
    ["No tumor", "0.9975", "1.0000", "0.9988", "400"],
    ["Pituitary", "0.9802", "0.9875", "0.9839", "401"],
    ["Macro avg", "0.9764", "0.9741", "0.9751", "1525"],
    ["Weighted avg", "0.9760", "0.9757", "0.9757", "1525"],
]

CONFUSION_MATRIX = [
    [305, 19, 0, 0],
    [4, 387, 1, 8],
    [0, 0, 400, 0],
    [1, 4, 0, 396],
]

STYLE_SHEET = """
    QMainWindow,
    QDialog,
    QScrollArea,
    QWidget#root {
        background-color: #f3f7ef;
    }

    QWidget {
        color: #25382b;
        font-family: "Segoe UI";
        font-size: 14px;
    }

    QLabel#brand {
        color: #527d3d;
        font-size: 14px;
        font-weight: 700;
    }

    QLabel#title {
        color: #365b2d;
        font-size: 32px;
        font-weight: 700;
    }

    QLabel#subtitle {
        color: #64755d;
    }

    QFrame#card {
        background-color: #ffffff;
        border: 1px solid #cbdcc1;
        border-radius: 20px;
    }

    QLabel#preview {
        background-color: #edf3e8;
        color: #6d8163;
        border-radius: 12px;
    }

    QLabel#sectionTitle {
        color: #365b2d;
        font-size: 18px;
        font-weight: 600;
    }

    QLabel#result {
        color: #416c35;
        font-size: 28px;
        font-weight: 700;
    }

    QLabel#accuracy {
        color: #416c35;
        font-size: 20px;
        font-weight: 700;
    }

    QPushButton {
        background-color: #82b366;
        color: #172b12;
        border: 2px solid transparent;
        border-radius: 10px;
        padding: 14px 20px;
        font-weight: 700;
    }

    QPushButton:hover {
        background-color: #a7c993;
    }

    QPushButton:pressed {
        background-color: #6f9c55;
    }

    QPushButton:focus {
        border: 2px solid #416c35;
    }

    QPushButton:disabled {
        background-color: #e0e8da;
        color: #6f7e68;
    }

    QPushButton#secondaryButton {
        background-color: #e7efdf;
        color: #365b2d;
        border: 1px solid #c3d6b5;
    }

    QPushButton#secondaryButton:hover {
        background-color: #d7e6cb;
    }

    QProgressBar {
        background-color: #e4edde;
        border: none;
        border-radius: 4px;
    }

    QProgressBar::chunk {
        background-color: #82b366;
        border-radius: 4px;
    }

    QTableWidget {
        background-color: #ffffff;
        alternate-background-color: #f1f6ed;
        color: #25382b;
        gridline-color: #d7e3ce;
        border: 1px solid #cbdcc1;
        font-size: 13px;
    }

    QTableWidget::item {
        padding: 4px;
    }

    QHeaderView::section {
        background-color: #6c855f;
        color: #ffffff;
        border: none;
        padding: 7px;
        font-size: 13px;
        font-weight: 600;
    }

    QTableCornerButton::section {
        background-color: #6c855f;
        border: none;
    }

    QLabel#footer {
        color: #6f7e68;
        font-size: 12px;
    }

    QScrollBar:vertical {
        background-color: #edf3e8;
        width: 10px;
        margin: 0;
    }

    QScrollBar::handle:vertical {
        background-color: #aac597;
        min-height: 30px;
        border-radius: 5px;
    }

    QScrollBar::add-line:vertical,
    QScrollBar::sub-line:vertical {
        height: 0;
    }

    QScrollBar::add-page:vertical,
    QScrollBar::sub-page:vertical {
        background: none;
    }
"""


class PredictionThread(QThread):
    result_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, image_path, predictor=None, parent=None):
        super().__init__(parent)

        self.image_path = image_path
        self.predictor = predictor

    def run(self):
        try:
            if self.predictor is None:
                from predictor import Predictor

                self.predictor = Predictor()

            result = self.predictor.predict(self.image_path)
            self.result_ready.emit(result)

        except (OSError, ValueError, RuntimeError, ImportError) as error:
            self.error_occurred.emit(str(error))


class PerformanceDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.setWindowTitle("Model performance")
        self.resize(880, 780)
        self.setMinimumSize(720, 600)

        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(16, 16, 16, 16)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer_layout.addWidget(scroll)

        root = QWidget()
        root.setObjectName("root")
        scroll.setWidget(root)

        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(16)

        title = QLabel("Model performance")
        title.setObjectName("sectionTitle")
        layout.addWidget(title)

        scope = QLabel("Selected test set — 1,525 images")
        scope.setObjectName("subtitle")
        scope.setWordWrap(True)
        layout.addWidget(scope)

        accuracy = QLabel("Overall accuracy: 97.57%")
        accuracy.setObjectName("accuracy")
        layout.addWidget(accuracy)

        metrics_title = QLabel("Classification report")
        metrics_title.setObjectName("sectionTitle")
        layout.addWidget(metrics_title)

        self.metrics_table = QTableWidget(
            len(PERFORMANCE_ROWS),
            5,
        )
        self.metrics_table.setHorizontalHeaderLabels(
            [
                "Class / Metric",
                "Precision",
                "Recall",
                "F1-score",
                "Support",
            ]
        )

        self.configure_table(self.metrics_table, row_height=34)
        self.metrics_table.verticalHeader().setVisible(False)
        self.metrics_table.setAlternatingRowColors(True)

        for row_index, row in enumerate(PERFORMANCE_ROWS):
            for column_index, value in enumerate(row):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                self.metrics_table.setItem(
                    row_index,
                    column_index,
                    item,
                )

        self.metrics_table.setFixedHeight(
            self.metrics_table.horizontalHeader().height()
            + len(PERFORMANCE_ROWS) * 34
            + 4
        )
        layout.addWidget(self.metrics_table)

        matrix_title = QLabel("Confusion matrix")
        matrix_title.setObjectName("sectionTitle")
        layout.addWidget(matrix_title)

        matrix_note = QLabel("Rows: actual class | Columns: predicted class")
        matrix_note.setObjectName("subtitle")
        matrix_note.setWordWrap(True)
        layout.addWidget(matrix_note)

        labels = [
            "Glioma",
            "Meningioma",
            "No tumor",
            "Pituitary",
        ]

        self.matrix_table = QTableWidget(4, 4)
        self.matrix_table.setHorizontalHeaderLabels(labels)
        self.matrix_table.setVerticalHeaderLabels(labels)

        self.configure_table(self.matrix_table, row_height=40)
        self.matrix_table.verticalHeader().setMinimumWidth(110)

        for row_index, row in enumerate(CONFUSION_MATRIX):
            for column_index, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

                if row_index == column_index:
                    item.setBackground(QColor("#6c855f"))
                    item.setForeground(QColor("#ffffff"))
                elif value > 0:
                    item.setBackground(QColor("#edf3e8"))

                self.matrix_table.setItem(
                    row_index,
                    column_index,
                    item,
                )

        self.matrix_table.setFixedHeight(
            self.matrix_table.horizontalHeader().height() + 4 * 40 + 4
        )
        layout.addWidget(self.matrix_table)

        summary = QLabel("Correct predictions: 1,488 | Incorrect predictions: 37")
        summary.setObjectName("subtitle")
        summary.setWordWrap(True)
        layout.addWidget(summary)

        layout.addStretch()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        outer_layout.addWidget(buttons)

    @staticmethod
    def configure_table(table, row_height):
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        table.setWordWrap(False)

        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.horizontalHeader().setMinimumSectionSize(90)
        table.horizontalHeader().setFixedHeight(38)

        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        table.verticalHeader().setDefaultSectionSize(row_height)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.image_path = None
        self.original_pixmap = None
        self.predictor = None
        self.worker = None

        self.setWindowTitle("NeuroVision")
        self.resize(1150, 850)
        self.setMinimumSize(850, 720)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.setCentralWidget(scroll)

        root = QWidget()
        root.setObjectName("root")
        scroll.setWidget(root)

        layout = QVBoxLayout(root)
        layout.setContentsMargins(36, 28, 36, 28)
        layout.setSpacing(18)

        header = QHBoxLayout()

        brand = QLabel("NEUROVISION")
        brand.setObjectName("brand")
        header.addWidget(brand)
        header.addStretch()

        self.performance_button = QPushButton("Model performance")
        self.performance_button.setObjectName("secondaryButton")
        self.performance_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.performance_button.clicked.connect(self.show_performance)
        header.addWidget(self.performance_button)

        layout.addLayout(header)

        title = QLabel("Brain MRI Classification")
        title.setObjectName("title")
        title.setWordWrap(True)
        layout.addWidget(title)

        subtitle = QLabel("Upload an MRI image to explore the model prediction.")
        subtitle.setObjectName("subtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        content = QHBoxLayout()
        content.setSpacing(24)
        layout.addLayout(content, stretch=1)

        image_card = QFrame()
        image_card.setObjectName("card")

        image_layout = QVBoxLayout(image_card)
        image_layout.setContentsMargins(20, 20, 20, 20)
        image_layout.setSpacing(16)

        self.preview = QLabel("No image selected")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(280, 320)
        self.preview.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Expanding,
        )
        self.preview.setObjectName("preview")
        image_layout.addWidget(self.preview, stretch=1)

        self.file_label = QLabel("JPG / JPEG / PNG")
        self.file_label.setWordWrap(True)
        self.file_label.setObjectName("subtitle")
        image_layout.addWidget(self.file_label)

        self.upload_button = QPushButton("Choose MRI image")
        self.upload_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.upload_button.clicked.connect(self.select_image)
        image_layout.addWidget(self.upload_button)

        content.addWidget(image_card, stretch=1)

        result_card = QFrame()
        result_card.setObjectName("card")

        result_layout = QVBoxLayout(result_card)
        result_layout.setContentsMargins(28, 28, 28, 28)
        result_layout.setSpacing(16)

        result_heading = QLabel("Prediction")
        result_heading.setObjectName("sectionTitle")
        result_layout.addWidget(result_heading)

        self.result_label = QLabel("Waiting for an image")
        self.result_label.setObjectName("result")
        self.result_label.setWordWrap(True)
        result_layout.addWidget(self.result_label)

        self.confidence_label = QLabel("Model confidence will appear here.")
        self.confidence_label.setWordWrap(True)
        self.confidence_label.setObjectName("subtitle")
        result_layout.addWidget(self.confidence_label)

        self.probability_bars = {}
        self.probability_labels = {}

        for class_name, display_name in CLASS_LABELS.items():
            row = QHBoxLayout()

            label = QLabel(display_name)
            value = QLabel("--")
            value.setAlignment(Qt.AlignmentFlag.AlignRight)

            row.addWidget(label)
            row.addStretch()
            row.addWidget(value)
            result_layout.addLayout(row)

            bar = QProgressBar()
            bar.setRange(0, 10000)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(8)
            result_layout.addWidget(bar)

            self.probability_labels[class_name] = value
            self.probability_bars[class_name] = bar

        result_layout.addStretch()

        self.analyze_button = QPushButton("Analyze image")
        self.analyze_button.setEnabled(False)
        self.analyze_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.analyze_button.clicked.connect(self.analyze_image)
        result_layout.addWidget(self.analyze_button)

        self.status_label = QLabel("Choose an image to begin.")
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("subtitle")
        result_layout.addWidget(self.status_label)

        content.addWidget(result_card, stretch=1)

        footer = QLabel(
            "Research demonstration. Confidence is a model score, "
            "not a medical diagnosis."
        )
        footer.setWordWrap(True)
        footer.setObjectName("footer")
        layout.addWidget(footer)

    def show_performance(self):
        dialog = PerformanceDialog(self)
        dialog.exec()

    def reset_probabilities(self):
        for class_name in CLASS_LABELS:
            self.probability_bars[class_name].setValue(0)
            self.probability_labels[class_name].setText("--")

    def select_image(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Choose MRI image",
            "",
            "Images (*.png *.jpg *.jpeg)",
        )

        if not filename:
            return

        pixmap = QPixmap(filename)

        if pixmap.isNull():
            self.status_label.setText("Unable to read the selected image.")
            return

        self.image_path = filename
        self.original_pixmap = pixmap

        self.file_label.setText(
            f"{Path(filename).name} | {pixmap.width()} x {pixmap.height()}"
        )
        self.result_label.setText("Ready to analyze")
        self.confidence_label.setText("Click Analyze image to continue.")
        self.status_label.setText("Image selected.")
        self.analyze_button.setEnabled(True)

        self.reset_probabilities()
        self.update_preview()

    def update_preview(self):
        if self.original_pixmap is not None:
            self.preview.setPixmap(
                self.original_pixmap.scaled(
                    self.preview.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

    def analyze_image(self):
        if not self.image_path:
            return

        if self.worker is not None and self.worker.isRunning():
            return

        self.upload_button.setEnabled(False)
        self.analyze_button.setEnabled(False)
        self.performance_button.setEnabled(False)
        self.analyze_button.setText("Analyzing...")

        self.result_label.setText("Analyzing...")
        self.confidence_label.setText("")
        self.status_label.setText("Loading the model and processing the image...")
        self.reset_probabilities()

        self.worker = PredictionThread(
            self.image_path,
            predictor=self.predictor,
            parent=self,
        )
        self.worker.result_ready.connect(self.show_prediction)
        self.worker.error_occurred.connect(self.show_prediction_error)
        self.worker.finished.connect(self.prediction_finished)
        self.worker.start()

    def show_prediction(self, result):
        self.result_label.setText(CLASS_LABELS[result["class_name"]])
        self.confidence_label.setText(f"Model confidence: {result['confidence']:.2%}")

        for class_name, probability in zip(
            CLASS_LABELS,
            result["probabilities"],
        ):
            self.probability_labels[class_name].setText(f"{probability:.2%}")
            self.probability_bars[class_name].setValue(round(probability * 10000))

        self.status_label.setText("Analysis completed.")

    def show_prediction_error(self, message):
        self.result_label.setText("Analysis failed")
        self.confidence_label.setText("")
        self.status_label.setText(message)

    def prediction_finished(self):
        completed_worker = self.worker

        if completed_worker is None:
            return

        self.predictor = completed_worker.predictor
        self.worker = None

        self.upload_button.setEnabled(True)
        self.analyze_button.setEnabled(self.image_path is not None)
        self.performance_button.setEnabled(True)
        self.analyze_button.setText("Analyze image")

        completed_worker.deleteLater()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_preview()

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            self.status_label.setText(
                "Please wait for analysis to finish before closing."
            )
            event.ignore()
            return

        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE_SHEET)

    icon_path = Path(__file__).resolve().parent / "assets" / "app.ico"
    app.setWindowIcon(QIcon(str(icon_path)))

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
