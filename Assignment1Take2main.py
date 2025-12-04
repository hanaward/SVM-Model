import sys
import os
import joblib
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import datetime

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog, QVBoxLayout,
    QHBoxLayout, QPlainTextEdit, QComboBox, QTabWidget, QSplitter,
    QFrame, QMessageBox, QLineEdit
)
from PyQt5.QtGui import QPixmap, QImage, QTextCharFormat, QTextCursor
from PyQt5.QtCore import Qt 

from rose_model import RoseClassifier
from iris_model import IrisClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

class ImageClassifierApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(" Image Classifier System - Roses and Iris ")
        self.setGeometry(100, 100, 1200, 700)
        self.setStyleSheet("background-color: #f7faff;")

        self.model = None
        self.encoder = None
        self.dataset_loaded = False
        self.current_image = None


        # --- Left Side (Control Panel) ---
        self.model_selector = QComboBox()
        self.model_selector.addItems(["Select Model", "Rose Classifier", "Iris Classifier"])
        

        self.btn_load_dataset = QPushButton("Load Dataset")
        self.btn_train_model = QPushButton("Train Model")
        self.btn_optimize_model = QPushButton("Optimize Model")
        self.btn_load_model = QPushButton("Load Saved Model")
        self.btn_load_image = QPushButton("Load New Image")
        self.btn_verify = QPushButton("Verify Image")
        self.btn_evaluate = QPushButton("Evaluate Model")
        self.btn_help = QPushButton("Help / Info")

        self.style_buttons([
            self.btn_load_dataset, self.btn_train_model, self.btn_optimize_model,
            self.btn_load_model, self.btn_load_image, self.btn_verify,
            self.btn_evaluate, self.btn_help
        ])

        left_layout = QVBoxLayout()
        left_layout.addWidget(self.model_selector)
        left_layout.addSpacing(10)
        for btn in [self.btn_load_dataset, self.btn_train_model, self.btn_optimize_model,
                    self.btn_load_model, self.btn_load_image, self.btn_verify,
                    self.btn_evaluate, self.btn_help]:
            left_layout.addWidget(btn)
            left_layout.addSpacing(5)

        left_frame = QFrame()
        left_frame.setLayout(left_layout)
        left_frame.setFixedWidth(250)
        left_frame.setStyleSheet("background-color: #e0f7fa;")

        # --- Right Side (Terminal + Image Splitter) ---
        self.output_display = QPlainTextEdit()
        self.output_display.setReadOnly(True)
        self.output_display.setStyleSheet("""
            QPlainTextEdit {
                background-color: black;
                color: white;
                font-family: Consolas, monospace;
                font-size: 20px;
    }
""")


        self.image_label = QLabel(" No Image Loaded Yet")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid black; background-color: white; font-size: 18px; color: grey;")

        # --- Iris Input Widgets (Hidden initially) ---
        self.iris_input_widget = QWidget()
        iris_layout = QVBoxLayout()

        self.input_sepal_length = QLineEdit()
        self.input_sepal_width = QLineEdit()
        self.input_petal_length = QLineEdit()
        self.input_petal_width = QLineEdit()

        self.input_sepal_length.setPlaceholderText("Sepal Length (cm)")
        self.input_sepal_width.setPlaceholderText("Sepal Width (cm)")
        self.input_petal_length.setPlaceholderText("Petal Length (cm)")
        self.input_petal_width.setPlaceholderText("Petal Width (cm)")

        iris_layout.addWidget(self.input_sepal_length)
        iris_layout.addWidget(self.input_sepal_width)
        iris_layout.addWidget(self.input_petal_length)
        iris_layout.addWidget(self.input_petal_width)

        self.iris_input_widget.setLayout(iris_layout)
        self.iris_input_widget.hide()  # <<< Hide at startup

        from PyQt5.QtWidgets import QStackedWidget  # Make sure you import this

        self.terminal_image_splitter = QSplitter(Qt.Horizontal)
        self.terminal_image_splitter.addWidget(self.output_display)

        # Create a stacking widget
        self.right_panel = QStackedWidget()
        self.right_panel.addWidget(self.image_label)         # index 0
        self.right_panel.addWidget(self.iris_input_widget)    # index 1
        self.terminal_image_splitter.addWidget(self.right_panel)

        self.terminal_image_splitter.setHandleWidth(8)
        self.terminal_image_splitter.setStyleSheet("""
            QSplitter::handle {
                background-color: #4fc3f7;
                border: 1px solid #0288d1;
            }
            QSplitter::handle:hover {
                background-color: #0288d1;
            }
        """)
        self.terminal_image_splitter.setSizes([500, 700])


        # --- Graph Tab Content ---
        self.graph_tab_widget = QWidget()
        graph_tab_layout = QVBoxLayout()

        self.graph_selector = QComboBox()
        self.graph_selector.addItems([
            "Select Graph Type",
            "Confusion Matrix (Rose)",
            "Precision/Recall/F1 (Rose)",
            "Confidence Graph (Rose)",
            "Learning Curve (Rose)",
            "Confusion Matrix (Color)",
            "Precision/Recall/F1 (Color)",
            "Confidence Graph (Color)",
            "Learning Curve (Color)"
        ])
        self.graph_selector.currentIndexChanged.connect(self.display_selected_graph)

        self.graph_label = QLabel()
        self.graph_label.setAlignment(Qt.AlignCenter)
        self.graph_label.setStyleSheet("border: 1px solid black; background-color: white;")
        self.graph_label.setScaledContents(True)


        graph_tab_layout.addWidget(self.graph_selector)
        graph_tab_layout.addWidget(self.graph_label)

        self.graph_tab_widget.setLayout(graph_tab_layout)

        # --- Tabs ---
        self.tabs = QTabWidget()
        self.tabs.addTab(self.terminal_image_splitter, " Terminal & Image")
        self.tabs.addTab(self.graph_tab_widget, " Evaluation Graphs")

        # --- Main Splitter (Left + Right Tabs) ---
        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.addWidget(left_frame)
        self.main_splitter.addWidget(self.tabs)
        self.main_splitter.setStretchFactor(0, 0)  # Left fixed
        self.main_splitter.setStretchFactor(1, 1)  # Right flexible
        self.main_splitter.setSizes([300, 900])

        # --- Set main layout ---
        main_layout = QHBoxLayout()
        main_layout.addWidget(self.main_splitter)
        self.setLayout(main_layout)

        # --- Button Connections ---
        self.model_selector.currentIndexChanged.connect(self.on_model_selected)
        self.btn_load_dataset.clicked.connect(self.load_dataset)
        self.btn_train_model.clicked.connect(self.train_model)
        self.btn_optimize_model.clicked.connect(self.optimize_model)
        self.btn_load_model.clicked.connect(self.load_saved_model)
        self.btn_load_image.clicked.connect(self.load_image)
        self.btn_verify.clicked.connect(self.verify_image)
        self.btn_evaluate.clicked.connect(self.evaluate_model)
        self.btn_help.clicked.connect(self.show_help)


    def style_buttons(self, buttons):
        for btn in buttons:
            btn.setStyleSheet("""
                QPushButton {
                    background-color: #4fc3f7;
                    border: none;
                    color: white;
                    padding: 10px;
                    font-size: 14px;
                    border-radius: 8px;
                }
                QPushButton:hover {
                    background-color: #039be5;
                }
            """)


    def append_colored_text(self, text, color="white"):
        cursor = self.output_display.textCursor()
        fmt = QTextCharFormat()
        fmt.setForeground(Qt.GlobalColor.__getattribute__(Qt, color.capitalize()))
        cursor.setCharFormat(fmt)
        cursor.insertText(text + "\n")
        self.output_display.setTextCursor(cursor)




    def load_dataset(self):
        model_choice = self.model_selector.currentText()

        if model_choice == "Rose Classifier":
            self.model = RoseClassifier()

            # --- Ask user to select the ONE rose_dataset folder ---
            rose_folder = QFileDialog.getExistingDirectory(self, "Select Folder containing Rose Dataset")
            if not rose_folder:
                QMessageBox.warning(self, "Warning", "Please select a valid rose dataset folder!")
                return

            self.dataset_loaded = self.model.load_data(rose_path=rose_folder)

            self.output_display.appendPlainText(" Rose dataset loaded successfully.")
            
        elif model_choice == "Iris Classifier":
            self.model = IrisClassifier()
            self.dataset_loaded = self.model.load_data()

            self.output_display.appendPlainText(" Iris dataset loaded successfully.")
            
        else:
            QMessageBox.warning(self, "Warning", " Please select a model first.")



    def train_model(self):
        if self.dataset_loaded:
            self.model.train()
            self.model.save_model()
            self.output_display.appendPlainText(" Model trained and saved.")

            # --- Add training timestamp ---
            now = datetime.datetime.now()
            timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
            self.output_display.appendPlainText(f" Training completed at: {timestamp_str}\n")
            self.output_display.appendPlainText("═══════════════════════════════════════════\n")
        else:
            QMessageBox.warning(self, "Warning", "Please load the dataset first!")

    def optimize_model(self):
        if self.dataset_loaded:
            self.model.optimize()
            self.model.save_model()
            self.output_display.appendPlainText(" Model optimized and saved.")

            # --- Add optimization timestamp ---
            now = datetime.datetime.now()
            timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
            self.output_display.appendPlainText(f" Optimization completed at: {timestamp_str}\n")
            self.output_display.appendPlainText("═══════════════════════════════════════════\n")
        else:
            QMessageBox.warning(self, "Warning", "Please load the dataset first!")


    def load_saved_model(self):
        model_choice = self.model_selector.currentText()
        if model_choice == "Rose Classifier":
            self.model = RoseClassifier()
            self.model.load_model()
            self.output_display.appendPlainText(" Rose model loaded.")
        elif model_choice == "Iris Classifier":
            self.model = IrisClassifier()
            self.model.load_model()
            self.output_display.appendPlainText(" Iris model loaded.")
        else:
            QMessageBox.warning(self, "Warning", "Please select a model first!")

    def load_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Load Image", "", "Images (*.png *.jpg *.bmp)", options=options)
        if file_path:
            pixmap = QPixmap(file_path)
            self.image_label.setPixmap(pixmap.scaled(500, 500, Qt.KeepAspectRatio))
            self.current_image = file_path
            self.output_display.appendPlainText("\n New Image Loaded.")
            self.output_display.appendPlainText(f"Path: {file_path}")
            self.output_display.appendPlainText("═══════════════════════════════════════════\n")


    def verify_image(self):
        if not self.model:
            QMessageBox.warning(self, "Warning", "Please load/train model first!")
            return

        selected_model = self.model_selector.currentText()

        if selected_model == "Rose Classifier":
            if not self.current_image:
                QMessageBox.warning(self, "Warning", "Please load an image first!")
                return
            prediction = self.model.predict(self.current_image)
            self.output_display.appendPlainText(f"🔎 Predicted class: {prediction}")
            self.output_display.appendPlainText("═══════════════════════════════════════════\n")

        elif selected_model == "Iris Classifier":
            # Read values from input boxes
            try:
                sepal_length = float(self.input_sepal_length.text())
                sepal_width = float(self.input_sepal_width.text())
                petal_length = float(self.input_petal_length.text())
                petal_width = float(self.input_petal_width.text())

                input_features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

                prediction_encoded = self.model.model.predict(input_features)
                prediction_species = self.model.encoder.inverse_transform(prediction_encoded)[0]
                self.output_display.appendPlainText(f"🔎 Predicted Iris Species: {prediction_species}")
                self.output_display.appendPlainText("═══════════════════════════════════════════\n")
            
            except ValueError:
                QMessageBox.warning(self, "Warning", " Please enter valid numbers for all fields.")

        else:
            QMessageBox.warning(self, "Warning", " Please select a model first.")




    def evaluate_model(self):
        if not self.model:
            QMessageBox.warning(self, "Warning", "Please load/train model first!")
            return
        
        self.output_display.clear()  # Clear previous output
        
        # --- Add timestamp ---
        now = datetime.datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
        self.output_display.appendPlainText(f" Evaluation Timestamp: {timestamp_str}\n")
        self.output_display.appendPlainText("═══════════════════════════════════════════\n")

        selected_model = self.model_selector.currentText()

        # Clear old graphs if needed
        for file in ["confusion_matrix.png", "precision_recall_f1.png", "learning_curve.png", "confidence_graph.png"]:
            if os.path.exists(file):
                os.remove(file)

        # --- Perform Evaluation ---
        if selected_model == "Rose Classifier":
            self.output_display.appendPlainText(" Evaluating Rose vs Not Rose...\n")
            rose_pred = self.model.rose_not_rose_model.predict(self.model.X_test)
            acc_rose = accuracy_score(self.model.y_rose_test, rose_pred)
            self.output_display.appendPlainText(f" Rose Detection Accuracy: {acc_rose:.2f}\n")
            self.output_display.appendPlainText(str(confusion_matrix(self.model.y_rose_test, rose_pred)))
            self.output_display.appendPlainText("\n" + classification_report(self.model.y_rose_test, rose_pred))

            # Color Detection (only on roses)
            self.output_display.appendPlainText("\n Evaluating Rose Color Classification...\n")

            X_test_roses = self.model.X_color_test
            y_true_colors = self.model.y_color_test

            if len(X_test_roses) == 0:
                self.output_display.appendPlainText(" No Rose samples found in test set. Skipping color evaluation.\n")
            else:
                color_preds = self.model.color_model.predict(X_test_roses)
                acc_color = accuracy_score(y_true_colors, color_preds)
                self.output_display.appendPlainText(f" Rose Color Prediction Accuracy: {acc_color:.2f}\n")
                self.output_display.appendPlainText(str(confusion_matrix(y_true_colors, color_preds)))
                self.output_display.appendPlainText("\n" + classification_report(
                    y_true_colors, color_preds, target_names=self.model.encoder_color.classes_
                ))

            # Also save graphs
            self.model.evaluate(save_path="evaluation_graph.png")

        elif selected_model == "Iris Classifier":
            self.output_display.appendPlainText(" Evaluating Iris Classifier...\n")
            self.model.evaluate(save_path="evaluation_graph.png")

        else:
            QMessageBox.warning(self, "Warning", " Please select a model first.")
            return

        # --- After graphs are saved: reload current selected graph ---
        self.display_selected_graph()

        # --- Optional: Automatically switch to Graph tab
        self.tabs.setCurrentIndex(1)

    def on_model_selected(self):
        selected_model = self.model_selector.currentText()
        self.graph_selector.clear()

        if selected_model == "Rose Classifier":
            self.graph_selector.addItems([
                "Select Graph Type",
                "Confusion Matrix (Rose)",
                "Precision/Recall/F1 (Rose)",
                "Confidence Graph (Rose)",
                "Learning Curve (Rose)",
                "Confusion Matrix (Color)",
                "Precision/Recall/F1 (Color)",
                "Confidence Graph (Color)",
                "Learning Curve (Color)"
            ])
            self.right_panel.setCurrentIndex(0)  # Show image viewer
            self.btn_load_image.show()
        elif selected_model == "Iris Classifier":
            self.graph_selector.addItems([
                "Select Graph Type",
                "Confusion Matrix (Iris Species)",
                "Precision/Recall/F1 (Iris Species)",
                "Confidence Graph (Iris Species)",
                "Learning Curve (Iris Species)"
            ])
            self.right_panel.setCurrentIndex(1)  # Show iris input fields
            self.btn_load_image.hide()
        else:
            self.graph_selector.addItem("Select Graph Type")
            self.right_panel.setCurrentIndex(0)
            self.btn_load_image.show()


    def display_selected_graph(self):
        selected_graph = self.graph_selector.currentText()
        selected_model = self.model_selector.currentText()

        if selected_graph == "Select Graph Type":
            self.graph_label.clear()
            return

        if selected_model == "Rose Classifier":
            graph_mapping = {
                "Confusion Matrix (Rose)": "confusion_matrix.png",
                "Precision/Recall/F1 (Rose)": "precision_recall_f1.png",
                "Confidence Graph (Rose)": "confidence_graph.png",
                "Learning Curve (Rose)": "learning_curve.png",
                "Confusion Matrix (Color)": "color_confusion_matrix.png",
                "Precision/Recall/F1 (Color)": "color_precision_recall_f1.png",
                "Confidence Graph (Color)": "color_confidence_graph.png",
                "Learning Curve (Color)": "color_learning_curve.png"
            }
        elif selected_model == "Iris Classifier":
            graph_mapping = {
                "Confusion Matrix (Iris Species)": "confusion_matrix.png",
                "Precision/Recall/F1 (Iris Species)": "precision_recall_f1.png",
                "Confidence Graph (Iris Species)": "confidence_graph.png",
                "Learning Curve (Iris Species)": "learning_curve.png"
            }
        else:
            self.graph_label.clear()
            return

        graph_file = graph_mapping.get(selected_graph)

        if graph_file and os.path.exists(graph_file):
            pixmap = QPixmap(graph_file)
            self.graph_label.setPixmap(pixmap.scaled(
                self.graph_label.width(), self.graph_label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))
        else:
            self.graph_label.setText("⚠️ Graph not found. Please evaluate first.")



    def show_help(self):
        help_text = (
            "🌟 How to Use:\n"
            "- Select Model\n"
            "- Load Dataset\n"
            "- Train Model or Load Saved Model\n"
            "- Load New Image\n"
            "- Verify Image\n"
            "- Evaluate Model\n"
            "\nGood Luck, Future Computer Vision Engineer! "
        )
        msg = QMessageBox(self)
        msg.setWindowTitle("Help / Info")
        msg.setText(help_text)
        msg.setIcon(QMessageBox.Information)
        msg.setStyleSheet("background-color: #d1f0ff; font-size: 14px;")
        msg.exec_()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ImageClassifierApp()
    window.show()
    sys.exit(app.exec_())
