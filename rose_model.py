import os
import joblib
import cv2
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, RandomizedSearchCV, learning_curve
from sklearn.decomposition import PCA
from skimage.transform import resize
from skimage.feature import hog, local_binary_pattern
from scipy.stats import uniform
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

class RoseClassifier:
    def __init__(self):
        self.rose_not_rose_model = None
        self.color_model = None
        self.encoder_color = LabelEncoder()
        self.encoder_rose = LabelEncoder()
        self.X = []
        self.y_rose = []   # 1 if rose, 0 if not rose
        self.y_color = []  # Red/Pink/Yellow/Mixed
        self.model = None
        self.encoder = LabelEncoder()
        self.X = []
        self.y = []
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None

    def extract_features(self, img):
        img_resized = cv2.resize(img, (64, 64))  # small size for faster HOG

        # HOG Features
        hog_features = hog(img_resized, pixels_per_cell=(8, 8), cells_per_block=(2, 2), channel_axis=-1)

        # Color Histogram Features
        hsv = cv2.cvtColor(img_resized, cv2.COLOR_RGB2HSV)
        hist_features = cv2.calcHist([hsv], [0,1,2], None, [8,8,8], [0,180,0,256,0,256]).flatten()

        # Combine both
        combined = np.hstack([hog_features, hist_features])
        return combined
    
    def augment_image(self, img):
        # Random horizontal flip
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)

        # Random slight rotation
        angle = np.random.uniform(-15, 15)
        (h, w) = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        # Random brightness adjustment
        factor = 1.0 + np.random.uniform(-0.2, 0.2)
        img = np.clip(img * factor, 0, 255).astype(np.uint8)

        return img



    
    def evaluate_rose_detection(self):
        print("🔵 Evaluating Rose vs Not Rose Model...")
        rose_pred = self.rose_not_rose_model.predict(self.X_test)

        acc_rose = accuracy_score(self.y_rose_test, rose_pred)
        print(f"🌹 Rose Detection Accuracy: {acc_rose:.2f}")

        cm = confusion_matrix(self.y_rose_test, rose_pred)
        report = classification_report(self.y_rose_test, rose_pred)

        print(cm)
        print(report)

        # Save report to text file
        with open("rose_detection_report.txt", "w") as f:
            f.write(f"Rose Detection Accuracy: {acc_rose:.2f}\n")
            f.write("Confusion Matrix:\n")
            f.write(np.array2string(cm))
            f.write("\n\nClassification Report:\n")
            f.write(report)
        print("📄 Rose Detection report saved to 'rose_detection_report.txt'.")

    def evaluate_color_detection(self):
        print("\n🟡 Evaluating Rose Color Model (only on Rose samples)...")
        rose_indices = (self.y_rose_test == 1)
        X_test_roses = self.X_test[rose_indices]
        y_true_colors = self.y_color_test[rose_indices]

        if len(X_test_roses) == 0:
            print("⚠️ No Rose samples found in test set. Skipping color evaluation.")
            return

        color_preds = self.color_model.predict(X_test_roses)
        y_true_colors_encoded = self.encoder_color.transform(y_true_colors)

        acc_color = accuracy_score(y_true_colors_encoded, color_preds)
        print(f"🎨 Rose Color Prediction Accuracy: {acc_color:.2f}")

        cm = confusion_matrix(y_true_colors_encoded, color_preds)
        report = classification_report(y_true_colors_encoded, color_preds, target_names=self.encoder_color.classes_)

        print(cm)
        print(report)

        # Save report to text file
        with open("color_detection_report.txt", "w") as f:
            f.write(f"Rose Color Detection Accuracy: {acc_color:.2f}\n")
            f.write("Confusion Matrix:\n")
            f.write(np.array2string(cm))
            f.write("\n\nClassification Report:\n")
            f.write(report)
        print("📄 Color Detection report saved to 'color_detection_report.txt'.")


    def load_data(self, rose_path):
        print("🔵 Loading Rose Dataset...")
        self.features = []
        self.labels = []

        rose_color_mapping = {
            'red': 'Red Rose',
            'yellow': 'Yellow Rose',
            'pink': 'Pink Rose',
            'mixed': 'Mixed Rose'
        }

        for subdir in os.listdir(rose_path):
            folder_path = os.path.join(rose_path, subdir)
            if not os.path.isdir(folder_path):
                continue

            for file in os.listdir(folder_path):
                if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    file_path = os.path.join(folder_path, file)

                    img = cv2.imread(file_path)
                    if img is None:
                        continue

                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                    features = self.extract_features(img_rgb)
                    self.features.append(features)

                    folder_lower = subdir.lower()
                    if any(color in folder_lower for color in rose_color_mapping.keys()):
                        for color in rose_color_mapping:
                            if color in folder_lower:
                                mapped_label = rose_color_mapping[color]
                                break
                    else:
                        mapped_label = 'Not Rose'

                    self.labels.append(mapped_label)

                    if mapped_label in ['Pink Rose', 'Mixed Rose', 'Red Rose']:
                        for _ in range(10):  # generate 10 augmentations
                            augmented = self.augment_image(img_rgb)
                            aug_features = self.extract_features(augmented)
                            self.features.append(aug_features)
                            self.labels.append(mapped_label)
                    elif mapped_label == 'Yellow Rose':
                        for _ in range(3):  # only 3 augmentations
                            augmented = self.augment_image(img_rgb)
                            aug_features = self.extract_features(augmented)
                            self.features.append(aug_features)
                            self.labels.append(mapped_label)


        print(f"✅ Total samples loaded (with augmentation): {len(self.features)}")
        return True


    def train(self):
        print("🔵 Starting RoseClassifier Full Training...")

        X = np.array(self.features)
        y_labels = np.array(self.labels)

        y_rose = np.array([0 if lbl == "Not Rose" else 1 for lbl in y_labels])
        y_color = np.array([
            lbl if lbl in ["Red Rose", "Pink Rose", "Yellow Rose", "Mixed Rose"] else "Unknown"
            for lbl in y_labels
        ])

        self.encoder_color.fit(["Mixed Rose", "Pink Rose", "Red Rose", "Yellow Rose"])
        y_color_encoded = self.encoder_color.transform([
            lbl if lbl in self.encoder_color.classes_ else "Mixed Rose"
            for lbl in y_color
        ])

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.pca = PCA(0.95)
        X_pca = self.pca.fit_transform(X_scaled)

        self.X_train, self.X_test, self.y_rose_train, self.y_rose_test = train_test_split(
            X_pca, y_rose, test_size=0.3, stratify=y_rose, random_state=42
        )
        self.X_color_train, self.X_color_test, self.y_color_train, self.y_color_test = train_test_split(
            X_pca, y_color_encoded, test_size=0.3, stratify=y_color_encoded, random_state=42
        )

        # --- Rose vs Not-Rose Model ---
        print("🌹 Training Rose vs Not Rose Model...")
        param_dist_binary = {
            'C': uniform(0.1, 10),
            'gamma': uniform(0.0001, 0.1),  # smaller gamma range
            'kernel': ['rbf']  # 🌟 Only RBF
        }
        search_binary = RandomizedSearchCV(
            SVC(class_weight='balanced'),
            param_distributions=param_dist_binary,
            n_iter=50,  # 🌟 More tries
            random_state=42,
            n_jobs=-1,
            cv=5,
            verbose=2
        )
        search_binary.fit(self.X_train, self.y_rose_train)
        self.rose_not_rose_model = search_binary.best_estimator_

        print(f"✅ Rose model test accuracy: {self.rose_not_rose_model.score(self.X_test, self.y_rose_test):.4f}")

        # --- Color Model ---
        print("🎨 Training Color Classification Model...")
        param_dist_color = {
            'C': uniform(0.1, 10),
            'gamma': uniform(0.0001, 0.1),
            'kernel': ['rbf']  # 🌟 Only RBF
        }
        search_color = RandomizedSearchCV(
            SVC(class_weight='balanced'),
            param_distributions=param_dist_color,
            n_iter=50,  # 🌟 More tries
            random_state=42,
            n_jobs=-1,
            cv=5,
            verbose=2
        )
        search_color.fit(self.X_color_train, self.y_color_train)
        self.color_model = search_color.best_estimator_

        print(f"✅ Color model test accuracy: {self.color_model.score(self.X_color_test, self.y_color_test):.4f}")
        print("🎯 Full Training Completed!")







    def optimize(self, mode='rose'):
        """
        mode: 'rose' or 'color'
        """
        from sklearn.model_selection import RandomizedSearchCV
        from scipy.stats import uniform
        from sklearn.svm import SVC

        param_dist = {
            'C': uniform(0.1, 10),
            'gamma': uniform(0.0001, 0.1),
            'kernel': ['rbf']  # Only RBF kernel
        }

        if mode == 'rose':
            print("🔵 Optimizing Rose vs Not-Rose Model...")
            search = RandomizedSearchCV(
                SVC(class_weight='balanced'),
                param_distributions=param_dist,
                n_iter=50,
                random_state=42,
                n_jobs=-1,
                cv=5,
                verbose=2
            )
            search.fit(self.X_train, self.y_rose_train)
            self.rose_not_rose_model = search.best_estimator_
            print(f"✅ Optimized Rose Model Accuracy: {self.rose_not_rose_model.score(self.X_test, self.y_rose_test):.4f}")

        elif mode == 'color':
            print("🟡 Optimizing Color Classification Model...")
            search = RandomizedSearchCV(
                SVC(class_weight='balanced'),
                param_distributions=param_dist,
                n_iter=50,
                random_state=42,
                n_jobs=-1,
                cv=5,
                verbose=2
            )
            search.fit(self.X_color_train, self.y_color_train)
            self.color_model = search.best_estimator_
            print(f"✅ Optimized Color Model Accuracy: {self.color_model.score(self.X_color_test, self.y_color_test):.4f}")
        else:
            raise ValueError("Invalid mode. Use 'rose' or 'color'.")

        
    def save_model(self):
        joblib.dump((self.rose_not_rose_model, self.color_model, self.encoder_color, self.encoder_rose), "rose_model.pkl")

    def load_model(self):
        self.rose_not_rose_model, self.color_model, self.encoder_color, self.encoder_rose = joblib.load("rose_model.pkl")

    def predict(self, image_path):
        img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        features = self.extract_features(img_rgb)
        features = np.array(features).reshape(1, -1)

        if self.scaler:
            features = self.scaler.transform(features)
        if self.pca:
            features = self.pca.transform(features)

        # 🌹 Step 1: Rose vs Not-Rose
        rose_pred = self.rose_not_rose_model.predict(features)

        if rose_pred[0] == 0:
            # Not a Rose
            return "Not Rose"
        else:
            # It is a Rose ➔ predict color
            color_pred = self.color_model.predict(features)
            color_label = self.encoder_color.inverse_transform(color_pred)
            return color_label[0]




    def evaluate(self, save_path=None):
        

        # --- 1. Predict first ---
        y_pred_rose = self.rose_not_rose_model.predict(self.X_test)
        y_pred_color = self.color_model.predict(self.X_color_test)

        # --- 2. Confusion Matrix (Rose/Not-Rose) ---
        cm_rose = confusion_matrix(self.y_rose_test, y_pred_rose, labels=[0,1])

        plt.figure(figsize=(8,6))
        sns.heatmap(cm_rose, annot=True, fmt="d", cmap='Blues',
                    xticklabels=["Not Rose", "Rose"],
                    yticklabels=["Not Rose", "Rose"])
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix - Rose vs Not Rose')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        plt.close()

        # --- 3. Precision / Recall / F1 - Rose ---
        report_rose = classification_report(self.y_rose_test, y_pred_rose, output_dict=True)

        rose_labels = [0, 1]  # numerical labels
        label_names = ["Not Rose", "Rose"]

        precision = [report_rose[str(label)]['precision'] for label in rose_labels]
        recall = [report_rose[str(label)]['recall'] for label in rose_labels]
        f1 = [report_rose[str(label)]['f1-score'] for label in rose_labels]

        x = np.arange(len(label_names))
        width = 0.25

        plt.figure(figsize=(10, 6))
        plt.bar(x - width, precision, width, label='Precision')
        plt.bar(x, recall, width, label='Recall')
        plt.bar(x + width, f1, width, label='F1-Score')
        plt.xticks(x, label_names, rotation=45)
        plt.legend()
        plt.title('Precision / Recall / F1-Score (Rose)')
        plt.tight_layout()
        plt.savefig('precision_recall_f1.png')
        plt.close()

        # --- 4. Confidence (Rose) ---
        y_probs_rose = self.rose_not_rose_model.decision_function(self.X_test)
        if len(y_probs_rose.shape) == 1:
            y_probs_rose = np.vstack([-y_probs_rose, y_probs_rose]).T

        max_confidences_rose = np.max(y_probs_rose, axis=1)

        class_confidences = {0: [], 1: []}

        for idx, true_label in enumerate(self.y_rose_test):
            class_confidences[true_label].append(max_confidences_rose[idx])

        avg_confidences = []
        for i in range(2):
            avg_conf = np.mean(class_confidences[i]) if class_confidences[i] else 0
            avg_confidences.append(avg_conf)

        plt.figure(figsize=(8,6))
        plt.bar(["Not Rose", "Rose"], avg_confidences, color=['gray', 'red'])
        plt.ylabel('Average Confidence')
        plt.title('Average Confidence (Rose vs Not-Rose)')
        plt.ylim(0, 1)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('confidence_graph.png')
        plt.close()

        # --- 5. Learning Curve (Rose) ---
        train_sizes, train_scores, test_scores = learning_curve(
            self.rose_not_rose_model, self.X_train, self.y_rose_train,
            train_sizes=np.linspace(0.1, 1.0, 10), cv=5, n_jobs=-1
        )
        train_scores_mean = np.mean(train_scores, axis=1)
        test_scores_mean = np.mean(test_scores, axis=1)

        plt.figure(figsize=(10,6))
        plt.plot(train_sizes, train_scores_mean, 'o-', label='Training Score')
        plt.plot(train_sizes, test_scores_mean, 'o-', label='Validation Score')
        plt.title('Learning Curve (Rose Detection)')
        plt.xlabel('Training Samples')
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('learning_curve.png')
        plt.close()

        # --- 6. Confusion Matrix (Color Model) ---
        cm_color = confusion_matrix(self.y_color_test, y_pred_color, labels=range(len(self.encoder_color.classes_)))

        plt.figure(figsize=(8,6))
        sns.heatmap(cm_color, annot=True, fmt="d", cmap='Oranges',
                    xticklabels=self.encoder_color.classes_,
                    yticklabels=self.encoder_color.classes_)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title('Confusion Matrix - Rose Colors')
        plt.tight_layout()
        plt.savefig('color_confusion_matrix.png')
        plt.close()

        # --- 7. Precision / Recall / F1 (Color) ---
        report_color = classification_report(self.y_color_test, y_pred_color, output_dict=True)

        color_labels = list(range(len(self.encoder_color.classes_)))
        color_names = list(self.encoder_color.classes_)

        precision = [report_color[str(label)]['precision'] for label in color_labels]
        recall = [report_color[str(label)]['recall'] for label in color_labels]
        f1 = [report_color[str(label)]['f1-score'] for label in color_labels]

        x = np.arange(len(color_names))

        plt.figure(figsize=(10, 6))
        plt.bar(x - 0.25, precision, 0.25, label='Precision')
        plt.bar(x, recall, 0.25, label='Recall')
        plt.bar(x + 0.25, f1, 0.25, label='F1-Score')
        plt.xticks(x, color_names, rotation=45)
        plt.legend()
        plt.title('Precision / Recall / F1-Score (Rose Colors)')
        plt.tight_layout()
        plt.savefig('color_precision_recall_f1.png')
        plt.close()

        # --- 8. Confidence (Color) ---
        y_probs_color = self.color_model.decision_function(self.X_color_test)
        if len(y_probs_color.shape) == 1:
            y_probs_color = np.vstack([-y_probs_color, y_probs_color]).T

        max_confidences_color = np.max(y_probs_color, axis=1)

        class_confidences = {i: [] for i in range(len(color_names))}

        for idx, true_label in enumerate(self.y_color_test):
            class_confidences[true_label].append(max_confidences_color[idx])

        avg_confidences_color = [np.mean(class_confidences[i]) if class_confidences[i] else 0 for i in range(len(color_names))]

        plt.figure(figsize=(10,6))
        plt.bar(color_names, avg_confidences_color, color=['purple', 'pink', 'red', 'gold'])
        plt.ylabel('Average Confidence')
        plt.title('Average Confidence per Rose Color')
        plt.ylim(0, 1)
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('color_confidence_graph.png')
        plt.close()

        # --- 9. Learning Curve (Color Model) ---
        train_sizes_color, train_scores_color, test_scores_color = learning_curve(
            self.color_model, self.X_color_train, self.y_color_train,
            train_sizes=np.linspace(0.1, 1.0, 10), cv=5, n_jobs=-1
        )
        train_scores_mean_color = np.mean(train_scores_color, axis=1)
        test_scores_mean_color = np.mean(test_scores_color, axis=1)

        plt.figure(figsize=(10,6))
        plt.plot(train_sizes_color, train_scores_mean_color, 'o-', label='Training Score')
        plt.plot(train_sizes_color, test_scores_mean_color, 'o-', label='Validation Score')
        plt.title('Learning Curve (Color Detection)')
        plt.xlabel('Training Samples')
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('color_learning_curve.png')
        plt.close()

        print("🎯 All evaluation graphs generated and saved!")






    def plot_confusion_matrix(self, cm):
        plt.figure(figsize=(6, 6))
        plt.imshow(cm, interpolation='nearest', cmap='Blues')
        plt.title("Confusion Matrix")
        plt.colorbar()
        plt.show()
