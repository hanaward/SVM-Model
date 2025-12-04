import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.model_selection import learning_curve
from scipy.stats import uniform
import matplotlib.pyplot as plt

class IrisClassifier:
    def __init__(self):
        self.model = None
        self.encoder = LabelEncoder()
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None

    def load_data(self, path=R"C:\Users\Wardah\OneDrive\Documents\Y3 SEM2\Computer Vision\Iris.csv"):
        df = pd.read_csv(path)
        df.columns = [col.strip() for col in df.columns]
        X = df.drop(["Id", "Species"], axis=1)
        y = df["Species"]
        self.encoder.fit(y)
        y = self.encoder.transform(y)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.25, random_state=42
        )
        return True

    def train(self):
        self.model = SVC(kernel='linear')
        self.model.fit(self.X_train, self.y_train)

    def optimize(self):
        param_dist = {
            'C': uniform(0.1, 10),
            'gamma': uniform(0.001, 0.1),
            'kernel': ['rbf', 'linear']
        }
        search = RandomizedSearchCV(SVC(), param_distributions=param_dist, n_iter=10, random_state=42, n_jobs=-1)
        search.fit(self.X_train, self.y_train)
        self.model = search.best_estimator_

    def save_model(self):
        joblib.dump((self.model, self.encoder), "iris_model.pkl")

    def load_model(self):
        self.model, self.encoder = joblib.load("iris_model.pkl")

    def predict(self, sample_path):
        df = pd.read_csv(sample_path)
        X_new = df.drop(["Id", "Species"], axis=1)
        y_pred = self.model.predict(X_new)
        return self.encoder.inverse_transform(y_pred)[0]

    def evaluate(self, save_path=None):
        y_pred = self.model.predict(self.X_test)
        y_probs = self.model.decision_function(self.X_test)

        if len(y_probs.shape) == 1:
            y_probs = np.vstack([-y_probs, y_probs]).T

        cm = confusion_matrix(self.y_test, y_pred)
        report = classification_report(self.y_test, y_pred, output_dict=True)
        acc = accuracy_score(self.y_test, y_pred)

        print("Accuracy:", acc)
        print("Classification Report:\n", classification_report(self.y_test, y_pred))

        labels = list(self.encoder.classes_)  # ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
        class_indices = list(range(len(labels)))  # [0, 1, 2]

        precision = [report[str(i)]['precision'] for i in class_indices]
        recall = [report[str(i)]['recall'] for i in class_indices]
        f1 = [report[str(i)]['f1-score'] for i in class_indices]


        # --- Confusion Matrix ---
        fig, ax = plt.subplots(figsize=(8, 6))
        cax = ax.imshow(cm, interpolation='nearest', cmap='Blues')
        fig.colorbar(cax)
        ax.set_title('Confusion Matrix')
        ax.set_xlabel('Predicted Labels')
        ax.set_ylabel('True Labels')
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=45)
        ax.set_yticklabels(labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        plt.close()

        # --- Precision/Recall/F1 ---
        fig, ax = plt.subplots(figsize=(8, 6))
        x = np.arange(len(labels))
        width = 0.25
        ax.bar(x - width, precision, width, label='Precision')
        ax.bar(x, recall, width, label='Recall')
        ax.bar(x + width, f1, width, label='F1-Score')
        ax.set_ylabel('Score')
        ax.set_title('Precision, Recall, F1-Score')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45)
        ax.legend()
        plt.tight_layout()
        plt.savefig("precision_recall_f1.png")
        plt.close()

        # --- 3. Confidence Graph (Iris Species) ---

        y_probs_iris = self.model.decision_function(self.X_test)
        if len(y_probs_iris.shape) == 1:
            y_probs_iris = np.vstack([-y_probs_iris, y_probs_iris]).T

        max_confidences_iris = np.max(y_probs_iris, axis=1)

        class_confidences = {}

        for idx, true_label in enumerate(self.y_test):
            if true_label not in class_confidences:
                class_confidences[true_label] = []
            class_confidences[true_label].append(max_confidences_iris[idx])

        avg_confidences = []
        species_names = list(self.encoder.classes_)  # ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']

        for i in range(len(species_names)):
            if i in class_confidences:
                avg_conf = np.mean(class_confidences[i])
            else:
                avg_conf = 0.0
            avg_confidences.append(avg_conf)

        x = np.arange(len(species_names))

        plt.figure(figsize=(8, 6))
        plt.bar(x, avg_confidences, color=['mediumseagreen', 'royalblue', 'orchid'])
        plt.xticks(x, species_names, rotation=45)
        plt.ylim(0, 1)
        plt.ylabel('Average Confidence')
        plt.title('Average Confidence (Iris Species)')
        plt.grid(axis='y')
        plt.tight_layout()
        plt.savefig('confidence_graph.png')  # this is the Iris graph
        plt.close()


        # --- Learning Curve ---
        train_sizes, train_scores, test_scores = learning_curve(
            self.model, self.X_train, self.y_train, cv=5, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10)
        )
        train_scores_mean = np.mean(train_scores, axis=1)
        test_scores_mean = np.mean(test_scores, axis=1)

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training Score")
        ax.plot(train_sizes, test_scores_mean, 'o-', color="g", label="Validation Score")
        ax.set_title('Learning Curve')
        ax.set_xlabel('Training Examples')
        ax.set_ylabel('Score')
        ax.legend(loc="best")
        ax.grid(True)
        plt.tight_layout()
        plt.savefig("learning_curve.png")
        plt.close()

        # --- Optional: Save overall "combined" plot if needed ---
        if save_path:
            # (Optional - if you want one big 2x2 graph saved for assignment report)
            fig, axs = plt.subplots(2, 2, figsize=(16, 12))

            # Replot things quickly just for this big combined figure (if you want)
            axs[0, 0].imshow(cm, interpolation='nearest', cmap='Blues')
            axs[0, 0].set_title('Confusion Matrix')
            axs[0, 0].set_xlabel('Predicted Labels')
            axs[0, 0].set_ylabel('True Labels')
            axs[0, 0].set_xticks(np.arange(len(labels)))
            axs[0, 0].set_yticks(np.arange(len(labels)))
            axs[0, 0].set_xticklabels(labels, rotation=45)
            axs[0, 0].set_yticklabels(labels)

            x = np.arange(len(labels))
            width = 0.25
            axs[0, 1].bar(x - width, precision, width, label='Precision')
            axs[0, 1].bar(x, recall, width, label='Recall')
            axs[0, 1].bar(x + width, f1, width, label='F1-Score')
            axs[0, 1].set_ylabel('Score')
            axs[0, 1].set_title('Precision, Recall, F1-Score')
            axs[0, 1].set_xticks(x)
            axs[0, 1].set_xticklabels(labels, rotation=45)
            axs[0, 1].legend()

            axs[1, 0].bar(labels, avg_confidences, color=['forestgreen', 'gold', 'mediumpurple'])
            axs[1, 0].set_title('Average Confidence per Iris Class')
            axs[1, 0].set_ylim([0, 1])
            axs[1, 0].set_ylabel('Confidence Score')

            axs[1, 1].plot(train_sizes, train_scores_mean, 'o-', color="r", label="Training Score")
            axs[1, 1].plot(train_sizes, test_scores_mean, 'o-', color="g", label="Validation Score")
            axs[1, 1].set_title('Learning Curve')
            axs[1, 1].set_xlabel('Training Examples')
            axs[1, 1].set_ylabel('Score')
            axs[1, 1].legend(loc="best")
            axs[1, 1].grid(True)

            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()
