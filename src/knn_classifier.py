"""
K-Nearest Neighbors classifier from scratch vs. scikit-learn, on the Wisconsin Breast Cancer dataset.
Author: Kokou Adje
"""

# Libraries importation
import numpy as numberPython
import pandas as panda
from sklearn.model_selection import train_test_split
from collections import Counter
# confusion_matrix, accuracy_score to evaluate performance of algorithm
from sklearn.metrics import confusion_matrix, accuracy_score
# built-in kNN classifier from scikit-learn
from sklearn.neighbors import KNeighborsClassifier
import matplotlib.pyplot as plot
# For datavisualization from matplotlib
import seaborn as seanbor


# Constructor initialization
class kNN_Classifier:
    def __init__(self, k=3):
        self.k = k
        self.data_normalized = None
        self.train_feature = None  # hold train feature
        self.test_feature = None  # hold test feature
        self.train_label = None  # hold train label
        self.test_label = None  # hold test label

    # Normalization with Min-Max normalization
    def normalize(self, data_from_file):
        # Get all column without last column for label
        feature = data_from_file.iloc[:, :-1]
        # Get last column for label
        label = data_from_file.iloc[:, -1]

        # Use Min-Max normalization
        normalized_feature = (feature - feature.min()) / (feature.max() - feature.min())

        # Add normalized feature to class labels
        self.data_normalized = panda.concat([normalized_feature, label], axis=1)
        return self.data_normalized

    # Splitting dataset into training (70%) and testing (30%)
    def train_test_split(self, testing_size=0.3, random_state=38):  # splitting testing to 30%
        if self.data_normalized is None:
            raise ValueError(" Normalization failed.")

        # Separate label from features
        feature = self.data_normalized.iloc[:, :-1]
        label = self.data_normalized.iloc[:, -1]

        # Split the dataset into training and testing sets
        self.train_feature, self.test_feature, self.train_label, self.test_label = train_test_split(
            feature, label, test_size=testing_size, random_state=random_state
        )

        return self.train_feature, self.test_feature, self.train_label, self.test_label

    # Compute Euclidean distance
    def euclidean_distance(self, vector1, vector2):
        return numberPython.sqrt(numberPython.sum((vector1 - vector2) ** 2))

    # Classification
    def classification(self, test_feature):
        prediction_array = []
        for current_test_point in test_feature.values:
            # distances from the current test point to all training samples
            distance = [self.euclidean_distance(current_test_point, train_sample) for train_sample in
                        self.train_feature.values]
            # indices of k nearest neighbor
            k_nearest_indice = numberPython.argsort(distance)[:self.k]
            # Getting corresponding label for the k nearest neighbor
            k_nearest_label = [self.train_label.values[l] for l in k_nearest_indice]
            # Find majority class among the neighbor
            most_common_label = Counter(k_nearest_label).most_common(1)[0][0]

            # Add predicted label
            prediction_array.append(most_common_label)

        return prediction_array

    def check_accuracy(self, test_label, predicted_label):
        accuracy = numberPython.sum(test_label == predicted_label) / len(test_label)
        return accuracy


# Plotting confusion matrix
def confusion_matrix_plotting(actual_label, predicted_label, k):
    confusionMatrice = confusion_matrix(actual_label, predicted_label)
    plot.figure(figsize=(6, 4))
    seanbor.heatmap(confusionMatrice, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=['Benign', 'Malignant'],
                    yticklabels=['Benign', 'Malignant'])
    plot.title(f'Confusion Matrix for k = {k}')
    plot.xlabel('Predicted')
    plot.ylabel('Actual')
    plot.show()


# Load the file or dataset
data_from_file = panda.read_csv('data/wdbc.data.mb.csv', header=None)
# Value of k
value_of_K = [3, 5, 7, 9]
custom_accuracie= {}
confusion_matrice = {}

# Loop through each value of k
for k in value_of_K:
    classifier_knn = kNN_Classifier(k=k)
    data_normalized = classifier_knn.normalize(data_from_file)
    train_feature, test_feature, train_label, test_label = classifier_knn.train_test_split()
    pred_label_custom = classifier_knn.classification(test_feature)
    check_accuracy_custom = classifier_knn.check_accuracy(test_label.values, pred_label_custom)
    custom_accuracie[k] = check_accuracy_custom
    confusion_matrix_plotting(test_label.values, pred_label_custom, k)
    confusion_matrice[k] = confusion_matrix(test_label.values, pred_label_custom)

# Display accuracies for custom function
print("kNN Accuracies from custom function for different k values:", custom_accuracie)

# Built-in kNN comparison
built_in_accuracie = {}

# Loop through each k and classify with scikit-learn's kNN
for k in value_of_K:
    knn_built_in = KNeighborsClassifier(n_neighbors=k)
    knn_built_in.fit(train_feature, train_label)
    label_pred_builtin = knn_built_in.predict(test_feature)
    check_accuracy_built_in = accuracy_score(test_label, label_pred_builtin)
    built_in_accuracie[k] = check_accuracy_built_in

# Accuracies for built-in kNN
print("kNN Accuracies for build-in function for different k values:", built_in_accuracie)

# Compare the results for the two functions (build-in and no build in)
print("\n### Comparison of own kNN and Built-in kNN Accuracies ###")
for k in value_of_K:
    print(
        f"k = {k}: Own function accuracy = {custom_accuracie[k]:.4f}, Built-in function accuracy = {built_in_accuracie[k]:.4f}")
