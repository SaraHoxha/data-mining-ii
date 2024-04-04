import numpy as np
from sklearn.neighbors import KNeighborsClassifier

# Sample precomputed distance matrix
distance_matrix = np.array([[0.0, 1.2, 2.5, 3.1],
                            [1.2, 0.0, 1.8, 2.3],
                            [2.5, 1.8, 0.0, 1.1],
                            [3.1, 2.3, 1.1, 0.0]])

# Corresponding labels for each sample
labels = np.array([0, 1, 0, 1])

# Number of nearest neighbors to consider
k = 2

# Initialize kNN classifier with 'precomputed' metric
knn_classifier = KNeighborsClassifier(n_neighbors=k, metric='precomputed')

# Fit the classifier with the precomputed distance matrix and labels
knn_classifier.fit(distance_matrix, labels)

# Example test data (to predict the label for)
test_data = np.array([[1.8, 2.3, -1.5, 0.7], [1.8, 2.3, -1.5, 0.7]])

# Compute the distance matrix for the test data against the training data
test_distance_matrix = np.array([[np.linalg.norm(test_data - x) for x in distance_matrix]])

# Predict the label for the test data
predicted_label = knn_classifier.predict(test_data)

print("Predicted label:", predicted_label)
