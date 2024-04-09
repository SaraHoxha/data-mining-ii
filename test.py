from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import pairwise_distances

X_train = [[0, 0], [1, 1], [2, 2], [3, 3]]
y_train = [0, 0, 1, 1]
X_test = [[1, 2], [1,3]]

# Precomputed matrix of distances between training instances
distances_train = pairwise_distances(X_train)
print(distances_train)

# Precomputed matrix of distances between test instances and training instances
distances_test = pairwise_distances(X_test, X_train)
print(distances_test)

# Create a KNN classifi+er using the precomputed metric
knn = KNeighborsClassifier(n_neighbors=3, metric='precomputed')

# Train the classifier using the training dataset and labels
knn.fit(distances_train, y_train)

# Predict the class for the test instance using the precomputed matrix of distances
prediction = knn.predict(distances_test)

# print prediction
print(prediction)

prediction = knn.predict(X_test)

# print prediction
print(prediction)