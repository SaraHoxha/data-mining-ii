from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier #replaced by the follwoing 3
from sklearn.neighbors import KNeighborsClassifier
from sktime.distances import pairwise_distance

import numpy as np
import pickle 
from datetime import datetime
from tqdm import tqdm

from knn import getDatasetsScaled

approximationFolder = "PAA approx"
#approximationFolder = "SAX approx"
targetColumn = "genre"

_, X_train_scaled, _, _, _ = getDatasetsScaled (approximationFolder, targetColumn)

distances = {
    'euclidean':np.array([]),
    'dtw': np.array([]),
    'ddtw': np.array([])
}

with open ("distances " + approximationFolder + ".pickle", "rb") as f:
    distancesTemp = dict(pickle.load(f))

for distanceStr in distances:
    if distanceStr in distancesTemp:
        distances[distanceStr] = distancesTemp[distanceStr]

#precompute distances
for distanceStr in distances:
    if distances[distanceStr].size == 0: #not populated np.array
        print (distanceStr)
        print (datetime.now().strftime('%H:%M:%S'))
        distances[distanceStr] = pairwise_distance(X_train_scaled, metric=distanceStr)
        print (datetime.now().strftime('%H:%M:%S'))
        with open("distances " + approximationFolder + ".pickle", "wb") as f:
            pickle.dump(distances, f)
