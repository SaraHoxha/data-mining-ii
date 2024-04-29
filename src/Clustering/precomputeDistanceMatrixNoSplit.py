from sktime.distances import pairwise_distance

import numpy as np
import pickle 
from datetime import datetime
from tqdm import tqdm

import os
from os import path
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from getDatasetsNotJupyter import getMostUpdatedTimeSeriesInLists, timeSeriesGeneralFolder, getMostUpdatedParallelToTsTrackDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

approximationFolders = [
    "PAA approx",
    "SAX approx"
]

folderPath = path.join(os.getcwd(), "src", "Clustering", "AAA distance matrices")

for approximationFolder in approximationFolders:
    #get objects to perform the actions on
    _, _, timeSeries = getMostUpdatedTimeSeriesInLists (path.join(timeSeriesGeneralFolder, approximationFolder))
    #turn timeSeries into a np.array of np.arrays instead of a list of np.arrays
    timeSeries = np.array(timeSeries)

    scaler = TabularToSeriesAdaptor(StandardScaler(), fit_in_transform=True)
    timeseriesScaled = scaler.fit_transform(timeSeries)

    distances = {
        'euclidean':np.array([]),
        'dtw': np.array([]),
        'ddtw': np.array([])
    }

    pickleFilePath = path.join(folderPath, approximationFolder + ".pickle")
    print(pickleFilePath)
    if path.exists (pickleFilePath):
        with open (pickleFilePath, "rb") as f:
            distances = dict(pickle.load(f))
    
    #precompute distances
    for distanceStr in distances:
        print (distanceStr, approximationFolder)
        if distances[distanceStr].size == 0: #not populated np.array
            print (datetime.now().strftime('%H:%M:%S'))
            distances[distanceStr] = pairwise_distance(timeseriesScaled, metric=distanceStr)
            print (datetime.now().strftime('%H:%M:%S'))
            with open(pickleFilePath, "wb") as f:
                pickle.dump(distances, f)