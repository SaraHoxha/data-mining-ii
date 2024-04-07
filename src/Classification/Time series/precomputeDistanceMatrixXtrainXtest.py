approximationFolders = [
    "PAA approx",
    "SAX approx"
]

targetColumns = [
    #"genre", #OK
    #"popularity", #OK
    "artists_popularity_mean", #blue screen BUT OK
    #"artists_followers_mean", #less than 2 elements in less populated class
    "tempo", #OK
    "time_signature", #OK
    "liveness", #OK
    "speechiness", #OK
    "acousticness", #COOKING (PAA dtw)
]

from sktime.distances import pairwise_distance

import numpy as np
import pickle 
from datetime import datetime
from tqdm import tqdm

from os import path
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from getDatasetsNotJupyter import getMostUpdatedTimeSeriesInLists, timeSeriesGeneralFolder, getMostUpdatedParallelToTsTrackDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preProcessingTargetColumn (targetColumn):
    return LabelEncoder().fit_transform(targetColumn)

def getColumnFromParallelTabularDataset(parallelDf, target_column):
    return parallelDf[target_column].to_numpy()

def getDatasetsScaled (approximationFolder, targetColumn):
    #get objects to perform the actions on
    ids, genres, timeSeries = getMostUpdatedTimeSeriesInLists (path.join(timeSeriesGeneralFolder, approximationFolder))
    #turn timeSeries into a np.array of np.arrays instead of a list of np.arrays
    timeSeries = np.array(timeSeries)

    parallelDf = getMostUpdatedParallelToTsTrackDataset ()

    X = timeSeries
    y = preProcessingTargetColumn(
        getColumnFromParallelTabularDataset(
                parallelDf=parallelDf,
                target_column=targetColumn
            )
        )

    #train test split MIND THAT THE stratify PARAMETER HAS TO HAVE THE TARGET COLUMN SO THAT THE SPLIT IS DONE MINDING THAT COLUMN
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = TabularToSeriesAdaptor(StandardScaler(), fit_in_transform=True)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X, X_train_scaled, y_train, X_test_scaled, y_test

for targetColumn in targetColumns:
    if targetColumn != "genre":
        newNameTargetColumn = targetColumn + "_category"
    else:
        newNameTargetColumn = targetColumn

    for approximationFolder in approximationFolders:
        pickleFilePath = "distances Xtrain Xtest " + approximationFolder + " " + targetColumn + ".pickle"
        
        _, X_train_scaled, _, X_test_scaled, _ = getDatasetsScaled (approximationFolder, newNameTargetColumn)

        distances = {
            'euclidean':np.array([]),
            'dtw': np.array([]),
            'ddtw': np.array([])
        }

        if path.exists (pickleFilePath):
            with open (pickleFilePath, "rb") as f:
                distances = dict(pickle.load(f))

        #precompute distances
        for distanceStr in distances:
            print (distanceStr, approximationFolder, targetColumn)
            if distances[distanceStr].size == 0: #not populated np.array
                print (datetime.now().strftime('%H:%M:%S'))
                distances[distanceStr] = pairwise_distance(X_train_scaled, X_test_scaled, metric=distanceStr)
                print (datetime.now().strftime('%H:%M:%S'))
                with open(pickleFilePath, "wb") as f:
                    pickle.dump(distances, f)
