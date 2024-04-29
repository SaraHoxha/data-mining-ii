#imports and load
import pandas as pd
from sktime.datasets import load_gunpoint
from sktime.clustering.k_means import TimeSeriesKMeans
import seaborn as sns
from sktime.utils.plotting import plot_series
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math
from datetime import datetime

import os
from os import path
import pickle
import json

from joblib import Parallel, delayed
import multiprocessing

from getDatasetsNotJupyter import getMostUpdatedParallelToTsTrackDataset, getMostUpdatedTimeSeriesInLists, timeSeriesGeneralFolder, getMostUpdatedTimeSeries

def getRangeForK (numberOfSamplesInTheDataset:int, numberOfKs = 10) -> list[int]:
    #k should be sqrt of the number of samples in the training dataset, so maybe we can implement a range around that number
    middleK = int(math.sqrt(numberOfSamplesInTheDataset))
    lower_limit = max(3, middleK - 10)
    upper_limit = lower_limit + (numberOfKs * 2) - 1

    if lower_limit % 2 == 0:
        lower_limit += 1

    # Generate a list of odd numbers
    return list(range(lower_limit, upper_limit + 1, 2))

def crossTabPlot (df, parallelDf, targetColumn, approximation, metric, k):
    imagePath = path.join(os.getcwd(),  "src", "Clustering", "AAA result pics", "Cross tab plot for the column " + targetColumn + " using " + approximation + " with " + metric + " at a k of " + str(k))
    if not path.exists (imagePath):
        pd.crosstab(df["cluster"], parallelDf[targetColumn]).plot(kind="bar", stacked=True)
        plt.legend(title="class")
        plt.savefig(imagePath)

def kmeans (timeSeriesDict:dict, metrics:list, parallelDf:pd.DataFrame, targetColumns:list):
    for approximation in timeSeriesDict:
        print("approximation", approximation)
        X = timeSeriesDict[approximation]
        df = pd.DataFrame(np.squeeze(X))

        kRange = getRangeForK (len(X), 3) #around sqrt number of samples
        kRange.extend ([3, 9, 20]) #additional (low + number of genres)
        for k in kRange:
            print ("k", k)
            for metric in metrics:
                nameOfIteration = approximation + " " + metric + " " + str(k)
                print ("START", nameOfIteration, datetime.now().strftime('%H:%M:%S'))
                clusterCentersFileName = "clusterCenters " + nameOfIteration + ".pickle"
                clusterCentersFilePath = path.join(os.getcwd(), "src", "Clustering", "AAA cluster centers", clusterCentersFileName)

                dfFileName = "df " + nameOfIteration + ".csv"
                dfFilePath = path.join(os.getcwd(), "src", "Clustering", "AAA dfs", dfFileName)

                if not path.exists(clusterCentersFilePath) or not path.exists(dfFilePath):
                    clusterer = TimeSeriesKMeans(n_clusters=k, metric=metric, random_state=42)
                    print ("CREATED CLUSTERER", datetime.now().strftime('%H:%M:%S'))

                    clusterer.fit(X)
                
                    df["cluster"] = clusterer.labels_
                    df["inertia"] = clusterer.inertia_
                    df["nIter"] = clusterer.n_iter_
                    df["clusterCentersPickleFileName"] = dfFileName
                    with open (clusterCentersFilePath, "wb") as f:
                        pickle.dump(clusterer.cluster_centers_, f) 
                    df.to_csv(dfFilePath, index=False)
                    print ("SAVED TO FILES", datetime.now().strftime('%H:%M:%S'))

                    #meanAndStdPlot (df, approximation, metric, k)
                    #clusteredPlot (df, approximation, metric, k)
                    
                    print ("CREATING PLOTS", datetime.now().strftime('%H:%M:%S'))
                    for targetColumn in targetColumns:
                        crossTabPlot (df, parallelDf, targetColumn, approximation, metric, k)
                    print ("END CREATING PLOTS", datetime.now().strftime('%H:%M:%S'))
                    
                print ("END", nameOfIteration, datetime.now().strftime('%H:%M:%S'))

def kmeansMultiprocess(timeSeriesDict: dict, metrics: list, parallelDf: pd.DataFrame, targetColumns: list):
    def process_k(k, approximation, metric):
        nameOfIteration = approximation + " " + metric + " " + str(k)
        print("START", nameOfIteration, datetime.now().strftime('%H:%M:%S'))
        clusterCentersFileName = "clusterCenters " + nameOfIteration + ".pickle"
        clusterCentersFilePath = path.join(os.getcwd(),  "src", "Clustering", "AAA cluster centers", clusterCentersFileName)

        dfFileName = "df " + nameOfIteration + ".csv"
        dfFilePath = path.join(os.getcwd(), "src", "Clustering", "AAA dfs", dfFileName)

        if not path.exists(clusterCentersFilePath) or not path.exists(dfFilePath):
            clusterer = TimeSeriesKMeans(n_clusters=k, metric=metric, random_state=42)
            print("CREATED CLUSTERER", datetime.now().strftime('%H:%M:%S'))

            clusterer.fit(X)

            df["cluster"] = clusterer.labels_
            df["inertia"] = clusterer.inertia_
            df["nIter"] = clusterer.n_iter_
            df["clusterCentersPickleFileName"] = dfFileName
            with open(clusterCentersFilePath, "wb") as f:
                pickle.dump(clusterer.cluster_centers_, f)
            df.to_csv(dfFilePath, index=False)
            print("SAVED TO FILES", datetime.now().strftime('%H:%M:%S'))

            #meanAndStdPlot (df, approximation, metric, k)
            #clusteredPlot (df, approximation, metric, k)

            print("CREATING PLOTS", datetime.now().strftime('%H:%M:%S'))
            for targetColumn in targetColumns:
                crossTabPlot(df, parallelDf, targetColumn, approximation, metric, k)
            print("END CREATING PLOTS", datetime.now().strftime('%H:%M:%S'))

        print("END", nameOfIteration, datetime.now().strftime('%H:%M:%S'))

    num_cores = multiprocessing.cpu_count()
    num_cores = int(num_cores/2) #change if you are running more stuff or less (better to use just nun_cores)
    print ("using", num_cores, "cores")

    for approximation in timeSeriesDict:
        print("approximation", approximation)
        X = timeSeriesDict[approximation]
        df = pd.DataFrame(np.squeeze(X))

        kRange = getRangeForK(len(X), 3)  # around sqrt number of samples
        kRange.extend([3, 9, 20])  # additional (low + number of genres)
        
        # Parallel processing for each k and metric
        Parallel(n_jobs=num_cores)(
            delayed(process_k)(k, approximation, metric) for k in kRange for metric in metrics)


#preload datasets and distances
approximationFolders = [
    #"PAA approx",
    "SAX approx"
]

targetColumns = [
    "genre",
    "explicit",
    "key",
    "mode",
    "time_signature"
]

metrics = [
    "euclidean",
    "dtw",
    "ddtw"
]

parallelDf = getMostUpdatedParallelToTsTrackDataset()

timeSeriesDict = {}
for approximationFolder in approximationFolders:
    _, _, timeSeries = getMostUpdatedTimeSeriesInLists(path.join(timeSeriesGeneralFolder, approximationFolder))
    timeSeriesDict[approximationFolder] = np.array(timeSeries)

#kmeans(timeSeriesDict, metrics, parallelDf, targetColumns)          
kmeansMultiprocess(timeSeriesDict, metrics, parallelDf, targetColumns)          