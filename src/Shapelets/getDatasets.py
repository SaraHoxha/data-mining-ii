import pandas as pd
import numpy as np
import os
from os import path

datasetsFolder = path.join(os.getcwd(), "..", "..", "..", "dataset")#the 2 cd back are for jupyter
tabularDatasetsFolder = path.join(datasetsFolder, "tabular")
timeSeriesGeneralFolder = path.join (datasetsFolder, "time_series")

mostUpdatedArtistsDatasetPath = path.join (tabularDatasetsFolder, "artistV2WithFixedGenresColumn.csv")
mostUpdatedTrackDatasetPath = path.join (tabularDatasetsFolder, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFix.csv")
mostUpdatedParallelToTsTrackDatasetPath = path.join(tabularDatasetsFolder, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixFilteredByTimeSeries.csv")
mostUpdatedParallelToTsTrackWithMappingOfCategoricalColumnsDatasetPath = path.join (tabularDatasetsFolder, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixFilteredByTimeSeriesAndNewCategoriesForContinuousColumns.csv")
mostUpdatedTimeSeriesFolderPath = path.join(timeSeriesGeneralFolder, "genreSplitBasedOnTabular")

mostUpdatedParallelToTsTrackDatasetPath = mostUpdatedParallelToTsTrackWithMappingOfCategoricalColumnsDatasetPath

def getMostUpdatedArtistsDataset ():
    return pd.read_csv(mostUpdatedArtistsDatasetPath)

def getMostUpdatedTrackDataset ():
    return pd.read_csv(mostUpdatedTrackDatasetPath)

def getMostUpdatedParallelToTsTrackDataset ():
    return pd.read_csv(mostUpdatedParallelToTsTrackDatasetPath)

def getMostUpdatedParallelToTsTrackWithMappingOfCategoricalColumnsDatasetPath(column=None):
    if column:
        return pd.read_csv(mostUpdatedParallelToTsTrackWithMappingOfCategoricalColumnsDatasetPath)[column]
    return pd.read_csv(mostUpdatedParallelToTsTrackWithMappingOfCategoricalColumnsDatasetPath)

def load_npy(filename):
    with open(filename, 'rb') as f:
        return np.load(f)

def getMostUpdatedTimeSeries (folderPath=mostUpdatedTimeSeriesFolderPath) -> dict:
    """
    return a dictionary
    {genre: list of [{ids, timeseries}] 
    """

    out = {}
    
    for genre in os.listdir(folderPath):
        genreFolderPath = path.join(folderPath, genre)
        ids, timeSeries = [], []
        for tsFile in os.listdir(genreFolderPath):
            filePath = path.join (genreFolderPath, tsFile)
            ids.append(tsFile.split("_")[0])
            timeSeries.append (load_npy(filePath))
        out[genre] = {"ids": ids, "timeSeries": timeSeries}
    
    return out

def getMostUpdatedTimeSeriesInLists (folderPath=mostUpdatedTimeSeriesFolderPath):
    """
    retruns 3 lists
    ids, genres, timeseries
    all of those are the same size and ordered the same way
    """    
    mostUpdatedTimeSeriesDict = getMostUpdatedTimeSeries (folderPath)

    ids, genres, timeSeries = [], [], []

    for genre, value in mostUpdatedTimeSeriesDict.items():
        valueIds = value["ids"]
        ids.extend(valueIds)
        timeSeries.extend(value["timeSeries"])
        for _ in range(len(valueIds)):
            genres.append(genre)
    
    return ids, genres, timeSeries