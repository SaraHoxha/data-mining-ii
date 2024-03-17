"""
this file and the 
DataMining2\src\Data Understanding and Preparation Both dataset\filterTabularBasedOnTimeSeries.py
file are stricly related, so to understand each of them you should
check both of them
"""

import numpy as np
import pandas as pd
from os import path
import os
from tqdm import tqdm

from utils import loadTimeSeriesDataset

timeSeries, genres, ids = loadTimeSeriesDataset ()
tabularDatasetFolderPath = path.join (os.getcwd(), "dataset", "tabular")
tabularDatasetPath = path.join (tabularDatasetFolderPath, "tracksWithArtistMeanValuesAndNoMissingArtistsAndNoDuplicatesIDAndTimeSeriesGenresFixFilteredByTimeSeries.csv")

"""
print (type(timeSeries))#numpy.ndarray
print ((np.unique(genres)))#20 unique genres
#there are 500 songs for each genre for a total of 10.000 timeseries
"""
def splitTimeSeriesInFoldersBasedOnGenres(folderPath=path.join(os.getcwd(), "dataset", "time_series_modified", "genreSplit")):
    genreIndexes_dict = {}
    # Iterate over the list and populate the dictionary
    for index, value in enumerate(tqdm(genres, desc="Indexing genres")):
        if value not in genreIndexes_dict:
            genreIndexes_dict[value] = [index]  # If value is encountered for the first time, initialize list with index
        else:
            genreIndexes_dict[value].append(index)  # If value already exists in dictionary, append index to the list

    for genre, indexes in tqdm(genreIndexes_dict.items(), desc="Splitting time series by genre"):
        genreFolderPath = path.join(folderPath, genre)
        if not path.exists(genreFolderPath):
            os.makedirs(genreFolderPath)

        genreFilteredTimeSeries = [timeSeries[i] for i in indexes]
        genreFilteredIds = [ids[i] for i in indexes]

        for identifier, timeSerie in tqdm(zip(genreFilteredIds, genreFilteredTimeSeries), desc=f"Saving {genre} genre", total=len(genreFilteredIds)):
            np.save(path.join(genreFolderPath, identifier), timeSerie)

def splitTimeSeriesInFoldersBasedOnGenresAndTrackDataset(
        tabularDataset=pd.read_csv(tabularDatasetPath), 
        folderPath=path.join(os.getcwd(), "dataset", "time_series_modified", "genreSplitBasedOnTabular")
    ):
    datasetIdDict = dict.fromkeys(tabularDataset['id'], 0)

    genreIndexes_dict = {}
    # Iterate over the list and populate the dictionary
    for index, value in enumerate(tqdm(genres, desc="Indexing genres")):
        if value not in genreIndexes_dict:
            genreIndexes_dict[value] = [index]  # If value is encountered for the first time, initialize list with index
        else:
            genreIndexes_dict[value].append(index)  # If value already exists in dictionary, append index to the list

    for genre, indexes in tqdm(genreIndexes_dict.items(), desc="Splitting time series by genre"):
        genreFolderPath = path.join(folderPath, genre)
        if not path.exists(genreFolderPath):
            os.makedirs(genreFolderPath)

        genreFilteredIds = [ids[i] for i in indexes]
        genreFilteredTimeSeries = [timeSeries[i] for i in indexes]

        for identifier, timeSerie in tqdm(zip(genreFilteredIds, genreFilteredTimeSeries), desc=f"Saving {genre} genre", total=len(genreFilteredIds)):
            if identifier in datasetIdDict:#check if the id is in the tabular dataset
                np.save(path.join(genreFolderPath, identifier), timeSerie)

"""
With this method we check if there is any folder with less than 500 files in it

in fact the "goth" folder has 498 records instead of 500, we could keep the situation 
as is but idk
"""
def genreWithLessSongs ():
    timeSeriesFolder = path.join (os.getcwd(), "dataset", "time_series_modified", "genreSplitBasedOnTabular")
    genreCounts = {}
    for folder in os.listdir (timeSeriesFolder):
        folderPath = path.join (timeSeriesFolder, folder)
        genreCounts[folder] = (len(os.listdir(folderPath)))

    for genre, count in genreCounts.items():
        print (genre, count)