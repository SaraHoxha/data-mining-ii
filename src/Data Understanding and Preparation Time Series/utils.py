import numpy as np
import os
from os import path
from tqdm import tqdm
import statistics

timeSeriesDatasetFolderPath = path.join (os.getcwd(), "dataset", "time_series")

def getTimeSeriesDatasetFolder():
    return timeSeriesDatasetFolderPath

print (path.dirname (getTimeSeriesDatasetFolder()))
def load_npy(filename):
    with open(filename, 'rb') as f:
        return np.load(f)

def saveTimeSeriesToFile(len_threshold = 1280):
    dir_path = getTimeSeriesDatasetFolder()
    timeSeries, genres, ids = [], [], []

    files = [file for file in os.listdir(dir_path) if os.path.splitext(file)[1] == '.npy']

    for file in tqdm(files, desc="Processing files"):
        split = file.split("_")
        ids.append(split[0]) # track_id
        genres.append(split[1][:-4]) # genre
        ts = load_npy(path.join(dir_path, file))
        
        if len(ts) > len_threshold:
            ts = ts[:len_threshold]
        else:
            pad = [ts[-1]] * (len_threshold-len(ts)) # fill with last observation
            ts = np.append(ts, pad) 

        timeSeries.append([ts])

    timeSeries, genres, ids = np.array(timeSeries), np.array(genres), np.array(ids)
    
    np.savez(path.join(path.dirname(getTimeSeriesDatasetFolder()), '0a0timeSeriesGenresIds'), timeSeries, genres, ids)

def findLensOfTimeSeries():
    def count_occurrences2(dic):
        # Initialize an empty dictionary to store counts
        counts = {}
        
        # Iterate through the keys and values of the dictionary
        for key, value in dic.items():
            # If the value is already in the counts dictionary, increment its count
            if value in counts:
                counts[value] += 1
            # If the value is not in the counts dictionary, add it with count 1
            else:
                counts[value] = 1
        
        return counts
    def count_occurrences(dic):
        # Initialize an empty dictionary to store filenames for each length
        counts = {}

        # Iterate through the keys and values of the dictionary
        for key, value in dic.items():
            # If the value (length) is already in the counts dictionary, append the filename
            if value in counts:
                counts[value].append(key)
            # If the value is not in the counts dictionary, add it with the filename as a list
            else:
                counts[value] = [key]

        return counts

    dir_path = getTimeSeriesDatasetFolder()

    files = [file for file in os.listdir(dir_path) if os.path.splitext(file)[1] == '.npy']

    lens = {}
    for file in tqdm(files, desc="Processing files"):
        ts = load_npy(path.join(dir_path, file))
        lens[file] = len(ts)

    print("Minimum len", min(lens.values()))  # Access values instead of keys
    print("Mean len", sum(lens.values()) / len(files))  # Access values instead of keys
    print("Median len", statistics.median(lens.values()))  # Access values instead of keys
    print("Dict with occurrences", count_occurrences(lens)[830], count_occurrences(lens)[1263])

findLensOfTimeSeries()

def loadTimeSeriesDataset ()-> tuple[np.array, np.array, np.array]:
    """
    returns timeSeries, genres, ids
    """
    with open(path.join (path.dirname(getTimeSeriesDatasetFolder()), '0a0timeSeriesGenresIds.npz'), 'rb') as f:
        return np.load(f)['arr_0'], np.load(f)['arr_1'], np.load(f)['arr_2']
