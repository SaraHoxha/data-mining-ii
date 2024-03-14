import numpy as np
import os
from os import path
from tqdm import tqdm

timeSeriesDatasetFolderPath = path.join (os.getcwd(), "dataset", "time_series")

def getTimeSeriesDatasetFolder():
    return timeSeriesDatasetFolderPath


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
    
    np.savez(path.join(getTimeSeriesDatasetFolder(), '0a0timeSeriesGenresIds'), timeSeries, genres, ids)
    
def loadTimeSeriesDataset ():
    timeSeriesGenresIds = load_npy('0a0timeSeriesGenresIds.npz') 
    return timeSeriesGenresIds['arr_0'], timeSeriesGenresIds['arr_1'], timeSeriesGenresIds['arr_2']