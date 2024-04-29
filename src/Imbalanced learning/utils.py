#basic imports
import pandas as pd
import os
from os import path
import pickle
import json
import numpy as np
from tqdm import tqdm

featureForClassification = [
        'duration_ms', 'popularity', 
       'danceability', 'energy', 'key', 'loudness',
       'mode', 'speechiness', 'acousticness', 'instrumentalness', 'liveness',
       'valence', 'tempo', 'features_duration_ms', 'time_signature',
       'start_of_fade_out', 'tempo_confidence', 'time_signature_confidence',
       'key_confidence', 'mode_confidence', 'n_beats', 'n_bars',
       'artists_popularity_mean', 'artists_followers_mean']

def getFeatureForClassification (df:pd.DataFrame):
    actualColumns = list(df.columns)
    
    out = []
    for column in featureForClassification:
        if column in actualColumns:
            out.append(column)
    return out