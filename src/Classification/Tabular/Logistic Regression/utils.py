#basic imports
import pandas as pd
import os
from os import path
import pickle
import json
import numpy as np
from tqdm import tqdm
import math

#teacher notebook imports

import seaborn as sns
import matplotlib.pyplot as plt

#other imports
#data partitioning
from sklearn.model_selection import train_test_split, cross_val_score

#classification
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_curve, auc, roc_auc_score
from scikitplot.metrics import plot_roc
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from collections import Counter
from collections import defaultdict
from sklearn.decomposition import PCA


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
