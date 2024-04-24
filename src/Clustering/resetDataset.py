import os
from os import path
import pandas as pd
import pickle

folderPath = path.join(os.getcwd(), "src", "Clustering")

dfPath = path.join(folderPath, "TSFreshFeatureExtractor result clean.csv")
df = pd.read_csv(dfPath)

with open (path.join(folderPath, "featureBasedColumnsNames.pickle"), "rb") as f:
    columnsNames = pickle.load(f)

df.drop(columnsNames, axis=1)