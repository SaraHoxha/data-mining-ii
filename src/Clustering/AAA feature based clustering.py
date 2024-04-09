
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import math
from datetime import datetime 


import os
from os import path
import pickle
import json

from scipy.cluster.hierarchy import linkage, fcluster

from joblib import Parallel, delayed
import multiprocessing

dfPath = path.join(os.getcwd(), "src", "Clustering", "TSFreshFeatureExtractor result clean.csv")

df = pd.read_csv(dfPath)

print (df["var_0__variance_larger_than_standard_deviation"].var())