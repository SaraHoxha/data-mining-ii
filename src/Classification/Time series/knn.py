from sktime.datasets import load_UCR_UEA_dataset
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sktime.transformations.compose import FitInTransform
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sktime.transformations.panel.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from getDatasets import getMostUpdatedTimeSeriesInLists


_, genres, timeSeries = getMostUpdatedTimeSeriesInLists ()

def x (targetColumn):
    y = LabelEncoder().fit_transform(targetColumn)
    