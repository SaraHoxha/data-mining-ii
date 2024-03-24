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

from getDatasets import getMostUpdatedTimeSeriesInLists, getMostUpdatedParallelToTsTrackDataset 

ids, genres, timeSeries = getMostUpdatedTimeSeriesInLists ()
#turn timeSeries into a np.array of np.arrays instead of a list of np.arrays
timeSeries = np.array(timeSeries)

def preProcessing (targetColumn):
    y = LabelEncoder().fit_transform(targetColumn)
    X = timeSeries

    return X, y

X, y = preProcessing (getMostUpdatedParallelToTsTrackDataset ()["genre"])
#print (X.shape, y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
#print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

df = pd.DataFrame(np.squeeze(X_train))
df["class"] = y_train
df_melt = df.melt(value_name="observation", var_name="time", id_vars="class")
sns.lineplot(df_melt, x="time", y="observation", estimator="mean", hue="class")
plt.show()

scaler = TabularToSeriesAdaptor(MinMaxScaler(), fit_in_transform=True)
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# check that the means and std of each series are 0 and 1
X_train_scaled.min(axis=(1, 2)), X_train_scaled.max(axis=(1, 2))
plt.plot(X_train[0].ravel())
plt.axhline(0, color="black", linestyle="--")
plt.axhline(1, color="black", linestyle="--")
plt.plot(X_train_scaled[0].ravel())

from sklearn.metrics import classification_report
from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier

knn = KNeighborsTimeSeriesClassifier(n_neighbors=1, distance="dtw")