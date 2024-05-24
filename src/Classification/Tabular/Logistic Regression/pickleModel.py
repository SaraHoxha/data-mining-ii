import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import pickle

trainPath = r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\finalDataset.csv"

trainDf = pd.read_csv(trainPath)

xTrain = trainDf.drop("key", axis=1)
yTrain = trainDf["key"]

scl = StandardScaler()
xTrainScaled = scl.fit_transform(xTrain)

# Penalty: l2, tolerance:0.0003, C: 3, solver: lbfgs, maxIter 100.
clf = LogisticRegression(penalty="l2", tol=0.0003, C=3, solver="lbfgs", max_iter=100, random_state=42, n_jobs=-1)

clf.fit(xTrainScaled, yTrain)

with open ("LogisticRegressionBestModel.pickle", "wb") as f:
    pickle.dump(clf, f)