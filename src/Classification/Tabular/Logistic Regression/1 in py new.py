import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import pickle
from os import path
from datetime import datetime

from sklearn.model_selection import cross_val_score, train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from scipy.special import expit

from utils import getFeatureForClassification

def findScoresMean (scores):
    meanAccuracy = 0
    meanPrecision = 0
    meanRecall = 0
    meanF1 = 0

    for score in scores:
        meanAccuracy += score["accuracy"]
        meanPrecision += score["precision"]
        meanRecall += score["recall"]
        meanF1 += score["f1Score"]

    return {
        "accuracy": meanAccuracy / len(scores),
        "precision": meanPrecision / len(scores),
        "recall": meanRecall / len(scores),
        "f1Score": meanF1 / len(scores),
    }

dfPath = r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\finalDataset.csv"

df = pd.read_csv(dfPath)

X = df[getFeatureForClassification(df)]
y = df["key"]

#parameters
penalities = [#'l1', 
    'l2', 
    #'elasticnet', 
    None]
#remember to implement dual=True when penality = l2
tolerances = [1e-4, 
              1e-3, 
              1e-2]
Cs = [0.1, 
      1.0, 
      100.0]
solvers = {
    'l1' : ['liblinear', 'saga'],
    'l2' : ['lbfgs', #'liblinear', 
        #'newton-cg', 'newton-cholesky', 'sag', 
        'saga'],
    'elasticnet' : ['saga'],
    None : ['lbfgs', 
            #'newton-cg', 'newton-cholesky', 'sag', 
            'saga']
}
maxIters = [10, 
            100, 
            200]
randomState = 42
verbose = 0
nJobs = -1

holdout_percentages = [0.1, 0.25, 0.5, 0.75, 0.99]

for holdout_percentage in holdout_percentages:
    scl = StandardScaler()
    #X = scl.fit_transform(X)

    x_bad, X_holdout, y_bad, y_holdout = train_test_split(X, y, test_size=holdout_percentage, random_state=42, stratify=y)

    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    resultDict = {}
    for penality in penalities:
        for tolerance in tolerances:
            for C in Cs:
                for solver in solvers[penality]:
                    for maxIter in maxIters:
                        print("Current hour:", datetime.now().hour, "Current second:", datetime.now().second)

                        key = " ".join(["penality:", str(penality), "tolerance:", str(tolerance), "C:", str(C), "solver:", str(solver), "maxIter:", str(maxIter)])
                        print(key)

                        if key not in resultDict:
                            clf = LogisticRegression(penalty=penality, tol=tolerance, C=C, solver=solver, max_iter=maxIter, random_state=randomState, verbose=verbose, n_jobs=nJobs)
                            
                            scores = []
                            i = 0
                            for train_index, test_index in kf.split(X_holdout):
                                X_train, X_test = X_holdout.iloc[train_index], X_holdout.iloc[test_index]
                                y_train, y_test = y_holdout.iloc[train_index], y_holdout.iloc[test_index]

                                X_train_scaled = scl.fit_transform(X_train)
                                X_test_scaled = scl.transform(X_test)

                                clf.fit(X_train_scaled[:, 0].reshape(-1, 1), y_train)
                                y_pred = clf.predict(X_test_scaled[:, 0].reshape(-1, 1))
                                
                                
                                accuracy = accuracy_score(y_test, y_pred)
                                # Precision
                                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                                # Recall
                                recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
                                # F1 Score
                                f1 = f1_score(y_test, y_pred, average='weighted')
                                scores.append(
                                    {
                                        "accuracy": accuracy,
                                        "precision": precision,
                                        "recall": recall,
                                        "f1Score": f1,
                                    }
                                )

                                i += 1

                            #find the mean of all the values
                            scoresMean = findScoresMean(scores)

                            resultDict[key] = scoresMean

    with open("resultDict holdout " + str(1-holdout_percentage) + ".json", "w") as f:
        json.dump(resultDict, f, indent=4)

    print("Current hour:", datetime.now().hour, "Current second:", datetime.now().second)
