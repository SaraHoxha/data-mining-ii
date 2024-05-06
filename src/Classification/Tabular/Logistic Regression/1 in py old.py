dfPath = r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\most recent tabular dataset cutted 5000.csv" 

import os
from os import path
import json
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from collections import defaultdict

from sklearn.model_selection import train_test_split, cross_val_score 

from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from scipy.special import expit

from utils import getFeatureForRegression

df = pd.read_csv(dfPath)

X = df[getFeatureForRegression(df)]
y = df["artists_followers_mean"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scl = StandardScaler()
X_train = scl.fit_transform(X_train)
X_test = scl.transform(X_test)

plt.scatter(X_train.T[0], y_train)
plt.tick_params(axis='both', which='major', labelsize=16)
plt.show()

imageFolder = "outputImages"#
objectFolder = "outputObjects"#

def plot (key, X_test, y_test, y_train, intercept, coefficent):
    # Plot the data points
    plt.scatter(X_test.T[0], y_test, color='black', label='Data Points')

    # Plot the decision boundaries
    num_classes = len(np.unique(y_train))
    colors = plt.cm.rainbow(np.linspace(0, 1, num_classes))  # Generate colors from a colormap
    for i, color in zip(range(num_classes), colors):
        x_values = np.linspace(min(X_test.T[0]), max(X_test.T[0]), 100).reshape(-1, 1)
        y_values = expit(intercept + coefficent[0][0] * x_values)
        plt.plot(x_values, y_values, color=color, label=f'Decision Boundary Class {i}')

    # Add labels and legend
    plt.xlabel('Feature')
    plt.ylabel('Key')
    plt.legend()

    # Show the plot
    try:
        plt.savefig(path.join(imageFolder, key + ".png"), dpi=300)
    except:
        try:
            plt.savefig(path.join(imageFolder, key + ".png"), dpi=100)
        except:
            try:
                plt.savefig(path.join(imageFolder, key + ".png"), dpi=50)
            except:
                print ("could not save picture", imageFolder, key + ".png")

#parameters
penalities = [#'l1', 
    'l2', 
    #'elasticnet', 
    None]
#remember to implement dual=True when penality = l2
tolerances = [1e-4, 
              #1e-3, 
              1e-2]
Cs = [0.1, 
      #1.0, 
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
            #100, 
            200]
randomState = 42
verbose = 1
nJobs = -1

resultDict = {}
if path.exists("resultDict.json"):
    with open ("resultDict.json") as f:
        resultDict = dict(json.load(f))

from datetime import datetime
print("Current hour:", datetime.now().hour, "Current second:", datetime.now().second)
for penality in penalities:
    for tolerance in tolerances:
        for C in Cs:
            for solver in solvers[penality]:
                for maxIter in maxIters:
                    print("Current hour:", datetime.now().hour, "Current second:", datetime.now().second)
                    key = " ".join (["penality:", str(penality), "tolerance:", str(tolerance), "C:", str(C), "solver:", str(solver), "maxIter:", str(maxIter)])
                    print (key)
                    if key not in resultDict:
                        clf = LogisticRegression(penalty=penality, tol=tolerance, C=C, solver=solver, max_iter=maxIter, random_state=randomState, verbose=verbose, n_jobs=nJobs)
                        
                        clf.fit(X_train.T[0].reshape(-1,1), y_train)
                        
                        y_pred = clf.predict(X_test.T[0].reshape(-1,1))
                        
                        accuracy = accuracy_score(y_test, y_pred)

                        # Precision
                        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)

                        # Recall
                        recall = recall_score(y_test, y_pred, average='macro', zero_division=0)

                        # F1 Score
                        f1 = f1_score(y_test, y_pred, average='weighted')

                        #variables to save
                        intercept = clf.intercept_
                        coefficent = clf.coef_

                        resultDict[key] = {
                            "accuracy" : accuracy,
                            "precision": precision,
                            "recall": recall,
                            "f1Score": f1,
                        }

                        with open ("resultDict.json", "w") as f:
                            json.dump(resultDict, f, indent=4)

                        plot (key.replace(":", "-"), X_test, y_test, y_train, intercept, coefficent)
                        
                        with open (path.join(objectFolder, key.replace(":", "-") + ".pickle"), "wb") as f:
                            pickle.dump({"intercept":intercept, "coefficent":coefficent}, f)
print("Current hour:", datetime.now().hour, "Current second:", datetime.now().second)

