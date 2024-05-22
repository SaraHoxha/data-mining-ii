
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score,accuracy_score


#Import dataset
dfPath =r"C:\Users\alex1\Desktop\DataMining2\dataset\tabular\finalDataset.csv"
df = pd.read_csv(dfPath)


featureForRegression = ['mode', 'energy', 'acousticness', 'loudness', 'danceability', 'valence',
       'speechiness', 'n_beats', 'time_signature']

target = 'key'


X = df[featureForRegression]
y = np.array(df[target])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

from sklearn.metrics.pairwise import polynomial_kernel

# Compute the polynomial kernel matrix
K_train_poly = polynomial_kernel(X_train, X_train)
import pickle
with open ("x.pickle", "wb") as f:
    pickle.dump(K_train_poly, f)
    
param_grid_poly = {
    'svc__C': [0.1, 1, 10],#, 100],
    'svc__degree': [2, 3, 4],  # You can specify degrees here
    'svc__coef0': [0, 1, 10]   # Optional parameter for poly kernel
}

# Create a pipeline for the precomputed kernel
pipeline_poly = Pipeline([
    ('svc', SVC(kernel='precomputed', random_state=42))
])

# Perform grid search with the precomputed kernel
grid_search_clf_poly = GridSearchCV(pipeline_poly, param_grid_poly, cv=10, scoring='accuracy', verbose=4, n_jobs=8)

# Fit the grid search to the precomputed kernel matrix
grid_search_clf_poly.fit(K_train_poly, y_train)


print("Best parameters for poly: ", grid_search_clf_poly.best_params_)
print("Best cross-validation score poly: {:.2f}".format(grid_search_clf_poly.best_score_))


y_pred = grid_search_clf_poly.predict(X_test)

print('Accuracy %s' % accuracy_score(y_test, y_pred))
print('F1-score %s' % f1_score(y_test, y_pred, average=None))
print(classification_report(y_test, y_pred))


