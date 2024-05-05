from sklearn.base import accuracy_score
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import GridSearchCV, train_test_split
import numpy as np
import pandas as pd
from sklearn.svm import LinearSVC

#Import dataset
dfPath =''
df = pd.read_csv(dfPath)


X = df.values
y = np.array(df['target'])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=100, stratify=y)

param_grid = {'C': [0.001, 0.01, 0.1, 1, 10, 100]}

clf = LinearSVC(random_state=42)
grid_search_clf = GridSearchCV(clf, param_grid, cv=5, scoring='accuracy')
grid_search_clf.fit(X_train, y_train)

print("Best parameters:", grid_search_clf.best_params_)
print("Best cross-validation score: {:.2f}".format(grid_search_clf.best_score_))

y_pred = grid_search_clf.predict(X_test)

print('Accuracy %s' % accuracy_score(y_test, y_pred))
print('F1-score %s' % f1_score(y_test, y_pred, average=None))
print(classification_report(y_test, y_pred))