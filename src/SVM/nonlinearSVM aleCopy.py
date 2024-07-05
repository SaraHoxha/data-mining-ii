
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


param_grid = {
    'svc__C': [0.1, 1, 10], #, 100],
    'svc__gamma': ['scale', 'auto', 0.1, 1, 10],#, 100],
    'svc__kernel': ['rbf', 'linear']#, 'poly']
}

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('svc', SVC(random_state=42))
])
grid_search_clf = GridSearchCV(pipeline, param_grid, cv=10, scoring='accuracy', n_jobs=8, verbose=4)

grid_search_clf.fit(X_train, y_train)


print("Best parameters:", grid_search_clf.best_params_)
print("Best cross-validation score: {:.2f}".format(grid_search_clf.best_score_))


y_pred = grid_search_clf.predict(X_test)

print('Accuracy %s' % accuracy_score(y_test, y_pred))
print('F1-score %s' % f1_score(y_test, y_pred, average=None))
print(classification_report(y_test, y_pred))


from matplotlib import pyplot as plt
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
pca.fit(X_train)
X_pca = pca.transform(X_train)

support_vectors_pca = pca.transform(grid_search_clf.support_vectors_) #[:10]
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_train, cmap=plt.cm.prism, edgecolor='none', alpha=0.7, s=30)
plt.scatter(support_vectors_pca[:100, 0], support_vectors_pca[:100, 1], s=100,
                linewidth=1, facecolors='none', edgecolors='k')
plt.savefig("nonLinearSVM.png")


