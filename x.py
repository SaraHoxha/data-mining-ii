from sklearn.feature_selection import SelectKBest, f_regression

selector = SelectKBest(score_func=f_regression, k='all')
selector.fit(X, y)  # X is your feature matrix, y is your target variable
feature_scores = pd.Series(selector.scores_, index=X.columns)
feature_scores.sort_values(ascending=False)
