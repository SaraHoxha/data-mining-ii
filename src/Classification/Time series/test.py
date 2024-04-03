
from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier



model = KNeighborsTimeSeriesClassifier(
                    n_neighbors=k, 
                    n_jobs=nJobs, 
                    distance=distanceStr, 
                    algorithm="brute", 
                    pass_train_distances=True
                )