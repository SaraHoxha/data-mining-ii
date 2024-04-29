#hierarchical btw
import pandas as pd
import pandas as pd
from datetime import datetime 

import os
from os import path
import pickle

from sklearn.preprocessing import StandardScaler

from scipy.cluster.hierarchy import linkage, fcluster

def scaleDataset (df):
    #scale the temp dataset to use the clustering algorithm
    scaler = StandardScaler()
    scaler.fit(df)
    tempDfScal = scaler.transform(df)

    return tempDfScal

dfPath = path.join(os.getcwd(), "src", "Clustering", "TSFreshFeatureExtractor result clean.csv")

df = pd.read_csv(dfPath)

scaledDf = scaleDataset(df)

print("START CREATING LINKAGE MATRICES", datetime.now().strftime('%H:%M:%S'))
linkageMatrices = {}
linkageMethods = ['centroid', 'complete','single', 'average']
for linkageMethod in linkageMethods:
    print ("\tSTART CREATING LINKAGE MATRIX FOR " + str(linkageMethod), datetime.now().strftime('%H:%M:%S'))

    linkage_matrixFilePath = path.join(os.getcwd(), "src", "Clustering", "linkageMatrixs", "linkage_matrix_" + str(linkageMethod) + ".pickle")
    if not path.exists(linkage_matrixFilePath):
        print ("\t\tLOADED FROM FILE")
        linkage_matrix = linkage(scaledDf, method=linkageMethod)
        
        with open (linkage_matrixFilePath, 'wb') as f:
            pickle.dump(linkage_matrix, f)
        
        linkageMatrices[linkageMethod] = linkage_matrix
    
    with open (linkage_matrixFilePath, 'rb') as f:
        linkageMatrices[linkageMethod] = pickle.load(f)

    print ("\tEND CREATING LINKAGE MATRIX FOR " + str(linkageMethod), datetime.now().strftime('%H:%M:%S'))

print("END CREATING LINKAGE MATRICES", datetime.now().strftime('%H:%M:%S'))

print ()
print ("================================================================")
print ()

clusterColumnsFilePath = path.join(os.getcwd(), "src", "Clustering", "featureBasedColumnsNames.pickle")
columnNames = []
if path.exists(clusterColumnsFilePath):
    with open (clusterColumnsFilePath, "rb") as f:
        columnNames = pickle.load(f)

print ("START FINDING CLUSTERS", datetime.now().strftime('%H:%M:%S'))
for linkageMethod, linkageMatrix in linkageMatrices.items():
    print ("\tSTART FINDING CLUSTERS FOR " + str(linkageMethod), datetime.now().strftime('%H:%M:%S'))
    
    criterions = ['distance', 'maxclust']
    for criterion in criterions:
        print ("\t\tSTART FINDING CLUSTERS WITH CRITERION " + str(criterion), datetime.now().strftime('%H:%M:%S'))
    
        thresholds = [5, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 275]#[35, 40, 45, 55, 60, 65]
        for threshold in thresholds:
            print ("\t\t\tSTART FINDING CLUSTERS WITH THRESHOLD " + str(threshold) + " AND CRITERION "+ str(criterion), datetime.now().strftime('%H:%M:%S'))
    
            newColumnName = linkageMethod + ' ' + 'threshold' + str(threshold) + ' ' + 'criterion=' + criterion
            columnNames.append(newColumnName)
            
            #if newColumnName not in df.columns:
            df[newColumnName] = fcluster(linkageMatrix, threshold, criterion)

            df.to_csv(dfPath, index=False)
            print ("\t\t\tEND FINDING CLUSTERS WITH THRESHOLD " + str(criterion), datetime.now().strftime('%H:%M:%S'))
    
        print ("\t\tEND FINDING CLUSTERS WITH CRITERION " + str(criterion), datetime.now().strftime('%H:%M:%S'))
    
    print ("\tEND FINDING CLUSTERS FOR " + str(linkageMethod), datetime.now().strftime('%H:%M:%S'))

print("END FINDING CLUSTERS", datetime.now().strftime('%H:%M:%S'))

with open ("featureBasedColumnsNames.pickle", "wb") as f:
    pickle.dump(columnNames, f)