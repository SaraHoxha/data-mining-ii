import os.path
import numpy as np
import pickle

def getAllIds(dir_path="/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/dataset/time_series"):
    ids = []
    for file in os.listdir(dir_path):
        if os.path.splitext(file)[1] != '.npy':
            continue
        split = file.split("_")
        ids.append(split[0]) # track_id

    return ids


def filterMatrix(matrix, saveFilePath):
    all_ids = getAllIds()
    
    with open('/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/MotifsShapelets/timeseries/shapelets/extracted_ids_ale.txt', 'r') as file:
        ids_to_keep = file.read().splitlines()
    
    pairwise_distances = matrix
    print('BEFORE FILTER')
    num_rows, num_cols = pairwise_distances.shape

    print("Number of rows:", num_rows)
    print("Number of columns:", num_cols)
    
    id_to_index = {id: idx for idx, id in enumerate(all_ids)}

# Determine the indices of the IDs to keep
    indices_to_keep = [id_to_index[id] for id in ids_to_keep if id in id_to_index]

# Filter the matrix: keep rows and columns based on indices_to_keep
    filtered_distances = pairwise_distances[np.ix_(indices_to_keep, indices_to_keep)]

# Show the filtered matrix and check if it's correct
    
    print('AFTER FILTER')
    num_rows, num_cols = filtered_distances.shape
    print("Number of rows:", num_rows)
    print("Number of columns:", num_cols)
    
    with open(saveFilePath, 'wb') as file:
        pickle.dump(filtered_distances, file)


with open("/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/dataset/cleanMatrices/matrices/paa_dtw.pkl", 'rb') as f:
    paa_data = pickle.load(f)
    
with open("/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/dataset/cleanMatrices/matrices/paa_sakoe_dtw.pkl", 'rb') as f:
    sakoe_data = pickle.load(f)

with open("/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/dataset/cleanMatrices/matrices/paa_itakura_dtw.pkl", 'rb') as f:
    itakura_data = pickle.load(f)


filterMatrix(paa_data,"/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/dataset/cleanMatrices/cleanedmatrices/paa_dtw_cleaned.pkl" )
filterMatrix(sakoe_data,"/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/dataset/cleanMatrices/cleanedmatrices/paa_sakoe_dtw_cleaned.pkl" )
filterMatrix(itakura_data,"/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/dataset/cleanMatrices/cleanedmatrices/paa_itakura_cleaned.pkl" )