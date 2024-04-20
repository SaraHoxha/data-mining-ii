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


def append_to_pkl(values):
  """
  Appends a new row with a name to a pickle file containing existing columns and rows.

  Args:
      data_file (str): Path to the pickle file.
      new_row_name (str): Name for the new row.
      new_row (list): List containing values for the new row. The length of the list
          should match the number of existing columns in the file.
  """
  # Load existing data (assuming data is a list of dictionaries)
  data_file = "/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/MotifsShapelets/timeseries/arrangedData/PAA_Cleaned_Labeled.pkl"
  with open(data_file, 'rb') as f:
    data = pickle.load(f)

# Add a new row with labels for each column
    data.loc['ID'] = values
    print(data)
    # Save updated data
    with open("/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/MotifsShapelets/timeseries/arrangedData/PAA_Cleaned_Labeled_With_Ids.pkl", 'wb') as f:
        pickle.dump(data, f)


append_to_pkl(getAllIds())
