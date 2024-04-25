from gsp_python.gsp import GSP
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Load the data from the pickle file
with open("../DataMining2/MotifsShapelets/timeseries/arrangedData/PAA_Cleaned_Labeled_ASALES.pkl", "rb") as f:
    data = pickle.load(f)

#Plot only the ones that have 4 items

###############################
#START EXPLORING GSP WITH VERY FEW SONGS AND VERY FEW TIME STAMPS AT THE MOMENT IM TRYING WITH THIS SETTING IN x
################################


# Separate features (X) and labels (Y)
X = data.iloc[:,1:]  # Exclude last row and first column
X = X.T # Transpose X
# Assuming sequences is a list of lists containing floats

# Function to convert floats to strings (optional)
def float_to_string(value):
    #Let's round the values to have more repetitions and not just unique values.
    try:
      value = round(value,1)
      return str(value)  # Convert float to string
    except:
      pass
#I needed to change the float to string to always round and string the value in order to string all the values after they are mapped to string since for some reason int is not iterable for gsp


# I needed to creat a function to map into ints to give like a 'unique' code to each point in time of each time series, there is a dict that let's you know each integers real value mapped
def map_floats_to_int_and_dict(data):
  """
  Maps float numbers in a list of lists to integers and creates a dictionary.

  Args:
      data: A list of lists containing float numbers.

  Returns:
      A tuple containing two elements:
          1. A new list of lists where float numbers are replaced with integers.
          2. A dictionary where the keys are unique integers assigned to the
             original float numbers and the values are the original float numbers.
  """
  unique_values = set()  # Track unique float values
  int_mapping = {}  # Map float values to unique integers

  # Loop through each sublist and element
  new_data = []
  for sublist in data:
    new_sublist = []
    for element in sublist:
      if element not in unique_values:
        # Assign unique integer and add to dictionary
        int_value = len(unique_values)
        unique_values.add(element)
        int_mapping[int_value] = element
      else:
        # Use existing integer mapping
        int_value = next(key for key, val in int_mapping.items() if val == element)

      new_sublist.append(int_value)
    new_data.append(new_sublist)

  return new_data, int_mapping

##############################################################################

sequences = [list(row) for row in X.itertuples(index=False)]
# Apply the conversion function to each element in each sequence
sequences = [[float_to_string(item) for item in sequence] for sequence in sequences]
sequences, int_mapping = map_floats_to_int_and_dict(sequences)
sequences = [[float_to_string(item) for item in sequence] for sequence in sequences]

print("Mapping dictionary:", int_mapping)
# Step 3: Preprocess data (if necessary)

gsp = GSP(ds=sequences, minsup=0.85,maxgap=2,mingap=1)
patterns = gsp.run_gsp()
print(type(patterns))
print(patterns)

print('Length' + str(len(patterns)))
results_filtered = []

# Iterate through each result tuple and filter out sequences with only one element
for sequence, count in patterns:
    if isinstance(sequence[0], list) and len(sequence[0]) > 1:
        results_filtered.append((sequence, count))

sequences = [sequence for sequence, _ in results_filtered]
support_counts = [count for _, count in results_filtered]

# Plotting
# plt.figure(figsize=(10, 6))
# plt.bar(range(len(sequences)), support_counts, align='center')
# plt.xticks(range(len(sequences)), [str(sequence) for sequence in sequences], rotation=90)
# plt.xlabel('Sequences')
# plt.ylabel('Support Count')
# plt.title('Support Count of Sequences')
# plt.tight_layout()
# plt.show()


#Take sequences and apply dictionary mapping and plot

def reverse_map_to_original(data, int_mapping):
    """
    Reverse maps integer representations to their original float values using a mapping dictionary.

    Args:
        data: A list of lists containing string representations.
        int_mapping: A dictionary mapping integers to their original float values.

    Returns:
        A new list of lists where string representations are replaced with their original float values.
    """
    original_data = []
    for sublist in data:
        original_sublist = []
        for element_list in sublist:
            original_element_list = []
            for element in element_list:
                # Destring if the element is a string representation of a number
                if isinstance(element, str):
                    element = float(element)
                original_element_list.append(int_mapping[element])
            original_sublist.append(original_element_list)
        original_data.append(original_sublist)
    return original_data

# Assuming sequences is the list of lists you provided
original_sequences = reverse_map_to_original(sequences, int_mapping)
print(original_sequences)

def destring_floats(data):
    """
    Converts string representations of numbers into floats in a list of lists.

    Args:
        data: A list of lists containing string representations of numbers.

    Returns:
        A new list of lists where string representations are replaced with floats.
    """
    new_data = []
    for sublist in data:
        new_sublist = []
        for element_list in sublist:
            new_element_list = [float(element) for element in element_list]
            new_sublist.append(new_element_list)
        new_data.append(new_sublist)
    return new_data

# Assuming original_data is the list of lists you provided
original_data_float = destring_floats(original_sequences)
print('ORIGINAL DATA FLOAT')
print(original_data_float)

import matplotlib.pyplot as plt

def plot_time_series(data):
    """
    Plots multiple time series data from a list of lists of lists.

    Args:
        data: A list of lists of lists where each innermost list contains float points
              representing a time series.
    """
    plt.figure(figsize=(10, 6))  # Set the size of the plot
    for index, sublist in enumerate(data):
        # Flatten the list of lists to a single list for easier plotting
        time_series = [float(item) for sublist_inner in sublist for item in sublist_inner]
        if len(time_series) > 2:
            # Generate a time axis based on the length of the time series
            time = list(range(len(time_series)))
            plt.plot(time, time_series, marker='o', label=f'Series {index+1}')
    
    plt.title('Sequential Patterns in Time Series')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.grid(True)
    plt.show()

# Call the function with the float-converted data
plot_time_series(original_data_float)


