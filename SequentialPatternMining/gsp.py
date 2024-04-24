from gsp_python.gsp import GSP
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Load the data from the pickle file
with open("../DataMining2/MotifsShapelets/timeseries/arrangedData/PAA_Cleaned_Labeled_ASALES.pkl", "rb") as f:
    data = pickle.load(f)


###############################
#START EXPLORING GSP WITH VERY FEW SONGS AND VERY FEW TIME STAMPS AT THE MOMENT IM TRYING WITH THIS SETTING IN x
################################


# Separate features (X) and labels (Y)
X = data.iloc[:, 1:]  # Exclude last row and first column
X = X.T # Transpose X
X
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
sequences
sequences, int_mapping = map_floats_to_int_and_dict(sequences)
sequences = [[float_to_string(item) for item in sequence] for sequence in sequences]

print("New data (integers):", sequences)
print("Mapping dictionary:", int_mapping)
# Step 3: Preprocess data (if necessary)

gsp = GSP(ds=sequences, minsup=0.9,maxgap=2,mingap=1,maxspan=3)
patterns = gsp.run_gsp()
print(patterns)

###############################################################################

# Define the data structure for the heatmap
# This will be a 2D matrix where rows represent items and columns represent positions
pattern_matrix = np.zeros((len(set([item for pattern in patterns for item in pattern])), max(len(pattern) for pattern in patterns)))

# Fill the matrix with support counts for each item at each position
for pattern in patterns:
  for i, item in enumerate(pattern):
    pattern_matrix[item, i] += 1

# Create the heatmap
fig, ax = plt.subplots()
ax.pcolor(pattern_matrix, cmap=plt.cm.YlOrRd)  # Adjust colormap as desired

# Set labels for rows and columns (assuming you have unique item names)
item_names = list(set([item for pattern in patterns for item in pattern]))
ax.set_yticks(np.arange(len(item_names)) + 0.5, item_names)
ax.set_xticks(np.arange(max(len(pattern) for pattern in patterns)) + 0.5, range(1, max(len(pattern) for pattern in patterns) + 1))

# Add labels and title
plt.xlabel("Position in Sequence")
plt.ylabel("Item")
plt.title("Heatmap of Frequent Pattern Support Counts")

# Add colorbar
plt.colorbar()

# Show the plot
plt.show()
