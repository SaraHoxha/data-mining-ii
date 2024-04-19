from gsp_python.gsp import GSP
import numpy as np
import pickle
import matplotlib.pyplot as plt

# Load the data from the pickle file
with open("/Users/sara/Desktop/Master/UniPi/Data Mining /DataMining2/MotifsShapelets/timeseries/arrangedData/PAA_Cleaned_Labeled.pkl", "rb") as f:
    data = pickle.load(f)

# Separate features (X) and labels (Y)
X = data.iloc[:-1, 1:]  # Exclude last row and first column
X = X.T  # Transpose X

# Assuming sequences is a list of lists containing floats

# Function to convert floats to strings (optional)
def float_to_string(value):
  if isinstance(value, float):
    return str(value)  # Convert float to string
  else:
    return value  # Keep other data types unchanged

sequences = [list(row) for row in X.itertuples(index=False)]
# Apply the conversion function to each element in each sequence
sequences = [[float_to_string(item) for item in sequence] for sequence in sequences]

# Step 3: Preprocess data (if necessary)

gsp = GSP(ds=sequences, minsup=1)
patterns = gsp.run_gsp()
print(patterns)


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
