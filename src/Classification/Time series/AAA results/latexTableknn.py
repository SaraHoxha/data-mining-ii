import json
from tabulate import tabulate

# Function to flatten the JSON data
def flatten_json(data):
    flattened_data = []
    for method, values in data.items():
        for targetVariable, metrics_list in values.items():
            for metric_data in metrics_list:
                accuracy = round(float(metric_data["metrics"]["accuracy"]), 3)
                precision =  round(float(metric_data["metrics"]["precision"]), 3)
                recall =  round(float(metric_data["metrics"]["recall"]), 3)
                f1Score =  round(float(metric_data["metrics"]["f1Score"]), 3)

                row = {
                    "Method": method,
                    "Target variable": targetVariable,
                    "k": metric_data['k:'],
                    "distance": metric_data["distance"],
                    "accuracy": accuracy,
                    "precision": precision,
                    "recall": recall,
                    "f1Score": f1Score
                }
                flattened_data.append(row)
    return flattened_data

with open (r"C:\Users\alex1\Desktop\DataMining2\src\Classification\Time series\AAA results\knn best 5 results.json", "r") as f:
    data = json.load(f)

# Flatten the JSON data
flattened_data = flatten_json(data)

# Convert the flattened data to a LaTeX longtable
table = tabulate(flattened_data, headers="keys", tablefmt="latex_longtable")

# Print the LaTeX document
print(table)
