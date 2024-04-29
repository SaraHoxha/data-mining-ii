from tabulate import tabulate

def generate_latex_table(data):
    headers = ["approxiamtion", "Feature", "k", "distance", "Accuracy", "Precision", "Recall", "F1 Score"]
    rows = []
    
    for approxiamtion, features in data.items():
        if approxiamtion == "SAX":
            print ()
        for feature, estimators in features.items():
            for estimator, metrics in estimators.items():
                row = [
                    approxiamtion,
                    feature,
                    metrics["k"],
                    metrics["distance"],
                    metrics["metrics"]["accuracy"],
                    metrics["metrics"]["precision"],
                    metrics["metrics"]["recall"],
                    metrics["metrics"]["f1Score"]
                ]
                rows.append(row)
    
    table = tabulate(rows, headers=headers, tablefmt="latex_raw")
    
    # Write the LaTeX table to the output file
    with open("output_file.txt", "w") as f:
        f.write(table)


import json
with open (r"C:\Users\alex1\Desktop\DataMining2\src\Classification\Time series\AAA results\aggregated knn.json") as f:
    json_data = json.load(f)

generate_latex_table(json_data)