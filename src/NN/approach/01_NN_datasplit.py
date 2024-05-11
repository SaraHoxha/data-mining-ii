import pandas as pd
from sklearn.model_selection import train_test_split
import pickle
import re

# Load data from pickle file (replace 'your_data.pkl' with the actual path)
with open('src/NN/preprocess_data/preprocessed_wKEYvanilla.pkl', 'rb') as f:
  df = pickle.load(f)

# Define the features (X) and target variable (y)
pattern = r'^key_'
# Filter for columns that don't match the pattern
filtered_cols = [col for col in df.columns if not re.match(pattern, col)]
filtered_key_cols = [col for col in df.columns if re.match(pattern, col)]
X = df[filtered_cols] # Assuming 'y' is your target column name, adjust as needed
y = df[filtered_key_cols]

# Stratified split into train and test sets (70% train, 30% test)
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

X_train, X_val, y_train, y_val = train_test_split(X_train_val,y_train_val,test_size=0.3,random_state=42,stratify=y_train_val)

# Save train data as pickle file (replace 'train_data.pkl' with the desired name)
df_train = pd.concat([X_train, y_train], axis=1)
with open('src/NN/preprocess_data/train_data_wKEYvanilla.pkl', 'wb') as f:
  pickle.dump(df_train, f)  # You can pickle y_train separately or together

# Save train data as pickle file (replace 'train_data.pkl' with the desired name)
df_val = pd.concat([X_val, y_val], axis=1)
with open('src/NN/preprocess_data/validation_data_wKEYvanilla.pkl', 'wb') as f:
  pickle.dump(df_val, f)  # You can pickle y_train separately or together

# Save test data as pickle file (replace 'test_data.pkl' with the desired name)
df_test = pd.concat([X_test, y_test], axis=1)
with open('src/NN/preprocess_data/test_data_wKEYvanilla.pkl', 'wb') as f:
  pickle.dump(df_test, f)  # You can pickle y_test separately or together
  
