

import pandas as pd
import numpy as np


# ========== Step 1: Load Dataset ==========
file_path = "C:/Users/HP/Cloud Storage/OneDrive/Desktop/CCP/data/Dataset.csv"
data = pd.read_csv(file_path)
print("✅ Data loaded successfully!\n")

# ========== Step 2: Basic Info ==========
print("Dataset Shape:", data.shape)
data.info()

# ========== Step 3: Data Cleaning ==========
# check nan
print("\nMissing values per column:\n", data.isnull().sum())

# Check and treat duplicates
duplicates_count = data.duplicated().sum()

# Convert 'TotalCharges' to numeric
data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
print("datatype changes done!", data['TotalCharges'].dtype)
print(data.isnull().sum())

# Fill missing values with mean
data['TotalCharges'].fillna(data['TotalCharges'].mean(), inplace=True)

# Remove customerID (not useful for prediction)
data.drop('customerID', axis=1, inplace=True)



# ========== Step 4: Convert categorical → numerical ==========
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

for col in data.select_dtypes('object').columns:
    data[col] = le.fit_transform(data[col])

data.info()
for col in data.columns:
    print(f"{col}: {data[col].unique()}")


# ========== Step 5: Save processed data ==========
processed_path = "C:/Users/HP/Cloud Storage/OneDrive/Desktop/CCP/data/processed_data.csv"
data.to_csv(processed_path, index=False)

print("\n✅ Data cleaned & saved successfully as 'processed_data.csv'!")
print("New shape:", data.shape)


