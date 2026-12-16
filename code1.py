# ============================================================
# FIFA Tournament Player Performance Analysis, 2026
# Setup: Imports, File Paths, and Loading the Dataset
# ============================================================

# Import required libraries
import pandas as pd              # Data manipulation and analysis
import numpy as np               # Numerical operations and dtype selection
import seaborn as sns            # Data visualization (used later in Projects 7 & 8)
from pathlib import Path         # Cross-platform file path handling

# Define file paths relative to this script's location
base_dir = Path(__file__).resolve().parent        # Folder containing code1.py (FIFA/)
input_file = base_dir / 'Dataset' / 'Fifa.csv'    # Path to the raw FIFA dataset
output_file = base_dir / 'Fifa_cleaned.csv'       # Path to save the cleaned dataset later

# Load the raw dataset into a pandas DataFrame
df = pd.read_csv(input_file)

# Confirm the dataset loaded successfully
print("Dataset loaded successfully!")
print(f"Loaded from: {input_file}")


# ============================================================
# Project 1: Dataset Exploration
# ============================================================

# 1. Display the first 10 records
print("\n--- First 10 Records ---")
print(df.head(10))

# 2. Display the last 10 records
print("\n--- Last 10 Records ---")
print(df.tail(10))

# 3. Find the total number of rows and columns
rows, cols = df.shape
print(f"\n--- Dataset Shape ---")
print(f"Total Rows: {rows}")
print(f"Total Columns: {cols}")

# 4. Display column names and their data types
print("\n--- Column Names and Data Types ---")
print(df.dtypes)

# 5. Generate summary statistics for numerical columns
print("\n--- Summary Statistics (Numerical Columns) ---")
print(df.describe())

# 6. Identify categorical and numerical features
num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

print(f"\n--- Numerical Features ({len(num_cols)}) ---")
print(num_cols)

print(f"\n--- Categorical Features ({len(cat_cols)}) ---")
print(cat_cols)