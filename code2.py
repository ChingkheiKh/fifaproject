import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Define file paths and load dataset
base_dir = Path(__file__).resolve().parent
input_file = base_dir / 'Dataset' / 'Fifa.csv'
output_file = base_dir / 'Fifa_cleaned.csv'
df = pd.read_csv(input_file)


# ============================================================
# Project 2: Data Cleaning
# ============================================================

# 1. Identify missing values in each column
missing_counts = df.isna().sum()
missing_only = missing_counts[missing_counts > 0]
print("\n--- Missing Values (Count) ---")
if missing_only.empty:
    print("No missing values found.")
else:
    print(missing_only)

# 2. Calculate the percentage of missing values
missing_pct = (df.isna().sum() / len(df)) * 100
missing_pct_only = missing_pct[missing_pct > 0].round(2)
print("\n--- Missing Values (%) ---")
if missing_pct_only.empty:
    print("All columns have 0.0% missing values.")
else:
    print(missing_pct_only)

# duplicate check for player_id and match_id combination

key_dups = df.duplicated(subset=['player_id', 'match_id']).sum()

print(f"Duplicate (player_id, match_id) rows: {key_dups}")
# 3. Handle missing values (median for numerical, mode for categorical)
#    This runs safely even if the dataset currently has 0 missing values
for col in df.columns:
    if df[col].isna().sum() > 0:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

# 4. Detect and remove duplicate records
dup_count = df.duplicated().sum()
print(f"\n--- Duplicates ---")
print(f"Duplicate rows found: {dup_count}")
df = df.drop_duplicates().reset_index(drop=True)

# 5. Rename column names using a consistent naming convention (snake_case)
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
)

# 6. Convert columns to appropriate data types
#    match_date is in DD-MM-YYYY format (e.g., '10-07-2026'), so use dayfirst=True
if "match_date" in df.columns:
    df["match_date"] = pd.to_datetime(df["match_date"], dayfirst=True, errors="coerce")

# Convert low-cardinality text columns to 'category' for efficiency
cat_candidates = ["position", "preferred_foot", "tournament_stage", "match_result"]
for col in cat_candidates:
    if col in df.columns:
        df[col] = df[col].astype("category")

# 7. Detect invalid values and correct or remove them
print("\n--- Invalid Value Checks ---")
invalid_checks = {
    "negative_age": (df["age"] <= 0).sum(),
    "invalid_height_cm": ((df["height_cm"] < 140) | (df["height_cm"] > 220)).sum(),
    "invalid_weight_kg": ((df["weight_kg"] < 40) | (df["weight_kg"] > 130)).sum(),
    "negative_market_value": (df["market_value_eur"] < 0).sum(),
    "invalid_player_rating": ((df["player_rating"] < 0) | (df["player_rating"] > 10)).sum(),
    "negative_goals_or_assists": ((df["goals"] < 0) | (df["assists"] < 0)).sum(),
}
for check, count in invalid_checks.items():
    print(f"{check}: {count}")

# Filter out any rows that violate basic validity rules
df = df[
    (df["age"] > 0)
    & (df["height_cm"].between(140, 220))
    & (df["weight_kg"].between(40, 130))
    & (df["market_value_eur"] >= 0)
    & (df["player_rating"].between(0, 10))
    & (df["goals"] >= 0)
    & (df["assists"] >= 0)
].reset_index(drop=True)

# 8. Verify the cleaned dataset and save it
print("\n--- Cleaned Dataset Verification ---")
print(f"Final shape: {df.shape}")
print(f"Total missing values remaining: {df.isna().sum().sum()}")
print(f"Total duplicates remaining: {df.duplicated().sum()}")
print(f"match_date dtype: {df['match_date'].dtype}")

df.to_csv(output_file, index=False)
print(f"Cleaned dataset saved to: {output_file}")