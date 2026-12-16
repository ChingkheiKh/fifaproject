# ============================================================
# Project 3: Feature Engineering
# ============================================================

# Import required libraries
import pandas as pd
import numpy as np
from pathlib import Path
pd.set_option('display.max_columns', None)  # Display all columns in the output

# Define file paths and load the cleaned dataset
base_dir = Path(__file__).resolve().parent
input_file = base_dir / 'Fifa_cleaned.csv'
output_file = base_dir / 'Fifa_featured.csv'
df = pd.read_csv(input_file)

# 1. Create an Age Group column
age_bins = [0, 20, 25, 30, 35, 100]
age_labels = ['U21', '21-25', '26-30', '31-35', '36+']
df['age_group'] = pd.cut(df['age'], bins=age_bins, labels=age_labels, right=True)

# 2. Calculate Goal Contribution (Goals + Assists)
df['goal_contribution'] = df['goals'] + df['assists']

# 3. Categorize players based on overall ratings (tournament_rating)
#    Adjust bins if needed based on your dataset's rating distribution
rating_bins = [-0.1, 5.5, 6.5, 7.5, 8.5, 10.0]
rating_labels = ['Low', 'Below Average', 'Average', 'High', 'World Class']
df['rating_category'] = pd.cut(
    df['tournament_rating'],
    bins=rating_bins,
    labels=rating_labels
)

# 4. Create a BMI column using height (cm) and weight (kg)
#    Formula: BMI = weight_kg / (height_m ** 2)
height_m = df['height_cm'] / 100
df['bmi'] = (df['weight_kg'] / (height_m ** 2)).round(2)

# 5. Extract Year, Month, and Day from match_date (if available)
if 'match_date' in df.columns:
    df['match_date'] = pd.to_datetime(df['match_date'], errors='coerce')
    df['match_year'] = df['match_date'].dt.year
    df['match_month'] = df['match_date'].dt.month
    df['match_day'] = df['match_date'].dt.day

# 6. Create performance categories: Elite, Good, Average, and Developing
#    Based on match-level player_rating
perf_bins = [-0.1, 5.99, 6.99, 7.99, 10.0]
perf_labels = ['Developing', 'Average', 'Good', 'Elite']
df['performance_category'] = pd.cut(
    df['player_rating'],
    bins=perf_bins,
    labels=perf_labels
)

# Preview the new features
new_cols = [
    'player_name', 'age', 'age_group', 'goals', 'assists',
    'goal_contribution', 'height_cm', 'weight_kg', 'bmi',
    'tournament_rating', 'rating_category',
    'player_rating', 'performance_category',
    'match_year', 'match_month', 'match_day'
]
print("\n--- Preview of Engineered Features ---")
print(df[new_cols].head(10))

print("\n--- Performance Category Distribution ---")
print(df['performance_category'].value_counts())

print("\n--- Age Group Distribution ---")
print(df['age_group'].value_counts())

# Save the featured dataset for Projects 4-8
df.to_csv(output_file, index=False)
print(f"\nFeatured dataset saved to: {output_file}")