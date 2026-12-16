# ============================================================
# Project 6: Position Analysis
# ============================================================

# Import required libraries
import pandas as pd
from pathlib import Path
pd.set_option('display.max_columns', None)  # Display all columns in the output
pd.set_option('display.max_rows', None)  # Display all rows in the output
# Define file paths and load the featured dataset
base_dir = Path(__file__).resolve().parent
input_file = base_dir / 'Fifa_featured.csv'
df = pd.read_csv(input_file)

# Aggregate to one row per unique player so counts and averages are accurate
player_df = df.groupby(
    ['player_id', 'player_name', 'team', 'position'],
    as_index=False
).agg(
    age=('age', 'first'),
    market_value_eur=('market_value_eur', 'max'),
    overall_rating=('tournament_rating', 'first')
)

# 1. Count players in each position
print("\n--- Player Count by Position ---")
pos_counts = player_df['position'].value_counts()
print(pos_counts)

# 2. Average rating by position
print("\n--- Average Overall Rating by Position ---")
pos_rating = (
    player_df.groupby('position')['overall_rating']
    .mean()
    .round(2)
    .sort_values(ascending=False)
)
print(pos_rating)

# 3. Average age by position
print("\n--- Average Age by Position ---")
pos_age = (
    player_df.groupby('position')['age']
    .mean()
    .round(2)
    .sort_values(ascending=True)
)
print(pos_age)

# 4. Highest-rated player in each position
print("\n--- Highest-Rated Player in Each Position ---")
top_per_pos = (
    player_df.sort_values('overall_rating', ascending=False)
    .groupby('position', as_index=False)
    .first()
)
print(top_per_pos[['position', 'player_name', 'team', 'overall_rating', 'market_value_eur']])

# 5. Compare average market value by position
print("\n--- Average Market Value by Position (EUR) ---")
pos_value = (
    player_df.groupby('position')['market_value_eur']
    .mean()
    .round(2)
    .sort_values(ascending=False)
)
print(pos_value)

# Bonus summary table combining all position metrics
print("\n--- Combined Position Summary ---")
pos_summary = player_df.groupby('position', as_index=False).agg(
    player_count=('player_id', 'count'),
    avg_rating=('overall_rating', 'mean'),
    avg_age=('age', 'mean'),
    avg_market_value=('market_value_eur', 'mean')
).round(2).sort_values('avg_rating', ascending=False)
print(pos_summary)