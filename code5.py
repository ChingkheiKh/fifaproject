# ============================================================
# Project 5: Team Analysis
# ============================================================

# Import required libraries
import pandas as pd
from pathlib import Path
pd.set_option('display.max_columns',None)
# Define file paths and load the featured dataset
base_dir = Path(__file__).resolve().parent
input_file = base_dir / 'Fifa_featured.csv'
df = pd.read_csv(input_file)

# Create a unique player table so player counts, age, and market value
# are not inflated by multiple match rows per player
player_df = df.groupby(['player_id', 'team'], as_index=False).agg(
    age=('age', 'first'),
    market_value_eur=('market_value_eur', 'max'),
    overall_rating=('tournament_rating', 'first')
)

# 1. Count players in each team
print("\n--- Player Count per Team ---")
team_counts = player_df.groupby('team')['player_id'].count().sort_values(ascending=False)
print(team_counts)

# 2. Average player rating for each team (Top 10)
print("\n--- Top 10 Teams by Average Player Rating ---")
team_rating = (
    player_df.groupby('team')['overall_rating']
    .mean()
    .round(2)
    .sort_values(ascending=False)
)
print(team_rating.head(10))

# 3. Teams with the highest total market value (Top 10)
print("\n--- Top 10 Teams by Total Market Value (EUR) ---")
team_value = (
    player_df.groupby('team')['market_value_eur']
    .sum()
    .sort_values(ascending=False)
)
print(team_value.head(10))

# 4. Teams with the youngest average age (Top 10)
print("\n--- Top 10 Youngest Teams (Average Age) ---")
team_age = (
    player_df.groupby('team')['age']
    .mean()
    .round(2)
    .sort_values(ascending=True)
)
print(team_age.head(10))

# 5. Strongest attacking teams (goals, shots on target, xG, offensive contribution)
print("\n--- Top 10 Strongest Attacking Teams ---")
attack_df = df.groupby('team', as_index=False).agg(
    total_goals=('goals', 'sum'),
    total_assists=('assists', 'sum'),
    total_shots_on_target=('shots_on_target', 'sum'),
    total_xg=('expected_goals_xg', 'sum'),
    avg_offensive_contribution=('offensive_contribution', 'mean')
).round(2).sort_values(['total_goals', 'avg_offensive_contribution'], ascending=False)
print(attack_df.head(10))

# 6. Strongest defensive teams (fewest goals conceded, tackles, interceptions, defensive contribution)
print("\n--- Top 10 Strongest Defensive Teams ---")
defense_df = df.groupby('team', as_index=False).agg(
    total_tackles=('tackles', 'sum'),
    total_interceptions=('interceptions', 'sum'),
    total_clearances=('clearances', 'sum'),
    total_blocks=('blocks', 'sum'),
    avg_defensive_contribution=('defensive_contribution', 'mean'),
    total_goals_conceded=('goals_conceded', 'sum')
).round(2).sort_values(['avg_defensive_contribution', 'total_goals_conceded'], ascending=[False, True])
print(defense_df.head(10))