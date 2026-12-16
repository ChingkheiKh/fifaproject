# ============================================================
# Project 4: Player Performance Analysis
# ============================================================

# Import required libraries
import pandas as pd
from pathlib import Path
pd.set_option('display.max_columns', None)  # Display all columns in the output

# Define file paths and load the featured dataset
base_dir = Path(__file__).resolve().parent
input_file = base_dir / 'Fifa_featured.csv'
df = pd.read_csv(input_file)

# IMPORTANT: Fifa.csv has match-level rows (multiple rows per player).
# Aggregate to one row per player so players aren't duplicated in rankings.
player_df = df.groupby(
    ['player_id', 'player_name', 'team', 'position'],
    as_index=False
).agg(
    matches_played=('match_id', 'nunique'),
    overall_rating=('tournament_rating', 'first'),
    avg_match_rating=('player_rating', 'mean'),
    total_goals=('goals', 'sum'),
    total_assists=('assists', 'sum'),
    total_goal_contribution=('goal_contribution', 'sum'),
    market_value_eur=('market_value_eur', 'max')
)
player_df['avg_match_rating'] = player_df['avg_match_rating'].round(2)

# 1. Top 20 players based on overall rating
print("\n--- Top 20 Players by Overall Rating ---")
top_20_rating = player_df.sort_values('overall_rating', ascending=False).head(20)
print(top_20_rating[['player_name', 'team', 'position', 'overall_rating', 'matches_played']])

# 2. Players with the highest goals (Top 10)
print("\n--- Top 10 Goal Scorers ---")
top_goals = player_df.sort_values('total_goals', ascending=False).head(10)
print(top_goals[['player_name', 'team', 'position', 'total_goals', 'matches_played']])

# 3. Players with the highest assists (Top 10)
print("\n--- Top 10 Assist Providers ---")
top_assists = player_df.sort_values('total_assists', ascending=False).head(10)
print(top_assists[['player_name', 'team', 'position', 'total_assists', 'matches_played']])

# 4. Best goal contributors (Goals + Assists, Top 10)
print("\n--- Top 10 Goal Contributors (Goals + Assists) ---")
top_contributors = player_df.sort_values('total_goal_contribution', ascending=False).head(10)
print(top_contributors[['player_name', 'team', 'position', 'total_goals', 'total_assists', 'total_goal_contribution']])

# 5. Most valuable players (Top 10)
print("\n--- Top 10 Most Valuable Players (EUR) ---")
top_value = player_df.sort_values('market_value_eur', ascending=False).head(10)
print(top_value[['player_name', 'team', 'position', 'market_value_eur', 'overall_rating']])

# 6. Compare player performance by position
print("\n--- Player Performance Comparison by Position ---")
pos_perf = player_df.groupby('position', as_index=False).agg(
    player_count=('player_id', 'count'),
    avg_rating=('overall_rating', 'mean'),
    avg_goals=('total_goals', 'mean'),
    avg_assists=('total_assists', 'mean'),
    avg_goal_contribution=('total_goal_contribution', 'mean'),
    avg_market_value=('market_value_eur', 'mean')
).round(2).sort_values('avg_rating', ascending=False)
print(pos_perf)