# ============================================================
# Project 8: Data Visualization
# ============================================================

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set visual style
sns.set_theme(style='whitegrid')

# Define file paths and load the featured dataset
base_dir = Path(__file__).resolve().parent
input_file = base_dir / 'Fifa_featured.csv'
charts_dir = base_dir / 'charts'
charts_dir.mkdir(exist_ok=True)

df = pd.read_csv(input_file)
if 'match_date' in df.columns:
    df['match_date'] = pd.to_datetime(df['match_date'], errors='coerce')

# Aggregate to one row per unique player for player-level visualizations
player_df = df.groupby(
    ['player_id', 'player_name', 'team', 'position'],
    as_index=False
).agg(
    age=('age', 'first'),
    height_cm=('height_cm', 'first'),
    weight_kg=('weight_kg', 'first'),
    market_value_eur=('market_value_eur', 'max'),
    overall_rating=('tournament_rating', 'first'),
    total_goals=('goals', 'sum'),
    total_assists=('assists', 'sum'),
    total_goal_contribution=('goal_contribution', 'sum'),
    games_played=('minutes_played', lambda s: int((s > 0).sum()))
)


def save_chart(filename: str) -> None:
    """Save the current matplotlib figure to charts_dir and close it."""
    plt.tight_layout()
    out_path = charts_dir / filename
    plt.savefig(out_path, dpi=150)
    plt.show()
    plt.close()
   
    print(f"Saved: {out_path}")


# 1. Histogram for player age
plt.figure(figsize=(8, 5))
sns.histplot(player_df['age'], bins=15, kde=True, color='steelblue')
plt.title('Distribution of Player Age')
plt.xlabel('Age')
plt.ylabel('Number of Players')
save_chart('01_age_histogram.png')

# 2. Histogram for player ratings (match-level player_rating > 0 for played appearances)
plt.figure(figsize=(8, 5))
played_ratings = df.loc[df['minutes_played'] > 0, 'player_rating']
sns.histplot(played_ratings, bins=20, kde=True, color='teal')
plt.title('Distribution of Player Match Ratings (Minutes Played > 0)')
plt.xlabel('Player Rating')
plt.ylabel('Frequency')
save_chart('02_player_ratings_histogram.png')

# 3. Bar chart of the top 15 players (by overall rating)
top_15 = player_df.sort_values('overall_rating', ascending=False).head(15)
plt.figure(figsize=(10, 6))
sns.barplot(data=top_15, x='overall_rating', y='player_name', palette='viridis', hue='player_name', legend=False)
plt.title('Top 15 Players by Overall Rating')
plt.xlabel('Overall Rating')
plt.ylabel('Player Name')
save_chart('03_top_15_players_bar.png')

# 4. Pie chart for player positions
pos_counts = player_df['position'].value_counts()
plt.figure(figsize=(7, 7))
plt.pie(
    pos_counts.values,
    labels=pos_counts.index,
    autopct='%1.1f%%',
    startangle=140,
    colors=sns.color_palette('pastel', len(pos_counts))
)
plt.title('Player Distribution by Position')
save_chart('04_positions_pie.png')

# 5. Box plot for market value (in millions of EUR)
plt.figure(figsize=(8, 5))
sns.boxplot(x=player_df['market_value_eur'] / 1e6, color='goldenrod')
plt.title('Box Plot of Player Market Value (Million EUR)')
plt.xlabel('Market Value (Million EUR)')
save_chart('05_market_value_boxplot.png')

# 6. Scatter plot of height vs weight
plt.figure(figsize=(8, 6))
sns.scatterplot(data=player_df, x='height_cm', y='weight_kg', hue='position', alpha=0.7)
plt.title('Player Height vs Weight by Position')
plt.xlabel('Height (cm)')
plt.ylabel('Weight (kg)')
save_chart('06_height_vs_weight_scatter.png')

# 7. Scatter plot of goals vs assists (player tournament totals)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=player_df, x='total_goals', y='total_assists', hue='position', alpha=0.7)
plt.title('Player Goals vs Assists by Position')
plt.xlabel('Total Goals')
plt.ylabel('Total Assists')
save_chart('07_goals_vs_assists_scatter.png')

# 8. Heatmap of correlations (key numerical metrics)
key_metrics = [
    'age', 'market_value_eur', 'minutes_played', 'goals', 'assists',
    'goal_contribution', 'shots', 'total_passes', 'distance_covered_km',
    'player_rating', 'performance_score'
]
plt.figure(figsize=(10, 8))
sns.heatmap(df[key_metrics].corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Heatmap of Key FIFA Metrics')
save_chart('08_correlation_heatmap.png')

# 9. Count plot of player positions
plt.figure(figsize=(8, 5))
sns.countplot(data=player_df, x='position', order=pos_counts.index, palette='Set2', hue='position', legend=False)
plt.title('Count of Players by Position')
plt.xlabel('Position')
plt.ylabel('Number of Players')
save_chart('09_positions_countplot.png')

# 10. Line chart showing trends over match_date (daily total goals & average rating)
daily_trends = (
    df.dropna(subset=['match_date'])
    .groupby('match_date', as_index=False)
    .agg(total_goals=('goals', 'sum'))
    .sort_values('match_date')
)
plt.figure(figsize=(11, 5))
sns.lineplot(data=daily_trends, x='match_date', y='total_goals', marker='o', color='crimson')
plt.title('Total Goals Scored Over Tournament Dates')
plt.xlabel('Match Date')
plt.ylabel('Total Goals')
plt.xticks(rotation=45)
save_chart('10_goals_trend_line.png')


def plot_games_bar(data: pd.DataFrame, title: str, palette: str, filename: str) -> None:
    """Plot a horizontal bar chart of games played for a player subset."""
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=data,
        x='games_played',
        y='player_name',
        palette=palette,
        hue='player_name',
        legend=False
    )
    for container in ax.containers:
        ax.bar_label(container, padding=3)
    plt.title(title)
    plt.xlabel('Games Played (Minutes > 0)')
    plt.ylabel('Player Name')
    save_chart(filename)


# 11. Top 10 players with the most games played
top_10_games = player_df.sort_values(
    ['games_played', 'overall_rating'], ascending=[False, False]
).head(10)
print("\n--- Top 10 Players by Most Games Played ---")
print(top_10_games[['player_name', 'team', 'position', 'games_played']].to_string(index=False))
plot_games_bar(
    top_10_games,
    'Top 10 Players by Most Games Played',
    'Blues_r',
    '11_top_10_most_games_played.png'
)

# 12. Bottom 10 players with the fewest games played
bottom_10_games = player_df.sort_values(
    ['games_played', 'overall_rating'], ascending=[True, True]
).head(10)
print("\n--- Bottom 10 Players by Least Games Played ---")
print(bottom_10_games[['player_name', 'team', 'position', 'games_played']].to_string(index=False))
plot_games_bar(
    bottom_10_games,
    'Bottom 10 Players by Least Games Played',
    'Reds',
    '12_bottom_10_least_games_played.png'
)

print(f"\nAll 12 visualizations saved in: {charts_dir}")
