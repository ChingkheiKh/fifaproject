# ============================================================
# Project 7: Correlation Analysis
# ============================================================

# Import required libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# Define file paths and load the featured dataset
base_dir = Path(__file__).resolve().parent
input_file = base_dir / 'Fifa_featured.csv'
df = pd.read_csv(input_file)

# Select numerical columns (exclude match date parts and jersey_number which are identifiers/calendar fields)
exclude_cols = ['jersey_number', 'match_year', 'match_month', 'match_day']
num_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in exclude_cols]

# 1. Calculate the correlation matrix
corr_matrix = df[num_cols].corr()

# Focused subset of key metrics for readable matrix display & heatmap
key_metrics = [
    'age', 'height_cm', 'weight_kg', 'bmi', 'market_value_eur',
    'minutes_played', 'goals', 'assists', 'goal_contribution',
    'shots', 'shots_on_target', 'expected_goals_xg', 'expected_assists_xa',
    'key_passes', 'total_passes', 'successful_passes', 'pass_accuracy',
    'dribbles_attempted', 'successful_dribbles', 'tackles', 'interceptions',
    'distance_covered_km', 'sprint_distance_km', 'top_speed_kmh',
    'player_rating', 'performance_score'
]
key_corr = df[key_metrics].corr()

# Compact 8x8 matrix of core metrics so column/row names fit cleanly on screen
compact_metrics = [
    'age', 'market_value_eur', 'minutes_played', 'goals',
    'assists', 'total_passes', 'distance_covered_km', 'player_rating'
]
compact_corr = df[compact_metrics].corr()

print("\n--- Correlation Matrix (Core Metrics, Readable View) ---")
print(compact_corr.round(2))

# Extract unique upper-triangle pairs to avoid duplicates and self-correlations (corr == 1.0)
upper_mask = np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1)
corr_pairs = (
    corr_matrix.where(upper_mask)
    .stack()
    .reset_index()
)
corr_pairs.columns = ['feature_1', 'feature_2', 'correlation']


def classify_strength(r: float) -> str:
    abs_r = abs(r)
    direction = "Positive" if r >= 0 else "Negative"
    if abs_r >= 0.70:
        return f"Strong {direction}"
    if abs_r >= 0.40:
        return f"Moderate {direction}"
    if abs_r >= 0.10:
        return f"Weak {direction}"
    return "No Relationship"


corr_pairs['strength'] = corr_pairs['correlation'].apply(classify_strength)
corr_pairs['correlation'] = corr_pairs['correlation'].round(3)

# 2. Identify strongly correlated variables (r >= 0.70)
strong_pos = (
    corr_pairs[corr_pairs['correlation'] >= 0.70]
    .sort_values('correlation', ascending=False)
    .reset_index(drop=True)
)
print(f"\n--- Strongly Positively Correlated Pairs (r >= 0.70): {len(strong_pos)} found ---")
print(strong_pos.head(15).to_string(index=False))

# 3. Identify negatively correlated variables (r < -0.15, most negative first)
neg_corr = (
    corr_pairs[corr_pairs['correlation'] < -0.15]
    .sort_values('correlation', ascending=True)
    .reset_index(drop=True)
)
print(f"\n--- Most Negatively Correlated Pairs (r < -0.15): {len(neg_corr)} found ---")
print(neg_corr.head(15).to_string(index=False))

# 4. Top correlations with key target metrics (player_rating & market_value_eur)
print("\n--- Top Features Correlated with player_rating ---")
rating_corr = corr_matrix['player_rating'].drop('player_rating').sort_values(ascending=False)
print("Strongest positive:")
print(rating_corr.head(10).round(3))
print("\nStrongest negative:")
print(rating_corr.tail(5).round(3))

print("\n--- Top Features Correlated with market_value_eur ---")
value_corr = corr_matrix['market_value_eur'].drop('market_value_eur').sort_values(ascending=False)
print("Strongest positive:")
print(value_corr.head(10).round(3))

# 5. Visualize the key correlation matrix with a Seaborn heatmap
plt.figure(figsize=(14, 11))
sns.heatmap(
    key_corr,
    annot=False,
    cmap='coolwarm',
    center=0,
    linewidths=0.4
)
plt.title('Correlation Heatmap of Key FIFA Player Metrics')
plt.tight_layout()
heatmap_path = base_dir / 'correlation_heatmap.png'
plt.savefig(heatmap_path, dpi=150)
plt.close()
print(f"\nCorrelation heatmap saved to: {heatmap_path}")

# 6. Interpretation & explanation of important variable relationships
print("\n--- Interpretation & Key Relationships ---")
print("1. Playing time & physical output: minutes_played strongly drives distance_covered_km, sprint_distance_km, and passing volume.")
print("2. Volume metrics move together: total_passes <-> successful_passes, shots <-> shots_on_target, and dribbles_attempted <-> successful_dribbles.")
print("3. Rating drivers: player_rating and performance_score move closely together and increase with minutes_played, goal_contribution, and passing/dribbling involvement.")
print("4. Negative relationships: defensive/goalkeeping metrics (e.g., saves, goals_conceded) and attacking/outfield volume metrics tend to correlate negatively because goalkeepers and outfielders have opposite roles.")
