from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Define project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "cleaned_products.csv"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load the cleaned dataset
df = pd.read_csv(DATA_PATH)

# Set visualization style
sns.set_theme(style="whitegrid")

print("--- EXPLORATORY DATA ANALYSIS ---")
print("Dataset shape:", df.shape)


# Function to save charts
def save_chart(filename):
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=150)
    plt.close()

    print(f"Chart saved: {filename}")


# 1. Product distribution by sport
plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    y="sport",
    order=df["sport"].value_counts().index
)

plt.title("Product Distribution by Sport")
plt.xlabel("Number of Products")
plt.ylabel("Sport")

save_chart("sport_distribution.png")


# 2. Price distribution
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="price",
    bins=15,
    kde=True
)

plt.title("Product Price Distribution")
plt.xlabel("Price (USD)")
plt.ylabel("Number of Products")

save_chart("price_distribution.png")


# 3. Average price by sport
average_prices = (
    df.groupby("sport")["price"]
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=average_prices.values,
    y=average_prices.index
)

plt.title("Average Price by Sport")
plt.xlabel("Average Price (USD)")
plt.ylabel("Sport")

save_chart("average_price_by_sport.png")


# 4. Relationship between price and rating
plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="price",
    y="average_rating",
    hue="sport"
)

plt.title("Relationship Between Price and Rating")
plt.xlabel("Price (USD)")
plt.ylabel("Average Rating")

plt.legend(
    title="Sport",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

save_chart("price_rating_relationship.png")


# 5. Brand distribution
plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    y="brand",
    order=df["brand"].value_counts().index
)

plt.title("Product Distribution by Brand")
plt.xlabel("Number of Products")
plt.ylabel("Brand")

save_chart("brand_distribution.png")


# 6. Most common product features
features = (
    df["features"]
    .fillna("")
    .str.split(",")
    .explode()
    .str.strip()
    .str.lower()
)

features = features[features.ne("")]

feature_counts = features.value_counts().head(15)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=feature_counts.values,
    y=feature_counts.index
)

plt.title("Most Common Product Features")
plt.xlabel("Frequency")
plt.ylabel("Feature")

save_chart("common_features.png")


# 7. Display statistical results
print("\n--- AVERAGE PRICE BY SPORT ---")
print(average_prices.round(2))

print("\n--- BRAND DISTRIBUTION ---")
print(df["brand"].value_counts())

print("\n--- MOST COMMON FEATURES ---")
print(feature_counts)

print("\n--- PRICE AND RATING CORRELATION ---")
print(df["price"].corr(df["average_rating"]))

print("\nEDA completed successfully!")
print("Charts saved to:", RESULTS_DIR)