from pathlib import Path
import pandas as pd

# Define file paths
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

INPUT_PATH = DATA_DIR / "synthetic_products.csv"
OUTPUT_PATH = DATA_DIR / "cleaned_products.csv"

# Load the original dataset
df = pd.read_csv(INPUT_PATH)

original_count = len(df)

print("Original dataset shape:", df.shape)

# 1. Remove duplicate rows
df = df.drop_duplicates()

# 2. Standardize text columns
text_columns = [
    "product_id",
    "title",
    "sport",
    "brand",
    "description",
    "features"
]

for column in text_columns:
    df[column] = df[column].astype("string").str.strip()
    df[column] = df[column].replace("", pd.NA)

# 3. Convert numerical columns
numeric_columns = [
    "price",
    "average_rating",
    "rating_number"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column], errors="coerce"
    )

# 4. Handle missing values
df = df.dropna(
    subset=["product_id", "title", "sport", "price"]
)

df["brand"] = df["brand"].fillna("Unknown")
df["description"] = df["description"].fillna("")
df["features"] = df["features"].fillna("")

# 5. Standardize sport names
df["sport"] = df["sport"].str.lower()

allowed_sports = [
    "running",
    "football",
    "basketball",
    "fitness",
    "cycling",
    "tennis",
    "swimming",
    "boxing",
    "hiking",
    "volleyball"
]

df = df[df["sport"].isin(allowed_sports)]

# 6. Remove invalid numerical values
df = df[df["price"].gt(0) & df["price"].lt(float("inf"))]

df = df[
    df["average_rating"].between(0, 5)
    | df["average_rating"].isna()
]

df = df[
    (
        df["rating_number"].ge(0)
        & df["rating_number"].lt(float("inf"))
        & df["rating_number"].mod(1).eq(0)
    )
    | df["rating_number"].isna()
]

# 7. Remove duplicate product IDs
df = df.drop_duplicates(
    subset=["product_id"],
    keep="first"
)

# 8. Reset the index
df = df.reset_index(drop=True)

# 9. Save the cleaned dataset
df.to_csv(OUTPUT_PATH, index=False)

# 10. Display cleaning results
print("\n--- CLEANING RESULTS ---")
print("Original products:", original_count)
print("Cleaned products:", len(df))
print("Removed products:", original_count - len(df))
print("Final dataset shape:", df.shape)

print("\nProducts per sport:")
print(df["sport"].value_counts())

print("\nSaved to:", OUTPUT_PATH)
print("Data cleaning completed successfully!")