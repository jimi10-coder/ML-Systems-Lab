from pathlib import Path
import pandas as pd

# Define the dataset path
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "synthetic_products.csv"
)

# Load the dataset
df = pd.read_csv(DATA_PATH)

# 1. Dataset dimensions
print("\n--- DATASET SHAPE ---")
print(df.shape)

# 2. Column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# 3. Dataset information
print("\n--- DATASET INFORMATION ---")
df.info()

# 4. First five products
print("\n--- FIRST FIVE PRODUCTS ---")
print(df.head().to_string(index=False))

# 5. Missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# 6. Duplicate rows and product IDs
print("\n--- DUPLICATES ---")
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate IDs:", df["product_id"].duplicated().sum())

# 7. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe())

# 8. Products per sport
print("\n--- PRODUCTS PER SPORT ---")
print(df["sport"].value_counts())

# 9. Invalid values
print("\n--- INVALID VALUES ---")
print("Invalid prices:", (df["price"] <= 0).sum())

print(
    "Invalid ratings:",
    (~df["average_rating"].between(0, 5)).sum()
)

print(
    "Invalid rating counts:",
    (df["rating_number"] < 0).sum()
)

print("\nDataset inspection completed!")