from pathlib import Path
import pandas as pd
import numpy as np

# Define the dataset path
DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "cleaned_products.csv"
)

# Load the cleaned dataset
df = pd.read_csv(DATA_PATH)

# Define required columns
required_columns = [
    "product_id",
    "title",
    "sport",
    "brand",
    "price",
    "description",
    "features",
    "average_rating",
    "rating_number"
]

# Define supported sports
allowed_sports = {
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
}

# Store validation results
results = []


def check(condition, message):
    results.append(bool(condition))

    if condition:
        print(f"[PASS] {message}")
    else:
        print(f"[FAIL] {message}")


print("\n--- DATA VALIDATION ---\n")

# 1. Validate dataset structure
check(
    not df.empty,
    "Dataset is not empty"
)

check(
    set(required_columns).issubset(df.columns),
    "All required columns are present"
)

# Stop if required columns are missing
if not all(results):
    raise SystemExit("Dataset structure validation failed.")

# 2. Validate essential information
essential_columns = [
    "product_id", "title", "sport", "price"
]

check(
    df[essential_columns].notna().all().all(),
    "No missing essential values"
)

# 3. Validate text columns
text_columns = [
    "product_id", "title", "sport",
    "brand", "description", "features"
]

check(
    all(
        pd.api.types.is_string_dtype(df[col])
        for col in text_columns
    ),
    "Text columns have correct data types"
)

check(
    all(
        df[col].fillna("").str.strip().ne("").all()
        for col in ["product_id", "title", "sport"]
    ),
    "No empty essential text values"
)

# 4. Validate numerical data types
numeric_columns = [
    "price", "average_rating", "rating_number"
]

numeric_valid = all(
    pd.api.types.is_numeric_dtype(df[col])
    for col in numeric_columns
)

check(
    numeric_valid,
    "Numerical columns have correct data types"
)

# 5. Validate duplicates
check(
    not df.duplicated().any(),
    "No duplicate rows"
)

check(
    df["product_id"].is_unique,
    "All product IDs are unique"
)

# 6. Validate numerical values
if numeric_valid:

    check(
        (df["price"].gt(0) & np.isfinite(df["price"])).all(),
        "All prices are positive and finite"
    )

    ratings = df["average_rating"].dropna()

    check(
        ratings.between(0, 5).all(),
        "All available ratings are between 0 and 5"
    )

    counts = df["rating_number"].dropna()

    check(
        (
            counts.ge(0)
            & np.isfinite(counts)
            & counts.mod(1).eq(0)
        ).all(),
        "Rating counts are non-negative whole numbers"
    )

# 7. Validate sport categories
check(
    df["sport"].isin(allowed_sports).all(),
    "All sport categories are valid"
)

check(
    set(df["sport"].dropna()) == allowed_sports,
    "All 10 sports are represented"
)

# 8. Display final validation results
print("\n--- VALIDATION SUMMARY ---")

print("Total checks:", len(results))
print("Passed checks:", sum(results))
print("Failed checks:", len(results) - sum(results))

if all(results):
    print("\nDataset validation completed successfully!")
    print("The dataset is ready for the next stage.")
else:
    raise SystemExit("\nDataset validation failed.")