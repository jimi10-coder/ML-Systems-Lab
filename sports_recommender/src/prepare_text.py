from pathlib import Path
import pandas as pd


# 1. Define file paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "cleaned_products.csv"
OUTPUT_FILE = BASE_DIR / "data" / "prepared_products.csv"


# 2. Load the cleaned dataset
df = pd.read_csv(INPUT_FILE)

print("Original dataset shape:", df.shape)


# 3. Select text columns
text_columns = [
    "title",
    "brand",
    "description",
    "features"
]


# 4. Prepare text columns
for column in text_columns:
    df[column] = (
        df[column]
        .fillna("")
        .astype(str)
        .str.strip()
    )


# 5. Combine text columns
df["combined_text"] = (
    df[text_columns]
    .agg(" ".join, axis=1)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)


# 6. Check the prepared text
empty_documents = df["combined_text"].eq("").sum()

print("Empty documents:", empty_documents)

if empty_documents > 0:
    raise ValueError("Empty product documents detected.")


# 7. Display sample results
print("\nSAMPLE PREPARED PRODUCTS")

for _, row in df.head(3).iterrows():
    print("\nProduct ID:", row["product_id"])
    print("Title:", row["title"])
    print("Combined text:", row["combined_text"])


# 8. Save the prepared dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nFinal dataset shape:", df.shape)
print("Dataset saved to:", OUTPUT_FILE)
print("Text preparation completed successfully!")