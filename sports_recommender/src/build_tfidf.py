from pathlib import Path
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz


# 1. Define file paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "prepared_products.csv"
MODEL_DIR = BASE_DIR / "data" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

VECTORIZER_FILE = MODEL_DIR / "tfidf_vectorizer.joblib"
MATRIX_FILE = MODEL_DIR / "tfidf_matrix.npz"
PRODUCT_IDS_FILE = MODEL_DIR / "product_ids.csv"


# 2. Load prepared dataset
df = pd.read_csv(INPUT_FILE)

documents = df["combined_text"].fillna("").astype(str)

print("Number of product documents:", len(documents))


# 3. Initialize TF-IDF vectorizer
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 1),
    norm="l2"
)


# 4. Learn vocabulary and transform documents
tfidf_matrix = vectorizer.fit_transform(documents)

feature_names = vectorizer.get_feature_names_out()


# 5. Inspect matrix
rows, columns = tfidf_matrix.shape

total_elements = rows * columns
nonzero_elements = tfidf_matrix.nnz

sparsity = (
    1 - nonzero_elements / total_elements
) * 100

print("\nTF-IDF MATRIX INFORMATION")
print("Matrix shape:", tfidf_matrix.shape)
print("Vocabulary size:", len(feature_names))
print("Matrix type:", type(tfidf_matrix).__name__)
print("Total elements:", total_elements)
print("Non-zero elements:", nonzero_elements)
print(f"Sparsity: {sparsity:.2f}%")


# 6. Display vocabulary sample
print("\nFIRST 30 VOCABULARY TERMS")
print(feature_names[:30])


# 7. Inspect first product vector
first_vector = tfidf_matrix[0].tocoo()

print("\nFIRST PRODUCT")
print("Product ID:", df.iloc[0]["product_id"])
print("Title:", df.iloc[0]["title"])

print("\nTF-IDF WEIGHTS")

for index, weight in zip(
    first_vector.col,
    first_vector.data
):
    print(f"{feature_names[index]}: {weight:.4f}")


# 8. Save model and product index
joblib.dump(vectorizer, VECTORIZER_FILE)

save_npz(MATRIX_FILE, tfidf_matrix)

df[["product_id"]].to_csv(
    PRODUCT_IDS_FILE,
    index=False
)


# 9. Measure saved file sizes
print("\nSAVED ARTIFACTS")

for file in [
    VECTORIZER_FILE,
    MATRIX_FILE,
    PRODUCT_IDS_FILE
]:
    size_kb = file.stat().st_size / 1024

    print(f"{file.name}: {size_kb:.2f} KB")


print("\nTF-IDF implementation completed successfully!")