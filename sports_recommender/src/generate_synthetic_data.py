from pathlib import Path
import random
import pandas as pd

# Make the generated data reproducible
random.seed(42)

# Define the output directory
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Define sports and equipment
sports_equipment = {
    "Running": [
        "Running Shoes",
        "Marathon Shoes",
        "Trail Running Shoes",
        "Running Shorts",
        "Running Shirt",
        "Running Socks",
        "Running Belt",
        "Hydration Vest",
        "Running Jacket",
        "Running Cap"
    ],
    "Football": [
        "Football Boots",
        "Training Football",
        "Match Football",
        "Shin Guards",
        "Goalkeeper Gloves",
        "Football Jersey",
        "Football Shorts",
        "Football Socks",
        "Training Cones",
        "Football Goal"
    ],
    "Basketball": [
        "Basketball Shoes",
        "Indoor Basketball",
        "Outdoor Basketball",
        "Basketball Jersey",
        "Basketball Shorts",
        "Basketball Hoop",
        "Knee Pads",
        "Ankle Support",
        "Training Bib",
        "Ball Pump"
    ],
    "Fitness": [
        "Dumbbells",
        "Kettlebell",
        "Resistance Bands",
        "Exercise Mat",
        "Weight Bench",
        "Jump Rope",
        "Pull-Up Bar",
        "Gym Gloves",
        "Foam Roller",
        "Weightlifting Belt"
    ],
    "Cycling": [
        "Cycling Helmet",
        "Cycling Gloves",
        "Cycling Shoes",
        "Cycling Jersey",
        "Cycling Shorts",
        "Bike Lights",
        "Bike Lock",
        "Bike Pump",
        "Water Bottle",
        "Cycling Backpack"
    ],
    "Tennis": [
        "Tennis Racket",
        "Tennis Balls",
        "Tennis Shoes",
        "Tennis Bag",
        "Tennis Grip",
        "Tennis Net",
        "Tennis Shirt",
        "Tennis Shorts",
        "Wristbands",
        "Racket Strings"
    ],
    "Swimming": [
        "Swimming Goggles",
        "Swimming Cap",
        "Swimsuit",
        "Swimming Fins",
        "Kickboard",
        "Pull Buoy",
        "Swimming Paddles",
        "Swimming Bag",
        "Swimming Snorkel",
        "Ear Plugs"
    ],
    "Boxing": [
        "Boxing Gloves",
        "Punching Bag",
        "Hand Wraps",
        "Boxing Shoes",
        "Mouthguard",
        "Boxing Headgear",
        "Focus Mitts",
        "Speed Bag",
        "Boxing Shorts",
        "Boxing Jump Rope"
    ],
    "Hiking": [
        "Hiking Boots",
        "Hiking Backpack",
        "Trekking Poles",
        "Hiking Jacket",
        "Hiking Trousers",
        "Hiking Socks",
        "Headlamp",
        "Camping Tent",
        "Sleeping Bag",
        "Water Bottle"
    ],
    "Volleyball": [
        "Indoor Volleyball",
        "Beach Volleyball",
        "Volleyball Shoes",
        "Volleyball Net",
        "Volleyball Knee Pads",
        "Volleyball Jersey",
        "Volleyball Shorts",
        "Ankle Brace",
        "Volleyball Bag",
        "Training Volleyball"
    ]
}

# Fictional brands
brands = [
    "SportNova",
    "ActivePeak",
    "MotionFit",
    "ProMotion",
    "EnduroSport"
]

# General product characteristics
feature_options = [
    "lightweight",
    "durable",
    "comfortable",
    "beginner friendly",
    "high performance",
    "professional quality",
    "easy to use",
    "compact"
]

products = []
product_id = 1

# Generate products for each sport
for sport, equipment_list in sports_equipment.items():

    for equipment in equipment_list:

        brand = random.choice(brands)
        features = random.sample(feature_options, 3)

        product = {
            "product_id": f"P{product_id:04d}",
            "title": f"{brand} {equipment}",
            "sport": sport,
            "brand": brand,
            "price": round(random.uniform(10, 200), 2),
            "description": (
                f"{equipment} designed for {sport.lower()}. "
                f"Features include {', '.join(features)}."
            ),
            "features": ", ".join(features),
            "average_rating": round(random.uniform(3, 5), 1),
            "rating_number": random.randint(10, 2000)
        }

        products.append(product)
        product_id += 1

# Convert the product list into a DataFrame
df = pd.DataFrame(products)

# Save the dataset
output_path = DATA_DIR / "synthetic_products.csv"
df.to_csv(output_path, index=False)

# Display dataset information
print("Synthetic dataset created successfully!")
print(f"Dataset shape: {df.shape}")
print(f"Saved to: {output_path}")

print("\nProducts per sport:")
print(df["sport"].value_counts())

print("\nFirst five products:")
print(df.head())