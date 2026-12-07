"""Generate a synthetic sales dataset with intentional anomalies.

Produces ``data/sales_data.csv`` (100 rows) with the columns
Date, Category, Product, Revenue_USD, Units_Sold, Region and injects
5-7 NaN values and 2-3 negative values into Revenue_USD.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

OUTPUT_PATH = Path(__file__).resolve().parent / "sales_data.csv"

CATEGORY_PRODUCTS = {
    "Electronics": ["Laptop", "Smartphone", "Headphones"],
    "Clothing": ["T-Shirt", "Jeans", "Jacket"],
    "Home": ["Lamp", "Chair", "Table"],
    "Sports": ["Yoga Mat", "Dumbbells", "Bicycle"],
    "Toys": ["Lego Set", "Doll", "Puzzle"],
}
REGIONS = ["North", "South", "East", "West"]

N_ROWS = 100
N_NAN = 6          # 5-7 missing values
N_NEGATIVE = 3     # 2-3 negative values
SEED = 42


def generate() -> pd.DataFrame:
    rng = random.Random(SEED)

    rows = []
    for _ in range(N_ROWS):
        category = rng.choice(list(CATEGORY_PRODUCTS))
        product = rng.choice(CATEGORY_PRODUCTS[category])
        rows.append(
            {
                "Date": f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                "Category": category,
                "Product": product,
                "Revenue_USD": round(rng.uniform(20.0, 500.0), 2),
                "Units_Sold": rng.randint(1, 50),
                "Region": rng.choice(REGIONS),
            }
        )

    df = pd.DataFrame(rows)

    # Inject anomalies into Revenue_USD (disjoint row indices).
    indices = list(range(N_ROWS))
    nan_indices = rng.sample(indices, N_NAN)
    remaining = [i for i in indices if i not in nan_indices]
    negative_indices = rng.sample(remaining, N_NEGATIVE)

    for i in nan_indices:
        df.loc[i, "Revenue_USD"] = float("nan")
    for i in negative_indices:
        df.loc[i, "Revenue_USD"] = round(-rng.uniform(5.0, 200.0), 2)

    return df


def main() -> None:
    df = generate()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    nan_count = int(df["Revenue_USD"].isna().sum())
    negative_count = int((df["Revenue_USD"] < 0).sum())
    print(f"Generated: {OUTPUT_PATH}")
    print(f"  rows                    : {len(df)}")
    print(f"  columns                 : {list(df.columns)}")
    print(f"  Revenue_USD NaN         : {nan_count}")
    print(f"  Revenue_USD negative    : {negative_count}")


if __name__ == "__main__":
    main()
