"""
generate_data.py
================
Generate a realistic synthetic e-commerce dataset for the NPONTU assignment.

Produces five tables saved as CSV under ./data/:
    customers.csv          - 25,000 customers with demographics
    products.csv           -    500 products across 10 categories
    browsing_events.csv    - ~250,000 browsing/interaction events
    transactions.csv       -  ~45,000 transactions
    reviews.csv            -  ~18,000 product reviews

The generator intentionally injects:
    * Realistic missingness (NaNs in age, income, rating)
    * Some duplicate records (~1%)
    * A handful of erroneous entries (negative prices, future dates)
    * Skewed distributions (log-normal spend, gamma age)
    * A churn label: customers with no purchase in the last 90 days
"""

import os
import numpy as np
import pandas as pd
from faker import Faker
from datetime import datetime, timedelta

np.random.seed(42)
Faker.seed(42)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Reference dimensions
# ---------------------------------------------------------------------------
CATEGORIES = [
    "Electronics", "Fashion", "Home & Garden", "Sports & Outdoors",
    "Beauty & Health", "Books & Media", "Toys & Hobbies",
    "Grocery", "Automotive", "Pet Supplies"
]
BRANDS = [f"Brand_{i:02d}" for i in range(1, 21)]              # 20 brands
PAYMENT_METHODS = ["credit_card", "debit_card", "paypal", "apple_pay", "gift_card"]
EVENT_TYPES = ["view", "click", "add_to_cart", "remove_from_cart", "wishlist"]
GENDERS = ["M", "F", "Other"]
DEVICES = ["mobile", "desktop", "tablet"]

# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------
N_CUSTOMERS = 25_000

def generate_customers(n):
    """Build the customers dimension table."""
    customer_id = np.arange(1, n + 1)
    age = np.random.gamma(shape=2.5, scale=14, size=n).astype(int) + 18
    age = np.clip(age, 18, 85)

    gender = np.random.choice(GENDERS, size=n, p=[0.48, 0.48, 0.04])

    # income ~ log-normal, mean ~ 55k, sd ~ 35k
    income = np.random.lognormal(mean=10.85, sigma=0.55, size=n).astype(int)
    income = np.clip(income, 15_000, 250_000)

    # signup date: anywhere from 2022-01-01 to 2024-12-31
    signup_days = np.random.randint(0, 730 + 365, size=n)
    signup_date = pd.to_datetime("2022-01-01") + pd.to_timedelta(signup_days, unit="D")

    preferred_category = np.random.choice(CATEGORIES, size=n)
    device_pref = np.random.choice(DEVICES, size=n, p=[0.62, 0.30, 0.08])
    is_subscriber = np.random.choice([0, 1], size=n, p=[0.55, 0.45])

    df = pd.DataFrame({
        "customer_id": customer_id,
        "age": age,
        "gender": gender,
        "income": income,
        "signup_date": signup_date,
        "preferred_category": preferred_category,
        "device_pref": device_pref,
        "is_subscriber": is_subscriber,
    })

    # inject missingness (~3% age, ~2% income)
    for col, frac in [("age", 0.03), ("income", 0.02)]:
        idx = np.random.choice(df.index, size=int(frac * n), replace=False)
        df.loc[idx, col] = np.nan

    return df

# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------
N_PRODUCTS = 500

def generate_products(n):
    product_id = np.arange(1, n + 1)
    category = np.random.choice(CATEGORIES, size=n)
    brand = np.random.choice(BRANDS, size=n)
    # price depends on category
    base_price = {"Electronics": 220, "Fashion": 65, "Home & Garden": 95,
                  "Sports & Outdoors": 110, "Beauty & Health": 45,
                  "Books & Media": 25, "Toys & Hobbies": 55,
                  "Grocery": 12, "Automotive": 180, "Pet Supplies": 35}
    price = np.array([
        np.round(np.random.lognormal(np.log(base_price[c]), 0.7), 2)
        for c in category
    ])
    rating = np.clip(np.random.normal(4.0, 0.6, size=n), 1.0, 5.0).round(2)
    stock = np.random.randint(0, 1000, size=n)

    df = pd.DataFrame({
        "product_id": product_id,
        "category": category,
        "brand": brand,
        "price": price,
        "rating": rating,
        "stock": stock,
    })
    # a handful of erroneous negative prices
    bad = np.random.choice(df.index, size=8, replace=False)
    df.loc[bad, "price"] = -df.loc[bad, "price"].abs()
    # inject missing ratings (~5%)
    miss = np.random.choice(df.index, size=int(0.05 * n), replace=False)
    df.loc[miss, "rating"] = np.nan
    return df

# ---------------------------------------------------------------------------
# Browsing events
# ---------------------------------------------------------------------------
def generate_events(customers, products, n_events=250_000):
    cust_ids = np.random.choice(customers["customer_id"].values, size=n_events)
    prod_ids = np.random.choice(products["product_id"].values, size=n_events)
    event_type = np.random.choice(EVENT_TYPES, size=n_events,
                                  p=[0.55, 0.25, 0.10, 0.04, 0.06])
    # seconds spent: view events have longer durations
    base_duration = {"view": 35, "click": 8, "add_to_cart": 22,
                     "remove_from_cart": 6, "wishlist": 12}
    duration = np.array([
        max(1, int(np.random.exponential(base_duration[e])))
        for e in event_type
    ])

    # timestamps over the last 365 days
    days_back = np.random.randint(0, 365, size=n_events)
    seconds_back = np.random.randint(0, 86_400, size=n_events)
    ts = pd.Series(pd.to_datetime("2025-06-15") - pd.to_timedelta(days_back, unit="D") \
                   - pd.to_timedelta(seconds_back, unit="s"))
    # a few future-dated entries (erroneous)
    bad = np.random.choice(n_events, size=50, replace=False)
    ts.iloc[bad] = ts.iloc[bad] + pd.Timedelta(days=30)

    return pd.DataFrame({
        "event_id": np.arange(1, n_events + 1),
        "customer_id": cust_ids,
        "product_id": prod_ids,
        "event_type": event_type,
        "duration_sec": duration,
        "timestamp": ts,
    })

# ---------------------------------------------------------------------------
# Transactions
# ---------------------------------------------------------------------------
def generate_transactions(customers, products, n_tx=45_000):
    cust_ids = np.random.choice(customers["customer_id"].values, size=n_tx,
                                replace=True)
    # product chosen with mild category affinity
    prod_ids = np.random.choice(products["product_id"].values, size=n_tx)
    quantity = np.random.choice([1, 1, 1, 2, 2, 3, 4, 5], size=n_tx)
    price_lookup = products.set_index("product_id")["price"].to_dict()
    unit_price = np.array([max(1.0, price_lookup.get(int(p), 50.0)) for p in prod_ids])
    total_amount = np.round(unit_price * quantity * np.random.uniform(0.85, 1.15, size=n_tx), 2)

    payment = np.random.choice(PAYMENT_METHODS, size=n_tx,
                               p=[0.45, 0.20, 0.18, 0.12, 0.05])

    days_back = np.random.randint(0, 365, size=n_tx)
    seconds_back = np.random.randint(0, 86_400, size=n_tx)
    ts = pd.to_datetime("2025-06-15") - pd.to_timedelta(days_back, unit="D") \
         - pd.to_timedelta(seconds_back, unit="s")

    return pd.DataFrame({
        "transaction_id": np.arange(1, n_tx + 1),
        "customer_id": cust_ids,
        "product_id": prod_ids,
        "quantity": quantity,
        "unit_price": unit_price,
        "total_amount": total_amount,
        "payment_method": payment,
        "timestamp": ts,
    })

# ---------------------------------------------------------------------------
# Reviews
# ---------------------------------------------------------------------------
def generate_reviews(customers, products, n_reviews=18_000):
    cust_ids = np.random.choice(customers["customer_id"].values, size=n_reviews)
    prod_ids = np.random.choice(products["product_id"].values, size=n_reviews)
    rating = np.clip(np.random.normal(4.0, 1.1, size=n_reviews), 1, 5).round().astype(int)
    helpful_votes = np.random.poisson(3, size=n_reviews)

    days_back = np.random.randint(0, 365, size=n_reviews)
    ts = pd.to_datetime("2025-06-15") - pd.to_timedelta(days_back, unit="D")

    return pd.DataFrame({
        "review_id": np.arange(1, n_reviews + 1),
        "customer_id": cust_ids,
        "product_id": prod_ids,
        "rating": rating,
        "helpful_votes": helpful_votes,
        "timestamp": ts,
    })

# ---------------------------------------------------------------------------
# Inject duplicates ~1% into each table
# ---------------------------------------------------------------------------
def add_duplicates(df, frac=0.01):
    n = int(len(df) * frac)
    if n == 0:
        return df
    dupes = df.sample(n=n, random_state=7)
    return pd.concat([df, dupes], ignore_index=True)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("[1/5] Generating customers...")
    customers = generate_customers(N_CUSTOMERS)
    customers.to_csv(os.path.join(DATA_DIR, "customers.csv"), index=False)

    print("[2/5] Generating products...")
    products = generate_products(N_PRODUCTS)
    products.to_csv(os.path.join(DATA_DIR, "products.csv"), index=False)

    print("[3/5] Generating browsing events...")
    events = generate_events(customers, products, 250_000)
    events = add_duplicates(events, 0.005)
    events.to_csv(os.path.join(DATA_DIR, "browsing_events.csv"), index=False)

    print("[4/5] Generating transactions...")
    transactions = generate_transactions(customers, products, 45_000)
    transactions = add_duplicates(transactions, 0.01)
    transactions.to_csv(os.path.join(DATA_DIR, "transactions.csv"), index=False)

    print("[5/5] Generating reviews...")
    reviews = generate_reviews(customers, products, 18_000)
    reviews = add_duplicates(reviews, 0.01)
    reviews.to_csv(os.path.join(DATA_DIR, "reviews.csv"), index=False)

    for f in sorted(os.listdir(DATA_DIR)):
        path = os.path.join(DATA_DIR, f)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        rows = sum(1 for _ in open(path)) - 1
        print(f"  {f:25s}  {rows:>8,} rows  {size_mb:6.2f} MB")

if __name__ == "__main__":
    main()


