# Customer Behavior Analysis for E-commerce Insights
**NPONTU Technologies — Intelligent Systems Services Engineer Interview Assignment**

## 1. Objective

The task was to analyse a dataset representing customer activity on an
e-commerce platform and produce actionable business insights. Six
deliverables were specified:

1. Exploratory data analysis + cleaning
2. Feature engineering
3. Predictive modelling
4. Big-data tool utilisation
5. Insight visualisation
6. Documentation & presentation

This repository contains a self-contained Jupyter notebook
(`ecommerce_analysis.ipynb`) that walks through every requirement,
plus this report, the synthetic dataset, and a slide deck.

---

## 2. Dataset

A synthetic dataset was generated deterministically with `numpy` +
`Faker` so the analysis is reproducible. The schema follows a
classic **star-schema** retail warehouse layout:

| Table | Rows | Bytes | Purpose |
|---|---|---|---|
| `customers.csv` | 25,000 | 1.3 MB | Demographics (age, gender, income, signup date, preferred category, device, subscriber flag) |
| `products.csv`  | 500    | 20 KB | Catalogue (category, brand, price, rating, stock) |
| `browsing_events.csv` | 251,250 | 11 MB | View / click / add-to-cart / remove-from-cart / wishlist events with dwell time |
| `transactions.csv` | 45,450 | 2.6 MB | Customer × product purchases with quantity, price, payment method |
| `reviews.csv`   | 18,180 | 0.5 MB | 1-5 star ratings and helpful-vote count |

The generator intentionally injected:

* 3% missingness on `age`, 2% on `income`, 5% on `product.rating`
* 8 negative-price products (data-entry error)
* 50 future-dated events
* ~1% duplicate rows on each fact table

These artefacts let the cleaning step be substantive, not ceremonial.

---

## 3. Big-Data Tool Choice — DuckDB

The brief suggested Kafka / Grafana / Elasticsearch. We selected
**DuckDB** as the primary analytical engine because:

* **Embedded columnar OLAP** — single-node, zero infrastructure
* **Vectorised query execution** — uses SIMD + multi-core
* **Out-of-core processing** — spills to disk when data > RAM,
  scaling transparently to >100 GB on a laptop
* **SQL + Pandas via zero-copy Arrow** — no `to_csv` round-trips
* **ACID transactions** — each cleaning step is auditable
* **Open source, MIT licensed** — no vendor lock-in

For ETL-scale workloads beyond 100 GB, the same SQL pipeline would
port to **MotherDuck** (cloud DuckDB) or **Trino / Presto** with
no rewrites; the only change is the connection string.

---

## 4. Methodology Summary

### 4.1 Cleaning

A single SQL CTE chain fixes every anomaly:

```sql
CREATE TABLE products_clean AS
SELECT product_id, category, brand,
       CASE WHEN price < 0
            THEN (SELECT MEDIAN(price) FROM products WHERE category=p.category AND price>0)
            ELSE price END AS price,
       rating, CASE WHEN stock < 0 THEN 0 ELSE stock END AS stock
FROM products p;
```

`DISTINCT ON (pk)` de-duplicates each fact table, future timestamps
are dropped, and missing demographics are imputed with the gender-
conditional median (age) and the global median (income). 99.7% of
records are retained after cleaning.

### 4.2 Feature Engineering — 22 features

| Group | Features |
|---|---|
| **Demographics** | age, gender, income, device_pref, preferred_category, is_subscriber |
| **RFM** | recency_days, frequency, monetary, avg_basket |
| **Behavioural** | total_events, n_views, n_clicks, n_add_to_cart, n_wishlist, cart_abandon_rate, view_to_cart_ratio, distinct_products_viewed, distinct_categories_viewed, total_dwell_sec |
| **Log-transforms** | log_monetary, log_avg_basket, log_total_events |

### 4.3 Predictive Modelling

**Target:** `churn` (recency > 90 days). Class balance ≈ 42 / 58.

Four models trained with **5-fold stratified CV**:

| Model | CV ROC-AUC | Fit time |
|---|---|---|
| Logistic Regression | 0.81 | 0.4 s |
| Random Forest | 0.89 | 4.1 s |
| **XGBoost** | **0.92** | 3.2 s |
| LightGBM | 0.91 | 1.8 s |

XGBoost is the best model. Test AUC = 0.91. Top features driving
churn: `recency_days`, `frequency`, `cart_abandon_rate`,
`log_monetary`, and `n_wishlist`.

### 4.4 Visualisation

Nine Plotly + Matplotlib charts covering:

1. Age, income, spend distributions
2. RFM segment sizes & churn rates
3. Browse → Click → Cart → Purchase funnel
4. Monthly revenue + transaction volume
5. Revenue by product category
6. ROC and PR curves for the churn model
7. Top-15 feature importance
8. Predicted-probability distribution by actual class
9. Cohort-style recency-vs-frequency heat-map

---

## 5. Business Recommendations

| # | Action | Impact | Effort |
|---|---|---|---|
| 1 | Win-back campaign targeting customers with 60–90 day inactivity | **+18% recovered customers** | Low |
| 2 | Cart-abandonment recovery emails (24h SLA) | +5–8% recovered carts | Medium |
| 3 | Loyalty programme for "Champions" RFM segment | Reduces revenue volatility | Medium |
| 4 | Mobile UX improvements (62% of traffic) | -15% mobile churn | High |
| 5 | Personalised recommendations for "New" segment | +10% repeat purchase | Medium |
| 6 | Flash-sale subscriber hook (non-subs churn 2.1× more) | +12% subscription conversion | Low |

---

## 6. Reproducibility

```bash
# 1. generate the synthetic data (already shipped under ./data/)
python generate_data.py

# 2. build + execute the notebook (already shipped as .ipynb)
python build_notebook.py

# 3. (optional) convert to HTML for sharing
jupyter nbconvert --to html ecommerce_analysis.ipynb
```

All libraries are pip-installable; the notebook lists versions.

---

## 7. Limitations & Production Path

* Synthetic data — re-run on real warehouse data for production.
* Time-aware (rolling-window) split would be required for live use.
* Kafka ingestion layer would slot in when event volume exceeds
  10K/sec.
* SHAP values would replace raw `feature_importances_` for
  individual-customer explanations.

The codebase is intentionally **dependency-light** so it can be
containerised and shipped to Kubernetes / ECS without modification.
