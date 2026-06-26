# Customer Behavior Analysis for E-commerce Insights

**NPONTU Technologies — Intelligent Systems Services Engineer Interview Assignment**

## Overview
This repository contains a complete end-to-end analytical pipeline simulating an e-commerce data environment. It includes synthetic data generation, exploratory data analysis, data cleaning, feature engineering, and predictive modeling (Churn Prediction). 

The solution explores various Big Data toolings, allowing it to scale from a laptop to a distributed cluster:
- **DuckDB & Pandas**: Used for fast, out-of-core embedded analytical workloads within the Jupyter Notebook.
- **Apache Spark (PySpark)**: Provided as an alternative script to demonstrate distributed data processing for feature engineering.
- **Elasticsearch & Kibana**: Provided as a Docker setup to simulate real-time search, aggregation, and dashboarding of browsing events.

## Prerequisites
- Python 3.9+
- Docker & Docker Compose (optional, for Elasticsearch stack)
- Java (optional, required if running the PySpark script locally)

## Getting Started

### 1. Setup Virtual Environment and Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Generate Synthetic Data
First, generate the synthetic e-commerce dataset (~15MB across 5 tables).
```bash
python generate_data.py
```
This will create a `data/` directory with `customers.csv`, `products.csv`, `browsing_events.csv`, `transactions.csv`, and `reviews.csv`.

### 3. Run the Jupyter Notebook Analysis
You can open the existing notebook or rebuild it using the builder script.
To rebuild the notebook (which runs all analysis, EDA, and model training via DuckDB):
```bash
python build_notebook.py
```
To view the results:
```bash
jupyter notebook ecommerce_analysis.ipynb
```

---

## Big Data Tool Demonstrations

To explicitly fulfill the prompt's requirements regarding Big Data platforms, two additional components are included:

### A. Distributed Processing with PySpark
To demonstrate how feature engineering (such as calculating RFM metrics) scales to massive datasets, run the Spark processing script:
```bash
python spark_processing.py
```
*Note: Ensure Java is installed and your `JAVA_HOME` is set correctly for PySpark to run.*

### B. Indexing to Elasticsearch (Kafka/Elasticsearch ecosystem)
To demonstrate the use of Elasticsearch for managing and querying large volumes of customer events, you can spin up a local Elastic stack.

1. Start the Elasticsearch and Kibana containers:
```bash
docker-compose up -d
```
2. Wait a few moments for Elasticsearch to become healthy (usually accessible at `http://localhost:9200`).
3. Run the indexing script to bulk upload the browsing events into the `ecommerce-events` index:
```bash
python index_to_elasticsearch.py
```
4. You can then open Kibana at `http://localhost:5601` to visualize the indexed data.
5. Tear down the stack when done:
```bash
docker-compose down
```

## Repository Structure
- `generate_data.py`: Script to generate the synthetic data.
- `build_notebook.py`: Script to programmatically build and execute the DuckDB-based Jupyter notebook.
- `ecommerce_analysis.ipynb`: The main analytical notebook containing EDA, Feature Engineering, and Churn Modeling.
- `spark_processing.py`: Script demonstrating PySpark for big data feature engineering.
- `index_to_elasticsearch.py`: Script demonstrating bulk indexing into Elasticsearch.
- `docker-compose.yml`: Infrastructure-as-code to deploy Elasticsearch and Kibana.
- `requirements.txt`: Python package dependencies.
