"""
index_to_elasticsearch.py
=========================
This script indexes the generated synthetic e-commerce data into Elasticsearch.
It demonstrates the utilization of a Big Data stack (Elasticsearch + Kibana) 
to manage, search, and visualize large volumes of customer events.

Requirements:
    pip install elasticsearch pandas
"""

import os
import time
import pandas as pd
from elasticsearch import Elasticsearch, helpers

# Configure Elasticsearch client
# Ensure your docker-compose stack is running before executing this script
es = Elasticsearch(
    "http://localhost:9200",
    # If security is enabled, uncomment and add credentials
    # basic_auth=("elastic", "changeme") 
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

def index_browsing_events():
    """Reads browsing events and bulk indexes them into Elasticsearch."""
    index_name = "ecommerce-events"
    file_path = os.path.join(DATA_DIR, "browsing_events.csv")
    
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found. Please run generate_data.py first.")
        return

    print(f"Loading data from {file_path}...")
    # Load chunks if data is large
    df = pd.read_csv(file_path)
    
    # Preprocess datetimes
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Delete index if it exists to start fresh
    if es.indices.exists(index=index_name):
        print(f"Deleting existing index '{index_name}'...")
        es.indices.delete(index=index_name)
    
    # Create the index with a specific mapping
    mapping = {
        "mappings": {
            "properties": {
                "event_id": {"type": "keyword"},
                "customer_id": {"type": "keyword"},
                "product_id": {"type": "keyword"},
                "timestamp": {"type": "date"},
                "event_type": {"type": "keyword"},
                "user_session": {"type": "keyword"}
            }
        }
    }
    es.indices.create(index=index_name, **mapping)
    print(f"Created index '{index_name}'.")

    # Generator for bulk indexing
    def generate_actions():
        for _, row in df.iterrows():
            yield {
                "_index": index_name,
                "_source": {
                    "event_id": row['event_id'],
                    "customer_id": str(row['customer_id']) if pd.notna(row['customer_id']) else None,
                    "product_id": str(row['product_id']) if pd.notna(row['product_id']) else None,
                    "timestamp": row['timestamp'].isoformat(),
                    "event_type": row['event_type'],
                    "user_session": row['user_session']
                }
            }

    print("Bulk indexing documents. This may take a few moments...")
    start_time = time.time()
    
    success, failed = helpers.bulk(es, generate_actions(), chunk_size=1000)
    
    end_time = time.time()
    print(f"Successfully indexed {success} documents in {end_time - start_time:.2f} seconds.")

if __name__ == "__main__":
    # Wait for ES to be up (simple retry logic)
    print("Connecting to Elasticsearch...")
    for _ in range(10):
        try:
            if es.ping():
                print("Connected!")
                index_browsing_events()
                break
        except Exception:
            pass
        print("Waiting for Elasticsearch to start...")
        time.sleep(5)
    else:
        print("Could not connect to Elasticsearch. Make sure docker-compose is running.")
