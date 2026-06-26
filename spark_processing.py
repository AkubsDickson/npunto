"""
spark_processing.py
===================
This script demonstrates how to utilize Apache Spark (PySpark) 
for processing the e-commerce dataset at a big data scale. 

It replicates the core feature engineering tasks (like calculating 
customer lifetime value and RFM metrics) in a distributed manner.
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, sum as spark_sum, max as spark_max, datediff, lit

def process_data_with_spark():
    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("Ecommerce Customer Behavior Analysis") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    
    # Define data paths
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    transactions_path = os.path.join(data_dir, "transactions.csv")
    customers_path = os.path.join(data_dir, "customers.csv")
    
    if not os.path.exists(transactions_path) or not os.path.exists(customers_path):
        print("Data files not found. Please run generate_data.py first.")
        spark.stop()
        return

    print("Loading data into PySpark DataFrames...")
    # Read CSVs into Spark DataFrames
    transactions_df = spark.read.csv(transactions_path, header=True, inferSchema=True)
    customers_df = spark.read.csv(customers_path, header=True, inferSchema=True)

    print("Executing Feature Engineering (RFM Metrics)...")
    
    # Calculate RFM Metrics
    # R: Recency (days since last purchase)
    # F: Frequency (number of purchases)
    # M: Monetary (total spend)
    
    rfm_df = transactions_df.groupBy("customer_id").agg(
        spark_max("timestamp").alias("last_purchase_date"),
        count("transaction_id").alias("frequency"),
        spark_sum("total_amount").alias("monetary")
    )
    
    # Calculate recency (assuming 'current_date' is 2024-12-31 for the generated data)
    # In a real environment we would use current_date()
    # Here we find the max date in the dataset to act as 'today'
    max_date_row = transactions_df.agg(spark_max("timestamp")).collect()[0][0]
    
    # Add Recency
    rfm_df = rfm_df.withColumn(
        "recency_days", 
        datediff(lit(max_date_row), col("last_purchase_date"))
    )

    # Join with Demographics
    final_features_df = customers_df.join(rfm_df, on="customer_id", how="left")
    
    # Fill nulls for customers with no purchases
    final_features_df = final_features_df.fillna({
        "frequency": 0,
        "monetary": 0.0,
        "recency_days": 999  # very high recency for no purchases
    })

    print("Sample of Processed Features (Top 10):")
    final_features_df.select(
        "customer_id", "age", "gender", "recency_days", "frequency", "monetary"
    ).show(10)
    
    # Stop Spark Session
    print("Spark processing complete.")
    spark.stop()

if __name__ == "__main__":
    process_data_with_spark()
