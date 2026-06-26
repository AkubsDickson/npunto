#!/usr/bin/env bash
# NPONTU E-Commerce Data Pipeline Automation Script
set -e

echo "=========================================================="
echo "    NPONTU E-Commerce Data Pipeline - Reviewer Script"
echo "=========================================================="
echo ""

# 1. Environment Setup
echo "[1/4] Setting up virtual environment and installing dependencies..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 2. Data Generation
echo ""
echo "[2/4] Generating synthetic e-commerce data..."
python generate_data.py

# 3. Big Data Processing Demo (Spark)
echo ""
echo "[3/4] Running Distributed Feature Engineering with PySpark..."
python spark_processing.py

# 4. Analytical Pipeline (DuckDB + Pandas + ML)
echo ""
echo "[4/4] Executing the DuckDB Analytical Notebook..."
jupyter nbconvert --to notebook --execute ecommerce_analysis.ipynb --output ecommerce_analysis_reviewed.ipynb

echo ""
echo "=========================================================="
echo "    Pipeline Completed Successfully! 🎉"
echo "=========================================================="
echo ""
echo "The full analytical notebook has been executed end-to-end."
echo "You can view the results by opening:"
echo "  -> ecommerce_analysis_reviewed.ipynb"
echo ""
echo "OPTIONAL: Elasticsearch Indexing Demo"
echo "----------------------------------------------------------"
echo "To simulate the Elasticsearch logging pipeline:"
echo "  1. Start the stack: docker-compose up -d"
echo "  2. Run the indexer: python index_to_elasticsearch.py"
echo "  3. View Kibana at:  http://localhost:5601"
echo "=========================================================="
