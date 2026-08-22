import sys
import os

# Ensure Python discovers internal modules inside src/
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from collectors.bread_spinneys import scrape_bread_category
from collectors.fuel_ipt import scrape_fuel_prices

def run_collection_pipeline():
    print("==============================================")
    print("  CedarIndex: Ingestion Layer (Layer 1)")
    print("==============================================")
    
    # 1. Ingest Food Staples (Spinneys)
    bread_data = scrape_bread_category()
    
    # 2. Ingest Transport Tariffs (IPT)
    fuel_data = scrape_fuel_prices()
    
    print("\n[✓] Ingestion complete.")
    print(f"    - Food Listings Ingested: {len(bread_data)}")
    print(f"    - Fuel Tariffs Ingested:  {len(fuel_data)}")
    print("    - Raw snapshots stored in 'data/raw/'")

if __name__ == "__main__":
    run_collection_pipeline()