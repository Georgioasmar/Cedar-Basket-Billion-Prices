# src/run_pipeline.py
import json
import glob
import os
from normalize import normalize_listing
from index import compute_cedar_index_pipeline

def run_full_pipeline():
    print("==============================================")
    print("  CedarIndex: End-to-End Execution")
    print("==============================================")
    
    # 1. Load latest raw scraped snapshots
    bread_files = sorted(glob.glob("data/raw/spinneys_bread_*.json"))
    fuel_files = sorted(glob.glob("data/raw/fuel_tariffs_*.json"))
    
    if not bread_files or not fuel_files:
        print("[!] Missing raw data snapshots in data/raw/. Run 'python src/collect.py' first.")
        return

    latest_bread = bread_files[-1]
    latest_fuel = fuel_files[-1]
    print(f"[*] Ingesting: {latest_bread} and {latest_fuel}")
    
    with open(latest_bread, "r", encoding="utf-8") as f:
        bread_raw = json.load(f)
    with open(latest_fuel, "r", encoding="utf-8") as f:
        fuel_raw = json.load(f)
        
    # Dedupe identical raw texts within the snapshot (nested-selector scrapes
    # and page re-renders produce exact duplicates that would bias the index)
    all_raw_entries = bread_raw + fuel_raw
    seen, deduped = set(), []
    for entry in all_raw_entries:
        t = entry.get("raw_text", "")
        if t and t not in seen:
            seen.add(t)
            deduped.append(entry)
    print(f"[*] Normalizing {len(deduped)} unique listings ({len(all_raw_entries) - len(deduped)} duplicates removed)...")

    # 2. Run two-tier normalization (regex first, local model for the tail)
    normalized_items, unmatched, priceless = [], 0, 0
    tier_counts = {}
    for entry in deduped:
        norm = normalize_listing(entry.get("raw_text", ""))
        tier_counts[norm["extraction_method"]] = tier_counts.get(norm["extraction_method"], 0) + 1
        if norm["canonical_id"] == "unmatched":
            unmatched += 1
        elif not norm.get("price_usd"):
            priceless += 1  # matched but no visible price -> cannot feed the index
        else:
            normalized_items.append(norm)

    print(f"[✓] Matched with price: {len(normalized_items)}  |  unmatched: {unmatched}  |  matched w/o price: {priceless}")
    print(f"[*] Extraction tier split: {tier_counts}")
    
    # Save normalized snapshot
    os.makedirs("data/processed", exist_ok=True)
    with open("data/processed/latest_normalized.json", "w", encoding="utf-8") as f:
        json.dump(normalized_items, f, indent=2)
        
    # 3. Compute Price Index
    print("\n[*] Calculating Jevons elementary indices and Laspeyres basket weights...")
    index_results = compute_cedar_index_pipeline(normalized_items)
    
    print("\n==============================================")
    print("  CedarIndex: Final Inflation Summary")
    print("==============================================")
    print(json.dumps(index_results, indent=2))

if __name__ == "__main__":
    run_full_pipeline()