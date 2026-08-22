import json
import numpy as np
from typing import Dict, List

def calculate_jevons_index(current_prices: List[float], base_prices: List[float]) -> float:
    """
    Jevons Index: Geometric mean of price relatives (P_t / P_0)
    Recommended by the ILO and IMF for elementary price aggregates.
    Computed in log space to avoid numerical under/overflow at scale.
    """
    if len(current_prices) != len(base_prices) or not current_prices:
        raise ValueError("Price arrays must be non-empty and matching in size.")
    if any(b <= 0 or c <= 0 for c, b in zip(current_prices, base_prices)):
        raise ValueError("Prices must be strictly positive.")

    log_relatives = [np.log(c / b) for c, b in zip(current_prices, base_prices)]
    return float(np.exp(np.mean(log_relatives)))

def calculate_laspeyres_index(category_indices: Dict[str, float], weights: Dict[str, float]) -> float:
    """
    Laspeyres Index: Weighted arithmetic sum of category indices.
    """
    covered = [cat for cat in category_indices if cat in weights]
    if not covered:
        raise ValueError("No overlap between category indices and weights.")
    # Renormalize over covered categories only; dividing by the full weight
    # sum would silently deflate the index whenever a category has no data.
    total_weight = sum(weights[cat] for cat in covered)
    weighted_sum = sum(category_indices[cat] * weights[cat] for cat in covered)
    return round(weighted_sum / total_weight, 4)

def compute_cedar_index_pipeline(extracted_items: List[dict], catalog_path="data/canonical_catalog.json"):
    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)

    catalog_lookup = {item["id"]: item for item in catalog["items"]}

    # 1. Collect observations per canonical item (an item observed at several
    #    retailers, or scraped more than once, must not be over-weighted)
    per_item_obs = {}
    dropped = 0
    for item in extracted_items:
        cid = item.get("canonical_id")
        price = item.get("price_per_standard_unit") or item.get("price_usd")
        if cid in catalog_lookup and price and price > 0:
            per_item_obs.setdefault(cid, []).append(price)
        elif cid and cid != "unmatched" and cid not in catalog_lookup:
            dropped += 1
    if dropped:
        print(f"[!] {dropped} matched items had canonical ids missing from the catalog and were excluded.")

    # 2. One price relative per canonical item: geometric mean of its observations
    categorized_prices = {}
    for cid, prices in per_item_obs.items():
        cat = catalog_lookup[cid]["category"]
        geo_mean_price = float(np.exp(np.mean(np.log(prices))))
        base_p = catalog_lookup[cid]["base_price_usd"]
        categorized_prices.setdefault(cat, {"current": [], "base": []})
        categorized_prices[cat]["current"].append(geo_mean_price)
        categorized_prices[cat]["base"].append(base_p)

    # 3. Compute Jevons index for each category
    category_indices = {}
    for cat, series in categorized_prices.items():
        if series["current"]:
            category_indices[cat] = calculate_jevons_index(series["current"], series["base"])

    if not category_indices:
        return {"category_indices": {}, "laspeyres_cas": None,
                "laspeyres_modern": None, "divergence_delta_pct": None,
                "error": "no matched items fed the index"}

    # 4. Calculate Divergence between CAS Weights and Modern Weights
    cas_index = calculate_laspeyres_index(category_indices, catalog["weights_cas"])
    modern_index = calculate_laspeyres_index(category_indices, catalog["weights_modern"])
    divergence_delta = round((modern_index - cas_index) * 100, 2)

    return {
        "category_indices": category_indices,
        "laspeyres_cas": cas_index,
        "laspeyres_modern": modern_index,
        "divergence_delta_pct": divergence_delta
    }

if __name__ == "__main__":
    sample_extracted = [
        {"canonical_id": "bread_arabic_white_large", "price_per_standard_unit": 1.05, "price_usd": 1.05},
        {"canonical_id": "fuel_gasoline_95_20l", "price_per_standard_unit": 27.60, "price_usd": 27.60}
    ]
    results = compute_cedar_index_pipeline(sample_extracted)
    print("Index Calculation Summary:")
    print(json.dumps(results, indent=2))