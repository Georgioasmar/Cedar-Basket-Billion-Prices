import json
import os
from collections import Counter

from normalize import normalize_listing

# Fresh hand-labeled samples that do NOT appear in data/labeled_dataset.json.
# These exercise the full two-tier pipeline including price extraction.
GOLD_SET = [
    {
        "raw_text": "AL FORNO ARABIC BREAD WHITE LARGE 850 G. $ 1.05 Rating: (3) Add",
        "expected_id": "bread_arabic_white_large",
        "expected_price": 1.05,
    },
    {
        "raw_text": "Pain D'or Pain Arabe Blanc Grand 825g $ 0.95",
        "expected_id": "bread_arabic_white_large",
        "expected_price": 0.95,
    },
    {
        "raw_text": "khobz arabi wassat abyad - Wooden Bakery $0.55",
        "expected_id": "bread_arabic_white_medium",
        "expected_price": 0.55,
    },
    {
        "raw_text": "CHAYEB DIET PITA BROWN SML 375G $ 0.70",
        "expected_id": "bread_arabic_brown_small",
        "expected_price": 0.70,
    },
    {
        "raw_text": "UNL 95 2,471,000 L.L. (Approx $27.61 USD)",
        "expected_id": "fuel_gasoline_95_20l",
        "expected_price": 27.61,
    },
    {
        "raw_text": "IPT UNL 98 Octane 2,489,000 L.L.",
        "expected_id": "fuel_gasoline_98_20l",
        "expected_price": 27.81,
    },
    {
        "raw_text": "Mazout Diesel 20 Liters 2,399,000 LBP",
        "expected_id": "fuel_diesel_20l",
        "expected_price": 26.80,
    },
    {
        "raw_text": "Gas (LPG) 1,250,000 L.L. per bottle",
        "expected_id": "fuel_lpg_10kg",
        "expected_price": 13.97,
    },
    {
        "raw_text": "Random Promo Item - Not In Catalog $ 4.50",
        "expected_id": "unmatched",
        "expected_price": 4.50,
    },
    {
        "raw_text": "SANITA FACIAL TISSUES 550 SHEETS $ 2.99",
        "expected_id": "unmatched",
        "expected_price": 2.99,
    },
]


def score(samples, title):
    total = len(samples)
    id_correct = 0
    price_correct = 0
    method_counts = Counter()
    failures = []

    for item in samples:
        res = normalize_listing(item["raw_text"])
        method_counts[res["extraction_method"]] += 1

        id_ok = res["canonical_id"] == item["expected_id"]
        pred_price = res["price_usd"]
        exp_price = item.get("expected_price")
        if exp_price is None:
            price_ok = pred_price is None
        else:
            price_ok = pred_price is not None and abs(pred_price - exp_price) < 0.05

        id_correct += id_ok
        price_correct += price_ok
        if not (id_ok and price_ok):
            failures.append({
                "sample": item["raw_text"],
                "expected": {"id": item["expected_id"], "price": exp_price},
                "predicted": {"id": res["canonical_id"], "price": pred_price,
                              "confidence": res["confidence"], "method": res["extraction_method"]},
            })

    print(f"\n{title} (N={total}):")
    print(f"  • Match accuracy:  {id_correct}/{total} = {id_correct/total:.1%}")
    print(f"  • Price accuracy:  {price_correct}/{total} = {price_correct/total:.1%}")
    print(f"  • Extraction tier: {dict(method_counts)}")

    if failures:
        print("  Failure taxonomy:")
        for f in failures:
            print(f"    [-] Input: '{f['sample']}'")
            print(f"        Expected: {f['expected']}")
            print(f"        Got:      {f['predicted']}")
    return id_correct / total


def run_evaluation():
    print("==============================================")
    print("  CedarIndex: Evaluation & Accuracy Harness")
    print("==============================================")

    # 1. Held-out validation split (never seen in training), if it exists
    if os.path.exists("data/val_split.json"):
        with open("data/val_split.json", "r", encoding="utf-8") as f:
            val = json.load(f)
        val_samples = [
            {"raw_text": x["raw_text"], "expected_id": x["canonical_id"], "expected_price": x.get("price")}
            for x in val
        ]
        # val_split lacks reliable price annotations for every row -> score match only
        total = len(val_samples)
        id_correct = 0
        for item in val_samples:
            res = normalize_listing(item["raw_text"])
            id_correct += res["canonical_id"] == item["expected_id"]
        print(f"\nHeld-out validation split (N={total}):")
        print(f"  • Match accuracy:  {id_correct}/{total} = {id_correct/total:.1%}")
    else:
        print("\n[!] data/val_split.json not found - run train_model.py to create the held-out split.")

    # 2. Fresh gold set, disjoint from all training data
    score(GOLD_SET, "Gold set - full pipeline")


if __name__ == "__main__":
    run_evaluation()
