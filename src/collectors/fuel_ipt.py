import os
import re
import json
import time
from datetime import datetime
import requests
from bs4 import BeautifulSoup

IPT_URL = "https://www.iptgroup.com.lb/ipt/en/our-stations/fuel-prices"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
PEG_RATE = 89500.0  # Official BDL FX Cash Peg: 89,500 LBP/USD

def scrape_fuel_prices():
    os.makedirs("data/raw", exist_ok=True)
    print(f"[*] Ingesting official fuel tariffs from: {IPT_URL}")
    
    response = requests.get(IPT_URL, headers=HEADERS, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    
    fuel_records = []
    text_content = soup.get_text()
    
    # Matches patterns like "UNL 95 2,471,000 L.L." or "Diesel 2,399,000 L.L."
    matches = re.findall(r"(UNL\s*95|UNL\s*98|Diesel|Gas\s*\(LPG\))\s*([0-9,]+)\s*L\.L\.", text_content, re.IGNORECASE)
    
    for fuel_type, price_str in matches:
        price_lbp = float(price_str.replace(",", ""))
        price_usd = round(price_lbp / PEG_RATE, 2)
        
        fuel_records.append({
            "raw_text": f"{fuel_type} {price_str} L.L.",
            "fuel_type": fuel_type.strip(),
            "price_lbp": price_lbp,
            "price_usd": price_usd,
            "unit": "20L" if "LPG" not in fuel_type else "10kg",
            "source": IPT_URL,
            "timestamp": datetime.utcnow().isoformat()
        })
        
    snapshot_file = f"data/raw/fuel_tariffs_{int(time.time())}.json"
    with open(snapshot_file, "w", encoding="utf-8") as f:
        json.dump(fuel_records, f, ensure_ascii=False, indent=2)
        
    print(f"[+] Saved {len(fuel_records)} fuel tariffs to {snapshot_file}")
    return fuel_records

if __name__ == "__main__":
    scrape_fuel_prices()