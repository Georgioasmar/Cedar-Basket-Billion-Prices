import os
import json
import time
from datetime import datetime
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9,ar;q=0.8,fr;q=0.7",
}

BREAD_URL = "https://www.spinneyslebanon.com/default/bakery/bread/arabic-bread.html"

def scrape_bread_category():
    os.makedirs("data/raw", exist_ok=True)
    print(f"[*] Ingesting bakery listings from: {BREAD_URL}")
    
    response = requests.get(BREAD_URL, headers=HEADERS, timeout=15)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    
    listings = []
    seen_texts = set()
    # Spinneys Magento catalog cards: match the exact "product-item" class token.
    # A substring match ("product-item" in class string) also hits nested
    # product-item-info / product-item-details wrappers and captures every
    # product 2-3 times, which biases the index.
    items = soup.find_all(["li", "div"], class_=lambda c: c and "product-item" in c.split())
    
    if not items:
        # Fallback text extractor if container classes change
        for text_block in soup.stripped_strings:
            if "$" in text_block and any(term in text_block.upper() for term in ["BREAD", "PITA", "KAAK", "LOAVES", "AL FORNO"]):
                if text_block in seen_texts:
                    continue
                seen_texts.add(text_block)
                listings.append({
                    "raw_text": text_block,
                    "category": "food_bakery",
                    "source": BREAD_URL,
                    "timestamp": datetime.utcnow().isoformat()
                })
    else:
        for item in items:
            text = " ".join(item.get_text(separator=" ", strip=True).split())
            if "$" in text:
                if text in seen_texts:
                    continue
                seen_texts.add(text)
                listings.append({
                    "raw_text": text,
                    "category": "food_bakery",
                    "source": BREAD_URL,
                    "timestamp": datetime.utcnow().isoformat()
                })
                
    snapshot_file = f"data/raw/spinneys_bread_{int(time.time())}.json"
    with open(snapshot_file, "w", encoding="utf-8") as f:
        json.dump(listings, f, ensure_ascii=False, indent=2)
        
    print(f"[+] Saved {len(listings)} bread items to {snapshot_file}")
    return listings

if __name__ == "__main__":
    scrape_bread_category()