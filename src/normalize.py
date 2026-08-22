import os
import re
import json
from typing import Optional, Dict, Any
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel, BertConfig, BertModel, BertTokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PEG_RATE = 89500.0          # Official BDL peg since July 2023
CONFIDENCE_THRESHOLD = 0.85  # Below this, the classifier abstains -> "unmatched". Precision beats coverage: a wrong match corrupts the index, an abstention is only a coverage gap.

# MiniLM-L6 architecture, used to rebuild the encoder offline when
# huggingface.co is unreachable. The checkpoint contains the full
# fine-tuned encoder, so load_state_dict overwrites everything anyway.
MINILM_L6_CONFIG = dict(
    vocab_size=30522, hidden_size=384, num_hidden_layers=6,
    num_attention_heads=12, intermediate_size=1536,
    max_position_embeddings=512, type_vocab_size=2,
)
LOCAL_VOCAB_PATH = "data/tokenizer/vocab.txt"


# ---------------------------------------------------------
# Local PyTorch Model Definition
# ---------------------------------------------------------
class RetailClassifier(nn.Module):
    def __init__(self, num_classes: int, model_name: str = MODEL_NAME):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(model_name)
        except Exception:
            # Offline fallback: same architecture, weights come from the checkpoint
            self.encoder = BertModel(BertConfig(**MINILM_L6_CONFIG))
        self.drop = nn.Dropout(p=0.3)
        self.out = nn.Linear(self.encoder.config.hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0, :]  # CLS token pooling
        x = self.drop(pooled)
        return self.out(x)


def load_tokenizer():
    try:
        tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        if tok.vocab_size >= 30000:
            return tok
    except Exception:
        pass
    # Offline fallback. NOTE: BertTokenizer(vocab_file=...) silently produces
    # an empty (size-5) vocab on transformers v5 - every token becomes [UNK]
    # and the model sees indistinguishable inputs. Build WordPiece explicitly.
    from tokenizers import BertWordPieceTokenizer
    from transformers import PreTrainedTokenizerFast
    bwp = BertWordPieceTokenizer(LOCAL_VOCAB_PATH, lowercase=True)
    return PreTrainedTokenizerFast(
        tokenizer_object=bwp._tokenizer,
        unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]",
    )


# ---------------------------------------------------------
# Model, Tokenizer & Catalog (Cached Singletons)
# ---------------------------------------------------------
_TOKENIZER = None
_LOCAL_MODEL = None
_ID2LABEL = None
_CATALOG = None


def get_local_model():
    global _TOKENIZER, _LOCAL_MODEL, _ID2LABEL

    if _LOCAL_MODEL is not None:
        return _TOKENIZER, _LOCAL_MODEL, _ID2LABEL

    model_path = "data/local_retail_model.pt"
    mapping_path = "data/label_mapping.json"

    if os.path.exists(model_path) and os.path.exists(mapping_path):
        with open(mapping_path, "r", encoding="utf-8") as f:
            mappings = json.load(f)

        _ID2LABEL = {int(k): v for k, v in mappings["id2label"].items()}
        _TOKENIZER = load_tokenizer()

        _LOCAL_MODEL = RetailClassifier(len(_ID2LABEL)).to(DEVICE)
        state = torch.load(model_path, map_location=DEVICE, weights_only=True)
        _LOCAL_MODEL.load_state_dict(state, strict=False)
        _LOCAL_MODEL.eval()
        return _TOKENIZER, _LOCAL_MODEL, _ID2LABEL

    return None, None, None


def load_catalog(catalog_path="data/canonical_catalog.json") -> dict:
    global _CATALOG
    if _CATALOG is None:
        with open(catalog_path, "r", encoding="utf-8") as f:
            _CATALOG = json.load(f)
    return _CATALOG


# ---------------------------------------------------------
# Deterministic Quantity & Unit Extraction
# ---------------------------------------------------------
def extract_price(raw_text: str) -> Optional[float]:
    """Returns USD price, converting pegged LBP amounts. None if no price found."""
    text = raw_text.strip().lower()

    # "$ 1.00", "$27.61", "usd 5"
    m = re.search(r'(?:\$|usd)\s*([0-9]+(?:\.[0-9]{1,2})?)', text)
    if not m:
        # "1.00 $", "27.61 usd"
        m = re.search(r'([0-9]+(?:\.[0-9]{1,2})?)\s*(?:\$|usd)', text)
    if m:
        return float(m.group(1))

    # Official LBP tariffs: "2,471,000 L.L." / "2471000 LBP" (pegged conversion)
    m = re.search(r'([0-9][0-9,]*)\s*(?:l\.l\.?|lbp)', text)
    if m:
        lbp_val = float(m.group(1).replace(",", ""))
        return round(lbp_val / PEG_RATE, 2)

    return None


_CURRENCY_STRIP = re.compile(r'([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:l\.l\.?|lbp)|(?:\$|usd)\s*[0-9.]+|[0-9.]+\s*(?:\$|usd)', re.IGNORECASE)
_PACK_RE = re.compile(r'\b([0-9]+(?:\.[0-9]+)?)\s*(kg|g|ml|l|loaves|pc|roll)\b', re.IGNORECASE)


def _convert(val: float, unit_str: str) -> tuple:
    if unit_str == "kg":
        return val * 1000, "g"
    if unit_str == "ml":
        return val / 1000, "l"
    return val, unit_str


def extract_pack_size_and_unit(raw_text: str, default_size: float = 1.0, default_unit: str = "unit") -> tuple:
    # Strip currency amounts first so "2,471,000 L.L." is never parsed as "...000 L" = liters
    text = _CURRENCY_STRIP.sub(" ", raw_text)
    candidates = []
    for m in _PACK_RE.finditer(text):
        val, unit_str = _convert(float(m.group(1)), m.group(2).lower())
        if val > 0:
            candidates.append((val, unit_str))
    if not candidates:
        return default_size, default_unit
    # A listing like "BROWN SMALL BAG 7 LOAVES 360 G" contains two pack
    # expressions; prefer the one in the catalog's standard unit so the
    # price can be rescaled coherently (grams vs loaves are incomparable).
    # Compare in converted space (kg->g, ml->l) so "kg" standards still match.
    _, std_unit_conv = _convert(1.0, str(default_unit).lower())
    for val, unit_str in candidates:
        if unit_str == std_unit_conv:
            return val, unit_str
    return candidates[0]


def extract_brand(raw_text: str) -> str:
    known_brands = ["Wooden Bakery", "Pain D'Or", "Al Forno", "Chayeb", "IPT", "Total", "Coral", "Sanita", "Min al Dayaa"]
    for b in known_brands:
        if b.lower() in raw_text.lower():
            return b
    return "Unknown"


def _standardize(price_usd: Optional[float], pack_size: float, unit: str,
                 std_size: float, std_unit: str) -> Optional[float]:
    """Rescale price to the catalog's standard pack. Only valid when the
    extracted unit matches the standard unit - rescaling a per-bag price
    against a gram standard produces nonsense (e.g. $1.15 -> $57.50)."""
    if price_usd is None:
        return None
    std_size_conv, std_unit_conv = _convert(std_size, str(std_unit).lower())
    if pack_size and pack_size > 0 and str(unit).lower() == std_unit_conv:
        return round((price_usd / pack_size) * std_size_conv, 4)
    return price_usd


# ---------------------------------------------------------
# Tier 1: Fast deterministic alias matching (handles the easy majority)
# ---------------------------------------------------------
def deterministic_regex_extract(raw_text: str, catalog: dict) -> Optional[Dict[str, Any]]:
    text = raw_text.strip().lower()
    price_usd = extract_price(raw_text)

    matched_item = None
    for item in catalog["items"]:
        for alias in item.get("aliases", []):
            if alias in text:
                matched_item = item
                break
        if matched_item:
            break

    if not matched_item:
        return None

    pack_size, unit = extract_pack_size_and_unit(
        raw_text,
        default_size=matched_item["standard_pack_size"],
        default_unit=matched_item["standard_unit"],
    )

    return {
        "canonical_id": matched_item["id"],
        "brand": extract_brand(raw_text),
        "pack_size": pack_size,
        "unit": unit,
        "price_usd": price_usd,
        "price_per_standard_unit": _standardize(price_usd, pack_size, unit, matched_item["standard_pack_size"], matched_item["standard_unit"]),
        "confidence": 0.98,
        "extraction_method": "regex_deterministic",
    }


# ---------------------------------------------------------
# Tier 2: Local PyTorch transformer classification (handles the messy tail)
# ---------------------------------------------------------
def local_pytorch_extract(raw_text: str, catalog: dict) -> Dict[str, Any]:
    tokenizer, model, id2label = get_local_model()
    price_usd = extract_price(raw_text)
    brand = extract_brand(raw_text)

    if model is None or id2label is None:
        return {
            "canonical_id": "unmatched",
            "brand": brand,
            "pack_size": 1.0,
            "unit": "unit",
            "price_usd": price_usd,
            "price_per_standard_unit": price_usd,
            "confidence": 0.0,
            "extraction_method": "local_untrained_fallback",
        }

    inputs = tokenizer(
        raw_text,
        truncation=True,
        padding="max_length",
        max_length=64,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(inputs["input_ids"], inputs["attention_mask"])
        probs = torch.softmax(logits, dim=-1)
        pred_idx = torch.argmax(probs, dim=-1).item()
        confidence = round(probs[0, pred_idx].item(), 4)

    canonical_id = id2label.get(pred_idx, "unmatched")

    # Abstain below the confidence threshold: a wrong match silently
    # corrupts the index, an abstention is just a coverage gap.
    if confidence < CONFIDENCE_THRESHOLD:
        canonical_id = "unmatched"

    catalog_lookup = {item["id"]: item for item in catalog["items"]}
    if canonical_id in catalog_lookup:
        std = catalog_lookup[canonical_id]
        pack_size, unit = extract_pack_size_and_unit(raw_text, std["standard_pack_size"], std["standard_unit"])
        price_per_std = _standardize(price_usd, pack_size, unit, std["standard_pack_size"], std["standard_unit"])
    else:
        pack_size, unit = extract_pack_size_and_unit(raw_text, 1.0, "unit")
        price_per_std = price_usd

    return {
        "canonical_id": canonical_id,
        "brand": brand,
        "pack_size": pack_size,
        "unit": unit,
        "price_usd": price_usd,
        "price_per_standard_unit": price_per_std,
        "confidence": confidence,
        "extraction_method": "local_pytorch_transformer",
    }


# ---------------------------------------------------------
# Master Normalization Entrypoint
# ---------------------------------------------------------
def normalize_listing(raw_text: str, catalog_path="data/canonical_catalog.json") -> Dict[str, Any]:
    catalog = load_catalog(catalog_path)

    # Tier 1: deterministic alias matching (fast, free, precise)
    res = deterministic_regex_extract(raw_text, catalog)
    if res is not None:
        return res

    # Tier 2: local neural classification for the ambiguous tail
    return local_pytorch_extract(raw_text, catalog)


if __name__ == "__main__":
    sample_tests = [
        "AL FORNO ARABIC BREAD WHITE LARGE. 825 G. $ 1.",
        "PAIN DOR ARABIC BREAD WHITE. 825 GBy Pain D'or. $ 1.",
        "UNL 95 2,471,000 L.L.",
        "Random Item Non-Food $ 12.50",
    ]

    print("==============================================")
    print("  CedarIndex: Local Normalization Test")
    print("==============================================")
    for test in sample_tests:
        print(f"\n[Raw Input]: '{test}'")
        extracted = normalize_listing(test)
        print(json.dumps(extracted, indent=2))
