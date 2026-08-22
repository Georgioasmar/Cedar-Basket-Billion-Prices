import json
import random
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from normalize import RetailClassifier, load_tokenizer

SEED = 42
VAL_FRACTION = 0.2
EPOCHS = 40
PATIENCE = 6


class RetailDataset(Dataset):
    def __init__(self, data, tokenizer, label2id, max_len=64):
        self.texts = [item["raw_text"] for item in data]
        self.labels = [label2id[item["canonical_id"]] for item in data]
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def stratified_split(data, val_fraction, rng):
    """Per-class split so every label appears in both train and validation."""
    by_class = defaultdict(list)
    for item in data:
        by_class[item["canonical_id"]].append(item)
    train, val = [], []
    for label, items in sorted(by_class.items()):
        rng.shuffle(items)
        n_val = max(1, round(len(items) * val_fraction))
        val.extend(items[:n_val])
        train.extend(items[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


@torch.no_grad()
def evaluate_split(model, loader, device):
    model.eval()
    correct = total = 0
    for batch in loader:
        logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        preds = logits.argmax(dim=-1).cpu()
        correct += (preds == batch["label"]).sum().item()
        total += len(preds)
    return correct / total if total else 0.0


def train_local_classifier():
    rng = random.Random(SEED)
    torch.manual_seed(SEED)

    with open("data/labeled_dataset.json", "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    labels = sorted({item["canonical_id"] for item in raw_data})
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for i, l in enumerate(labels)}

    with open("data/label_mapping.json", "w") as f:
        json.dump({"label2id": label2id, "id2label": id2label}, f)

    train_data, val_data = stratified_split(raw_data, VAL_FRACTION, rng)
    # Persist the held-out split so evaluate.py scores on data the model never saw
    with open("data/val_split.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    print(f"[*] Split: {len(train_data)} train / {len(val_data)} val (stratified, seed={SEED})")

    tokenizer = load_tokenizer()
    train_loader = DataLoader(RetailDataset(train_data, tokenizer, label2id), batch_size=8, shuffle=True)
    val_loader = DataLoader(RetailDataset(val_data, tokenizer, label2id), batch_size=8)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RetailClassifier(len(labels)).to(device)

    # If AutoModel.from_pretrained fell back to a random-init encoder (offline),
    # warm-start from the pretrained encoder inside an existing checkpoint -
    # fine-tuning from random init cannot work with a dataset this small.
    import os
    if os.path.exists("data/local_retail_model.pt"):
        prev = torch.load("data/local_retail_model.pt", map_location=device, weights_only=True)
        encoder_state = {k: v for k, v in prev.items() if k.startswith("encoder.")}
        model.load_state_dict(encoder_state, strict=False)
        print(f"[*] Warm-started encoder from existing checkpoint ({len(encoder_state)} tensors).")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    print(f"[*] Training local model on {device} (Classes: {len(labels)})...")
    best_val, best_epoch, epochs_since_best = 0.0, 0, 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            loss = criterion(logits, batch["label"].to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_acc = evaluate_split(model, train_loader, device)
        val_acc = evaluate_split(model, val_loader, device)
        print(f"  Epoch {epoch:>2}/{EPOCHS} - loss {total_loss:.4f} - train acc {train_acc:.2%} - val acc {val_acc:.2%}")

        if val_acc > best_val:
            best_val, best_epoch, epochs_since_best = val_acc, epoch, 0
            torch.save(model.state_dict(), "data/local_retail_model.pt")
        else:
            epochs_since_best += 1
            if epochs_since_best >= PATIENCE and train_acc >= 0.999:
                print(f"  Early stop: no val improvement for {PATIENCE} epochs.")
                break

    print(f"[✓] Best val accuracy {best_val:.2%} at epoch {best_epoch}; checkpoint saved to 'data/local_retail_model.pt'.")


if __name__ == "__main__":
    train_local_classifier()
