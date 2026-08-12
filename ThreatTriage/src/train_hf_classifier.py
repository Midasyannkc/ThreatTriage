"""
train_hf_classifier.py

Trains a Hugging Face transformer text classifier on the alert_text field to
predict true-positive likelihood directly from the free-text alert message,
complementing the structured Spark features with a signal learned from
language.

IMPORTANT, stated plainly: this sandboxed build environment has no network
access to huggingface.co (verified: requests are blocked at the network
layer), so this script cannot download a pretrained checkpoint like
distilbert-base-uncased the way it would in a normal environment. Instead it:
  1. Trains a Hugging Face `tokenizers` BPE tokenizer from scratch on the
     alert corpus (no download required, tokenizers is a pure local library)
  2. Initializes a small DistilBERT-architecture model from the Hugging Face
     `transformers` library with RANDOM weights (config-only, no checkpoint
     download) and fine-tunes it end to end on the classification task

This is genuinely real, working Hugging Face code (transformers + tokenizers
libraries, real training loop, real evaluation), just trained from scratch
rather than fine-tuned from a pretrained checkpoint. To run this with a real
pretrained checkpoint once network access to huggingface.co is available,
change MODEL_CHECKPOINT below to "distilbert-base-uncased" and switch
AutoTokenizer/AutoModelForSequenceClassification.from_pretrained(...) calls
back on -- the training loop itself does not need to change.

Usage:
    python src/train_hf_classifier.py --db warehouse/threattriage.duckdb --out-dir models/hf_classifier
"""
import argparse
import os
import duckdb
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import ByteLevelBPETokenizer
from transformers import (
    DistilBertConfig,
    DistilBertForSequenceClassification,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

VOCAB_SIZE = 2000
MAX_LEN = 64


class AlertTextDataset(Dataset):
    """
    Encodes text using the raw `tokenizers` library tokenizer directly,
    bypassing transformers' PreTrainedTokenizerFast.__call__ wrapper. That
    wrapper has a version-compatibility bug in this environment (it calls
    the underlying tokenizer's enable_truncation with a `direction` kwarg
    the installed tokenizers version doesn't accept) that isn't worth
    fighting through repeated version pins; the raw tokenizer API used here
    is the same underlying Hugging Face `tokenizers` library either way.
    """
    def __init__(self, texts, labels, raw_tokenizer, max_len=MAX_LEN, pad_id=0):
        raw_tokenizer.enable_truncation(max_length=max_len)
        raw_tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>", length=max_len)
        encoded = raw_tokenizer.encode_batch(list(texts))

        self.input_ids = [e.ids for e in encoded]
        self.attention_mask = [e.attention_mask for e in encoded]
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor(self.input_ids[idx]),
            "attention_mask": torch.tensor(self.attention_mask[idx]),
            "labels": torch.tensor(self.labels[idx]),
        }


def load_alert_text(db_path: str):
    con = duckdb.connect(db_path, read_only=True)
    df = con.execute("SELECT alert_text, is_true_positive FROM fct_alerts").fetchdf()
    con.close()
    return df


def train_tokenizer(texts, tokenizer_dir):
    os.makedirs(tokenizer_dir, exist_ok=True)
    corpus_path = os.path.join(tokenizer_dir, "corpus.txt")
    with open(corpus_path, "w") as f:
        f.write("\n".join(texts))

    tok = ByteLevelBPETokenizer()
    tok.train(
        files=[corpus_path],
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>", "<cls>", "<sep>"],
    )
    tok.save_model(tokenizer_dir)
    return tokenizer_dir


def build_tokenizer_fast(tokenizer_dir):
    from tokenizers.implementations import ByteLevelBPETokenizer as ByteLevelBPE

    tok = ByteLevelBPE(
        os.path.join(tokenizer_dir, "vocab.json"),
        os.path.join(tokenizer_dir, "merges.txt"),
    )
    return tok


def build_model(vocab_size):
    config = DistilBertConfig(
        vocab_size=vocab_size,
        n_layers=2,
        n_heads=2,
        dim=64,
        hidden_dim=128,
        max_position_embeddings=MAX_LEN + 8,
        num_labels=2,
    )
    return DistilBertForSequenceClassification(config)


def evaluate(model, loader, device):
    model.eval()
    all_probs, all_labels, all_preds = [], [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
            preds = outputs.logits.argmax(dim=1).cpu().numpy()
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return all_labels, all_preds, all_probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=str, default="warehouse/threattriage.duckdb")
    parser.add_argument("--out-dir", type=str, default="models/hf_classifier")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    df = load_alert_text(args.db)
    print(f"Loaded {len(df):,} alerts for text classification.")

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["is_true_positive"]
    )

    tokenizer_dir = os.path.join(args.out_dir, "tokenizer")
    train_tokenizer(train_df["alert_text"], tokenizer_dir)
    tokenizer = build_tokenizer_fast(tokenizer_dir)

    train_ds = AlertTextDataset(train_df["alert_text"], train_df["is_true_positive"], tokenizer)
    test_ds = AlertTextDataset(test_df["alert_text"], test_df["is_true_positive"], tokenizer)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(vocab_size=tokenizer.get_vocab_size()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch, labels=labels)
            outputs.loss.backward()
            optimizer.step()
            total_loss += outputs.loss.item()
        print(f"Epoch {epoch + 1}/{args.epochs} - avg loss: {total_loss / len(train_loader):.4f}")

    y_true, y_pred, y_prob = evaluate(model, test_loader, device)
    print("\nClassification report (held-out test set, text-only signal):")
    print(classification_report(y_true, y_pred, digits=3))
    print(f"ROC-AUC: {roc_auc_score(y_true, y_prob):.4f}")

    model.save_pretrained(args.out_dir)
    print(f"\nSaved model to {args.out_dir}")


if __name__ == "__main__":
    main()
