"""Train and evaluate SimpleRNN, LSTM and BiLSTM sentiment classifiers.

Usage:
    python src/train.py                 # train all three models
    python src/train.py --models lstm   # train one model
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from data import LABELS, SentimentDataset, Vocab, collate, load_split
from models import RNNClassifier, count_parameters

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds, golds = [], []
    for x, lengths, y in loader:
        preds.extend(model(x, lengths).argmax(1).tolist())
        golds.extend(y.tolist())
    return np.array(golds), np.array(preds)


def run_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, n = 0.0, 0
    for x, lengths, y in loader:
        optimizer.zero_grad()
        loss = criterion(model(x, lengths), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # keeps RNN gradients from exploding
        optimizer.step()
        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / n


@torch.no_grad()
def eval_loss(model, loader, criterion):
    model.eval()
    total, n = 0.0, 0
    for x, lengths, y in loader:
        total += criterion(model(x, lengths), y).item() * len(y)
        n += len(y)
    return total / n


def train_model(cell, args, vocab, loaders, class_weights):
    set_seed(args.seed)
    model = RNNClassifier(
        len(vocab), len(LABELS), cell=cell,
        embed_dim=args.embed_dim, hidden_dim=args.hidden_dim, dropout=args.dropout,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_f1, best_epoch, patience_left = -1.0, 0, args.patience
    ckpt = CHECKPOINTS / f"{cell}.pt"
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, loaders["train"], criterion, optimizer)
        val_loss = eval_loss(model, loaders["valid"], criterion)
        y, p = predict(model, loaders["valid"])
        acc, f1 = accuracy_score(y, p), f1_score(y, p, average="macro")
        for k, v in zip(history, [epoch, train_loss, val_loss, acc, f1]):
            history[k].append(v)
        print(f"[{cell}] epoch {epoch:2d} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | val_acc {acc:.4f} | val_f1 {f1:.4f}")

        if f1 > best_f1:  # early stopping on validation macro-F1
            best_f1, best_epoch, patience_left = f1, epoch, args.patience
            torch.save(model.state_dict(), ckpt)
        else:
            patience_left -= 1
            if patience_left == 0:
                print(f"[{cell}] early stop, best epoch {best_epoch}")
                break

    train_time = time.time() - start
    model.load_state_dict(torch.load(ckpt))
    y, p = predict(model, loaders["test"])
    report = classification_report(y, p, target_names=LABELS, output_dict=True, digits=4)
    return {
        "model": cell,
        "parameters": count_parameters(model),
        "best_epoch": best_epoch,
        "epochs_run": len(history["epoch"]),
        "train_time_sec": round(train_time, 1),
        "best_val_macro_f1": round(best_f1, 4),
        "test_accuracy": round(accuracy_score(y, p), 4),
        "test_macro_f1": round(f1_score(y, p, average="macro"), 4),
        "test_weighted_f1": round(f1_score(y, p, average="weighted"), 4),
        "test_report": report,
        "confusion_matrix": confusion_matrix(y, p).tolist(),
        "history": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rnn", "lstm", "bilstm"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--min_freq", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    RESULTS.mkdir(exist_ok=True)
    CHECKPOINTS.mkdir(exist_ok=True)

    splits = {s: load_split(s) for s in ["train", "valid", "test"]}
    vocab = Vocab(splits["train"]["text"], min_freq=args.min_freq)
    vocab.save(CHECKPOINTS / "vocab.txt")
    print(f"vocab size: {len(vocab)}")

    datasets = {s: SentimentDataset(df, vocab, args.max_len) for s, df in splits.items()}
    g = torch.Generator().manual_seed(args.seed)
    loaders = {
        "train": DataLoader(datasets["train"], args.batch_size, shuffle=True, collate_fn=collate, generator=g),
        "valid": DataLoader(datasets["valid"], 256, collate_fn=collate),
        "test": DataLoader(datasets["test"], 256, collate_fn=collate),
    }

    # Inverse-frequency class weights: the neutral class is only ~10% of the training data.
    counts = np.bincount(datasets["train"].labels, minlength=len(LABELS))
    class_weights = torch.tensor(counts.sum() / (len(LABELS) * counts), dtype=torch.float)
    print("class weights:", dict(zip(LABELS, class_weights.round(decimals=3).tolist())))

    results = [train_model(cell, args, vocab, loaders, class_weights) for cell in args.models]
    out = {"config": vars(args), "vocab_size": len(vocab), "results": results}
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=2))

    print("\n=== Test set summary ===")
    for r in results:
        print(f"{r['model']:7s} acc {r['test_accuracy']:.4f} | macro-F1 {r['test_macro_f1']:.4f} | "
              f"params {r['parameters']:,} | time {r['train_time_sec']}s")


if __name__ == "__main__":
    main()
