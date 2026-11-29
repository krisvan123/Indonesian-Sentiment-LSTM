"""Predict the sentiment of new Indonesian sentences with a trained checkpoint.

Usage:
    python src/predict.py "makanan nya enak banget , pelayanan nya ramah"
    python src/predict.py --model bilstm "aplikasi nya sering error , kecewa"
"""

import argparse
from pathlib import Path

import torch

from data import LABELS, Vocab
from models import RNNClassifier

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="+")
    ap.add_argument("--model", default="lstm", choices=["rnn", "lstm", "bilstm"])
    ap.add_argument("--max_len", type=int, default=128)
    args = ap.parse_args()

    vocab = Vocab.load(ROOT / "checkpoints" / "vocab.txt")
    model = RNNClassifier(len(vocab), len(LABELS), cell=args.model)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{args.model}.pt"))
    model.eval()

    for text in args.texts:
        ids = vocab.encode(text.lower(), args.max_len)
        with torch.no_grad():
            probs = model(torch.tensor([ids]), torch.tensor([len(ids)])).softmax(1)[0]
        label = LABELS[int(probs.argmax())]
        scores = ", ".join(f"{l}={p:.2f}" for l, p in zip(LABELS, probs.tolist()))
        print(f"{label:8s} ({scores})  <- {text}")


if __name__ == "__main__":
    main()
