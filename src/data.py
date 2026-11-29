"""Data loading, vocabulary and PyTorch dataset for the SmSA sentiment corpus."""

from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {label: i for i, label in enumerate(LABELS)}

PAD, UNK = "<pad>", "<unk>"


def load_split(split: str) -> pd.DataFrame:
    """Read one split (train / valid / test) as a DataFrame with text and label columns."""
    path = DATA_DIR / f"{split}.tsv"
    df = pd.read_csv(path, sep="\t", header=None, names=["text", "label"], quoting=3)
    df["text"] = df["text"].astype(str).str.lower().str.strip()
    return df


def tokenize(text: str) -> list[str]:
    """The corpus is already lower-cased and space-tokenized, so splitting on spaces is enough."""
    return text.split()


class Vocab:
    """Word-to-index mapping built from the training split only."""

    def __init__(self, texts, min_freq: int = 2):
        counts = Counter(tok for t in texts for tok in tokenize(t))
        self.itos = [PAD, UNK] + sorted(w for w, c in counts.items() if c >= min_freq)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(tok, 1) for tok in tokenize(text)][:max_len]
        return ids or [1]

    def save(self, path):
        Path(path).write_text("\n".join(self.itos), encoding="utf-8")

    @classmethod
    def load(cls, path):
        vocab = cls.__new__(cls)
        vocab.itos = Path(path).read_text(encoding="utf-8").split("\n")
        vocab.stoi = {w: i for i, w in enumerate(vocab.itos)}
        return vocab


class SentimentDataset(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Vocab, max_len: int = 128):
        self.ids = [vocab.encode(t, max_len) for t in df["text"]]
        self.labels = [LABEL2ID[label] for label in df["label"]]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i]


def collate(batch):
    """Pad a batch to its longest sequence and keep the true lengths for packing."""
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs])
    padded = torch.zeros(len(seqs), int(lengths.max()), dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : len(s)] = torch.tensor(s)
    return padded, lengths, torch.tensor(labels)
