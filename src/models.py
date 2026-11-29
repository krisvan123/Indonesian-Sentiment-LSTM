"""Recurrent text classifiers: SimpleRNN, LSTM and Bidirectional LSTM."""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class RNNClassifier(nn.Module):
    """Embedding -> recurrent layer(s) -> last hidden state -> dropout -> linear.

    cell: "rnn" (vanilla Elman RNN), "lstm", or "bilstm".
    """

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 3,
        cell: str = "lstm",
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.cell = cell
        self.bidirectional = cell == "bilstm"
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropout)

        rnn_cls = nn.RNN if cell == "rnn" else nn.LSTM
        self.rnn = rnn_cls(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * (2 if self.bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.embed_dropout(self.embedding(x))
        # Packing makes the RNN stop at each sentence's real end instead of reading padding.
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        h_n = hidden[0] if isinstance(hidden, tuple) else hidden  # LSTM returns (h_n, c_n)
        if self.bidirectional:
            last = torch.cat([h_n[-2], h_n[-1]], dim=1)  # forward + backward final states
        else:
            last = h_n[-1]
        return self.fc(self.dropout(last))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
