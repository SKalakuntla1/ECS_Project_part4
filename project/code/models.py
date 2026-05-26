"""
models.py
---------
RNN-based models for ECS 170 Stage 4.

Two model families:
  * TextClassifier — embedding + (RNN | LSTM | GRU) + linear head.
  * CharGenerator  — embedding + (RNN | LSTM | GRU) + linear head over chars.

Each model accepts a string `rnn_type` in {"rnn", "lstm", "gru"} so we can
run identical pipelines for the three architectures (used in 4-5 ablations).
"""

import torch
import torch.nn as nn


def _make_rnn(rnn_type: str, input_size: int, hidden_size: int,
              num_layers: int, dropout: float, batch_first: bool = True):
    """Factory: vanilla RNN, LSTM, or GRU sharing the same kwargs."""
    rnn_type = rnn_type.lower()
    common = dict(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        batch_first=batch_first,
        dropout=dropout if num_layers > 1 else 0.0,
    )
    if rnn_type == "rnn":
        return nn.RNN(nonlinearity="tanh", **common)
    if rnn_type == "lstm":
        return nn.LSTM(**common)
    if rnn_type == "gru":
        return nn.GRU(**common)
    raise ValueError(f"Unknown rnn_type {rnn_type!r}")


# --------------------------------------------------------------------------
# Classifier
# --------------------------------------------------------------------------
class TextClassifier(nn.Module):
    """Embedding -> RNN/LSTM/GRU -> last hidden -> Linear -> logits."""

    def __init__(self, vocab_size: int, num_classes: int = 2,
                 embed_dim: int = 100, hidden_dim: int = 128,
                 num_layers: int = 1, dropout: float = 0.3,
                 rnn_type: str = "lstm", pad_idx: int = 0):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.rnn = _make_rnn(rnn_type, embed_dim, hidden_dim, num_layers, dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, lengths=None):
        emb = self.embedding(x)                # (B, T, E)
        out, h = self.rnn(emb)                 # out: (B, T, H)
        if self.rnn_type == "lstm":
            h = h[0]                           # use the hidden state, not cell
        last = h[-1]                           # top layer's final hidden state
        last = self.dropout(last)
        return self.fc(last)                   # (B, num_classes)


# --------------------------------------------------------------------------
# Character-level generator
# --------------------------------------------------------------------------
class CharGenerator(nn.Module):
    """Char-level model that, given a sequence, predicts the next char at
    every timestep. Trained with cross-entropy on shifted targets."""

    def __init__(self, vocab_size: int, embed_dim: int = 64,
                 hidden_dim: int = 256, num_layers: int = 2,
                 dropout: float = 0.2, rnn_type: str = "lstm"):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = _make_rnn(rnn_type, embed_dim, hidden_dim, num_layers, dropout)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        emb = self.embedding(x)                # (B, T, E)
        out, hidden = self.rnn(emb, hidden)    # out: (B, T, H)
        out = self.dropout(out)
        logits = self.fc(out)                  # (B, T, V)
        return logits, hidden

    def init_hidden(self, batch_size: int, device):
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim,
                        device=device)
        if self.rnn_type == "lstm":
            c = torch.zeros_like(h)
            return (h, c)
        return h
