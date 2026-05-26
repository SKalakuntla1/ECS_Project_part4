"""
data_utils.py
-------------
Dataset loading for ECS 170 Stage 4.

Classification: IMDB-style movie reviews stored as one .txt file per review,
in `text_classification/{train,test}/{pos,neg}/`. We build a word-level vocab
from the training set and produce padded integer sequences.

Generation: A CSV of short jokes (ID, Joke). We concatenate all jokes into a
single text stream with a "<end>" separator and train a character-level RNN
on overlapping windows of it.
"""

import csv
import os
import random
import re
from collections import Counter
from typing import List, Tuple

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


# --------------------------------------------------------------------------
# Word-level vocabulary for classification
# --------------------------------------------------------------------------
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

# Tokenizer: lowercase, strip HTML tags, keep words & apostrophes.
_html_re = re.compile(r"<br\s*/?>|<.*?>")
_word_re = re.compile(r"[A-Za-z']+")


def tokenize(text: str) -> List[str]:
    text = _html_re.sub(" ", text)
    return _word_re.findall(text.lower())


class WordVocab:
    def __init__(self, texts: List[str], min_freq: int = 5, max_size: int = 20000):
        counter = Counter()
        for t in texts:
            counter.update(tokenize(t))
        # PAD must be index 0 so we can use it as the embedding padding_idx.
        self.itos = [PAD_TOKEN, UNK_TOKEN]
        for tok, c in counter.most_common(max_size):
            if c < min_freq:
                break
            self.itos.append(tok)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text: str, max_len: int = 200) -> List[int]:
        ids = [self.stoi.get(tok, self.stoi[UNK_TOKEN]) for tok in tokenize(text)]
        return ids[:max_len]


# --------------------------------------------------------------------------
# Loading the IMDB-style classification dataset
# --------------------------------------------------------------------------
def load_imdb_split(split_dir: str, max_per_class: int = None,
                    seed: int = 42) -> Tuple[List[str], List[int]]:
    """Read every .txt file under split_dir/pos and split_dir/neg.
    Optionally subsample max_per_class reviews from each class."""
    rng = random.Random(seed)
    texts, labels = [], []
    for label, sub in [(1, "pos"), (0, "neg")]:
        folder = os.path.join(split_dir, sub)
        files = sorted(f for f in os.listdir(folder) if f.endswith(".txt"))
        if max_per_class is not None and len(files) > max_per_class:
            files = rng.sample(files, max_per_class)
        for fn in files:
            with open(os.path.join(folder, fn), "r",
                      encoding="utf-8", errors="ignore") as fh:
                texts.append(fh.read())
            labels.append(label)
    # Shuffle the combined list.
    idx = list(range(len(texts)))
    rng.shuffle(idx)
    texts = [texts[i] for i in idx]
    labels = [labels[i] for i in idx]
    return texts, labels


class ClassificationDataset(Dataset):
    def __init__(self, texts, labels, vocab: WordVocab, max_len: int = 200):
        self.encoded = []
        for t in texts:
            ids = vocab.encode(t, max_len=max_len)
            if not ids:
                ids = [vocab.stoi[UNK_TOKEN]]
            self.encoded.append(ids)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        ids = torch.tensor(self.encoded[idx], dtype=torch.long)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return ids, label


def collate_classification(batch, pad_idx: int = 0):
    seqs, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    padded = pad_sequence(seqs, batch_first=True, padding_value=pad_idx)
    labels = torch.stack(labels)
    return padded, lengths, labels


# --------------------------------------------------------------------------
# Character-level data for joke generation
# --------------------------------------------------------------------------
SEP = "\n<end>\n"   # joke separator; the model can learn to emit <end>.


def load_jokes_corpus(csv_path: str) -> str:
    """Concatenate all jokes from the CSV into a single training stream."""
    jokes = []
    with open(csv_path, "r", encoding="utf-8", errors="ignore", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            jokes.append(row[1].strip())
    return SEP.join(jokes)


class CharVocab:
    def __init__(self, text: str):
        self.itos = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text: str) -> List[int]:
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.itos[i] for i in ids)


class CharDataset(Dataset):
    """Fixed-length (input, target) pairs; target = input shifted by one."""

    def __init__(self, text: str, vocab: CharVocab, seq_len: int = 120,
                 stride: int = 60):
        ids = vocab.encode(text)
        self.seq_len = seq_len
        self.samples = []
        for start in range(0, len(ids) - seq_len - 1, stride):
            x = ids[start: start + seq_len]
            y = ids[start + 1: start + seq_len + 1]
            self.samples.append((x, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)
