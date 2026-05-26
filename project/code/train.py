"""
train.py
--------
End-to-end Stage 4 experiments on the real instructor-provided data:
  * Classification on IMDB-style movie reviews (text_classification/).
  * Generation on the Short Jokes corpus     (text_generation/data).
  * Ablation over RNN/LSTM/GRU and hidden size / depth.

Run:   python3 code/train.py
"""

import json
import os
import random
import time
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from torch.utils.data import DataLoader

from data_utils import (CharDataset, CharVocab, ClassificationDataset,
                        WordVocab, collate_classification, load_imdb_split,
                        load_jokes_corpus)
from models import CharGenerator, TextClassifier

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

CLS_TRAIN_DIR = os.path.join(DATA_DIR, "text_classification", "train")
CLS_TEST_DIR  = os.path.join(DATA_DIR, "text_classification", "test")
GEN_CSV       = os.path.join(DATA_DIR, "text_generation", "data")


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = pick_device()


# --------------------------------------------------------------------------
# Subsample IMDB once so all classifier runs share the same train/test set.
# 5,000 train + 2,000 test (balanced) -> tractable on CPU, still ≫1k samples.
# --------------------------------------------------------------------------
PER_CLASS_TRAIN = 1500
PER_CLASS_TEST  = 500
MAX_LEN         = 150
MIN_FREQ        = 5


_cached_classification = None
def get_classification_data():
    global _cached_classification
    if _cached_classification is not None:
        return _cached_classification
    print(f"loading IMDB ({PER_CLASS_TRAIN}/class train, "
          f"{PER_CLASS_TEST}/class test)…")
    tr_text, tr_lab = load_imdb_split(CLS_TRAIN_DIR,
                                      max_per_class=PER_CLASS_TRAIN, seed=SEED)
    te_text, te_lab = load_imdb_split(CLS_TEST_DIR,
                                      max_per_class=PER_CLASS_TEST, seed=SEED)
    vocab = WordVocab(tr_text, min_freq=MIN_FREQ)
    tr_ds = ClassificationDataset(tr_text, tr_lab, vocab, max_len=MAX_LEN)
    te_ds = ClassificationDataset(te_text, te_lab, vocab, max_len=MAX_LEN)
    print(f"  train={len(tr_ds)}  test={len(te_ds)}  vocab={len(vocab)}")
    _cached_classification = (tr_ds, te_ds, vocab)
    return _cached_classification


def train_classifier(rnn_type: str, hidden_dim: int = 128, num_layers: int = 1,
                     embed_dim: int = 100, epochs: int = 5, batch_size: int = 64,
                     lr: float = 1e-3, dropout: float = 0.3) -> Dict:
    print(f"\n=== Classifier [{rnn_type.upper()}] "
          f"(hidden={hidden_dim}, layers={num_layers}, dropout={dropout}) ===")
    tr_ds, te_ds, vocab = get_classification_data()

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                           collate_fn=collate_classification)
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False,
                           collate_fn=collate_classification)

    model = TextClassifier(
        vocab_size=len(vocab), num_classes=2, embed_dim=embed_dim,
        hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
        rnn_type=rnn_type, pad_idx=0,
    ).to(DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    train_losses, test_losses, test_accs = [], [], []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, lengths, y in tr_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logits = model(x, lengths)
            loss = crit(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        tr_loss = tot / n

        # Eval.
        model.eval()
        all_pred, all_true, vt, vn = [], [], 0.0, 0
        with torch.no_grad():
            for x, lengths, y in te_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                logits = model(x, lengths)
                loss = crit(logits, y)
                vt += loss.item() * x.size(0)
                vn += x.size(0)
                all_pred.extend(logits.argmax(-1).cpu().numpy().tolist())
                all_true.extend(y.cpu().numpy().tolist())
        te_loss = vt / vn
        acc = accuracy_score(all_true, all_pred)
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        test_accs.append(acc)
        print(f"epoch {epoch:>2}: train_loss={tr_loss:.4f}  "
              f"test_loss={te_loss:.4f}  test_acc={acc:.4f}")

    elapsed = time.time() - t0

    prec = precision_score(all_true, all_pred, average="binary")
    rec  = recall_score(all_true, all_pred, average="binary")
    f1   = f1_score(all_true, all_pred, average="binary")
    cm   = confusion_matrix(all_true, all_pred).tolist()

    result = {
        "rnn_type": rnn_type,
        "hidden_dim": hidden_dim, "num_layers": num_layers,
        "embed_dim": embed_dim, "dropout": dropout, "epochs": epochs,
        "train_losses": train_losses, "test_losses": test_losses,
        "test_accs": test_accs,
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "confusion_matrix": cm,
        "elapsed_seconds": elapsed,
        "vocab_size": len(vocab),
    }
    print(f"final: acc={acc:.4f}  prec={prec:.4f}  rec={rec:.4f}  "
          f"f1={f1:.4f}  ({elapsed:.1f}s)")
    return result


# --------------------------------------------------------------------------
# Character-level generation (jokes)
# --------------------------------------------------------------------------
def generate_text(model: CharGenerator, vocab: CharVocab, seed_text: str,
                  length: int = 500, temperature: float = 0.8) -> str:
    model.eval()
    ids = vocab.encode(seed_text)
    if not ids:
        raise ValueError("Seed text has no characters in the vocab.")
    out_ids = list(ids)
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    hidden = None
    with torch.no_grad():
        logits, hidden = model(x, hidden)
        for _ in range(length):
            last_logits = logits[0, -1] / max(temperature, 1e-6)
            probs = torch.softmax(last_logits, dim=-1)
            next_id = torch.multinomial(probs, 1).item()
            out_ids.append(next_id)
            x = torch.tensor([[next_id]], dtype=torch.long, device=DEVICE)
            logits, hidden = model(x, hidden)
    return vocab.decode(out_ids)


def train_generator(rnn_type: str, hidden_dim: int = 256, num_layers: int = 2,
                    embed_dim: int = 64, epochs: int = 25, batch_size: int = 128,
                    seq_len: int = 120, lr: float = 2e-3, dropout: float = 0.2,
                    seed_text: str = "Why did the") -> Dict:
    print(f"\n=== Generator [{rnn_type.upper()}] "
          f"(hidden={hidden_dim}, layers={num_layers}) ===")
    corpus = load_jokes_corpus(GEN_CSV)
    print(f"  corpus chars={len(corpus)}  unique={len(set(corpus))}")
    vocab = CharVocab(corpus)
    ds = CharDataset(corpus, vocab, seq_len=seq_len, stride=seq_len // 2)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = CharGenerator(
        vocab_size=len(vocab), embed_dim=embed_dim, hidden_dim=hidden_dim,
        num_layers=num_layers, dropout=dropout, rnn_type=rnn_type,
    ).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()

    losses = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            logits, _ = model(x)
            loss = crit(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        avg = tot / n
        losses.append(avg)
        print(f"epoch {epoch:>2}: loss={avg:.4f}")

    elapsed = time.time() - t0

    samples = {}
    for temp in [0.5, 0.8, 1.0]:
        samples[f"temp_{temp}"] = generate_text(
            model, vocab, seed_text=seed_text, length=500, temperature=temp)
        print(f"\n--- sample (temperature={temp}) ---")
        print(samples[f"temp_{temp}"])

    # Compare generation to corpus via word-trigram overlap.
    sample = samples["temp_0.8"]
    sample_words = sample.lower().split()
    corpus_words = corpus.lower().split()
    corpus_trigrams = set()
    for i in range(len(corpus_words) - 2):
        corpus_trigrams.add(tuple(corpus_words[i:i + 3]))
    if len(sample_words) >= 3:
        sample_trigrams = [tuple(sample_words[i:i + 3])
                           for i in range(len(sample_words) - 2)]
        hits = sum(1 for tg in sample_trigrams if tg in corpus_trigrams)
        overlap = hits / max(len(sample_trigrams), 1)
    else:
        overlap = 0.0

    result = {
        "rnn_type": rnn_type, "hidden_dim": hidden_dim,
        "num_layers": num_layers, "embed_dim": embed_dim,
        "epochs": epochs, "losses": losses, "samples": samples,
        "seed_text": seed_text,
        "trigram_overlap_with_corpus": overlap,
        "final_loss": losses[-1], "elapsed_seconds": elapsed,
        "vocab_size": len(vocab),
    }
    print(f"final loss={losses[-1]:.4f}  "
          f"trigram_overlap={overlap:.3f}  ({elapsed:.1f}s)")
    return result


# --------------------------------------------------------------------------
# Plotting
# --------------------------------------------------------------------------
def plot_classification_curves(results: List[Dict], outfile: str):
    plt.figure(figsize=(7, 4.2))
    for r in results:
        e = range(1, len(r["train_losses"]) + 1)
        plt.plot(e, r["train_losses"], label=f"{r['rnn_type'].upper()} train")
        plt.plot(e, r["test_losses"], linestyle="--",
                 label=f"{r['rnn_type'].upper()} test")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss")
    plt.title("Classification: training convergence (RNN vs LSTM vs GRU)")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(outfile, dpi=140)
    plt.close()


def plot_generation_curves(results: List[Dict], outfile: str):
    plt.figure(figsize=(7, 4.2))
    for r in results:
        plt.plot(range(1, len(r["losses"]) + 1), r["losses"],
                 label=r["rnn_type"].upper())
    plt.xlabel("Epoch")
    plt.ylabel("Cross-entropy loss (per char)")
    plt.title("Generation: training convergence (RNN vs LSTM vs GRU)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outfile, dpi=140)
    plt.close()


def plot_ablation(ablation: List[Dict], outfile: str, ylabel: str,
                  title: str, key: str):
    labels = [a["label"] for a in ablation]
    values = [a[key] for a in ablation]
    plt.figure(figsize=(7, 4.2))
    bars = plt.bar(labels, values, color="#4C72B0")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.ylim(0, max(values) * 1.15)
    plt.xticks(rotation=20, ha="right")
    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(outfile, dpi=140)
    plt.close()


# --------------------------------------------------------------------------
# Main experiment
# --------------------------------------------------------------------------
def main():
    print(f"Device: {DEVICE}")

    # 4-3 + 4-5 (classification): three RNN variants.
    cls_results = []
    for rnn_type in ["rnn", "lstm", "gru"]:
        r = train_classifier(rnn_type=rnn_type, hidden_dim=128, num_layers=1,
                             embed_dim=100, epochs=5, batch_size=64,
                             lr=1e-3, dropout=0.3)
        cls_results.append(r)
    with open(os.path.join(RESULTS_DIR, "classification_results.json"),
              "w") as fh:
        json.dump(cls_results, fh, indent=2)
    plot_classification_curves(
        cls_results,
        os.path.join(FIGURES_DIR, "classification_loss_curves.png"))

    # 4-4 + 4-5 (generation): three RNN variants on the jokes corpus.
    gen_results = []
    for rnn_type in ["rnn", "lstm", "gru"]:
        r = train_generator(rnn_type=rnn_type, hidden_dim=256, num_layers=2,
                            embed_dim=64, epochs=20, batch_size=128,
                            seq_len=120, lr=2e-3, dropout=0.2,
                            seed_text="Why did the")
        gen_results.append(r)
    with open(os.path.join(RESULTS_DIR, "generation_results.json"),
              "w") as fh:
        json.dump(gen_results, fh, indent=2)
    plot_generation_curves(
        gen_results,
        os.path.join(FIGURES_DIR, "generation_loss_curves.png"))

    # 3.7 Ablation: vary hidden dim and depth on the LSTM classifier.
    ablation = []
    for hd in [64, 128, 256]:
        r = train_classifier(rnn_type="lstm", hidden_dim=hd, num_layers=1,
                             embed_dim=100, epochs=4, dropout=0.3)
        ablation.append({
            "label": f"LSTM h={hd}",
            "rnn_type": "lstm",
            "hidden_dim": hd, "num_layers": 1,
            "accuracy": r["accuracy"], "f1": r["f1"],
            "precision": r["precision"], "recall": r["recall"],
        })
    r = train_classifier(rnn_type="lstm", hidden_dim=128, num_layers=2,
                         embed_dim=100, epochs=4, dropout=0.3)
    ablation.append({
        "label": "LSTM h=128, L=2",
        "rnn_type": "lstm", "hidden_dim": 128, "num_layers": 2,
        "accuracy": r["accuracy"], "f1": r["f1"],
        "precision": r["precision"], "recall": r["recall"],
    })
    with open(os.path.join(RESULTS_DIR, "ablation_results.json"),
              "w") as fh:
        json.dump(ablation, fh, indent=2)
    plot_ablation(ablation,
                  os.path.join(FIGURES_DIR, "ablation_accuracy.png"),
                  ylabel="Test accuracy",
                  title="Ablation: hidden size & depth (LSTM classifier)",
                  key="accuracy")

    # Summary printout.
    print("\n=== FINAL CLASSIFICATION RESULTS ===")
    print(f"{'Model':<10}{'Acc':>10}{'Prec':>10}{'Rec':>10}{'F1':>10}")
    for r in cls_results:
        print(f"{r['rnn_type'].upper():<10}"
              f"{r['accuracy']:>10.4f}{r['precision']:>10.4f}"
              f"{r['recall']:>10.4f}{r['f1']:>10.4f}")

    print("\n=== FINAL GENERATION RESULTS ===")
    print(f"{'Model':<10}{'FinalLoss':>12}{'TrigramOverlap':>18}")
    for r in gen_results:
        print(f"{r['rnn_type'].upper():<10}"
              f"{r['final_loss']:>12.4f}"
              f"{r['trigram_overlap_with_corpus']:>18.3f}")


if __name__ == "__main__":
    main()
