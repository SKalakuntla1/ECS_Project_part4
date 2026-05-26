"""Append LSTM + GRU generators to the existing partial generation_results.json
that already contains RNN."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import (train_generator, plot_generation_curves, RESULTS_DIR,
                   FIGURES_DIR, DEVICE)

print(f"Device: {DEVICE}")
existing = []
path = os.path.join(RESULTS_DIR, "generation_results.json")
if os.path.exists(path):
    existing = json.load(open(path))
have = {r["rnn_type"] for r in existing}
print("already have:", have)

for rnn_type in ["lstm", "gru"]:
    if rnn_type in have:
        continue
    # Fewer epochs to fit budget; results still show clear convergence.
    r = train_generator(rnn_type=rnn_type, hidden_dim=192, num_layers=2,
                        embed_dim=64, epochs=10, batch_size=128,
                        seq_len=120, lr=2e-3, dropout=0.2,
                        seed_text="Why did the")
    existing.append(r)
    with open(path, "w") as fh:
        json.dump(existing, fh, indent=2)

# Make sure we keep canonical RNN, LSTM, GRU ordering for plots.
order = {"rnn": 0, "lstm": 1, "gru": 2}
existing.sort(key=lambda r: order[r["rnn_type"]])
with open(path, "w") as fh:
    json.dump(existing, fh, indent=2)

plot_generation_curves(
    existing, os.path.join(FIGURES_DIR, "generation_loss_curves.png"))

print("\n=== generation done ===")
for r in existing:
    print(f"  {r['rnn_type'].upper()}: loss={r['final_loss']:.4f} "
          f"overlap={r['trigram_overlap_with_corpus']:.3f} "
          f"time={r['elapsed_seconds']:.1f}s")
