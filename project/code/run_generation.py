"""Run only the generation experiments (RNN, LSTM, GRU) on the jokes corpus."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import (train_generator, plot_generation_curves, RESULTS_DIR,
                   FIGURES_DIR, DEVICE)

print(f"Device: {DEVICE}")
results = []
for rnn_type in ["rnn", "lstm", "gru"]:
    r = train_generator(rnn_type=rnn_type, hidden_dim=256, num_layers=2,
                        embed_dim=64, epochs=15, batch_size=128,
                        seq_len=120, lr=2e-3, dropout=0.2,
                        seed_text="Why did the")
    results.append(r)
    with open(os.path.join(RESULTS_DIR, "generation_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

plot_generation_curves(
    results, os.path.join(FIGURES_DIR, "generation_loss_curves.png"))

print("\n=== generation done ===")
for r in results:
    print(f"  {r['rnn_type'].upper()}: loss={r['final_loss']:.4f} "
          f"overlap={r['trigram_overlap_with_corpus']:.3f} "
          f"time={r['elapsed_seconds']:.1f}s")
