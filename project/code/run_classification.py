"""Run only the classification experiments (RNN, LSTM, GRU) and save."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import (train_classifier, plot_classification_curves, RESULTS_DIR,
                   FIGURES_DIR, DEVICE)

print(f"Device: {DEVICE}")
results = []
for rnn_type in ["rnn", "lstm", "gru"]:
    r = train_classifier(rnn_type=rnn_type, hidden_dim=128, num_layers=1,
                         embed_dim=100, epochs=8, batch_size=64,
                         lr=1e-3, dropout=0.5)
    results.append(r)
    # Save incrementally so partial progress survives a timeout.
    with open(os.path.join(RESULTS_DIR, "classification_results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

plot_classification_curves(
    results, os.path.join(FIGURES_DIR, "classification_loss_curves.png"))
print("\n=== classification done ===")
for r in results:
    print(f"  {r['rnn_type'].upper()}: acc={r['accuracy']:.4f} "
          f"f1={r['f1']:.4f} time={r['elapsed_seconds']:.1f}s")
