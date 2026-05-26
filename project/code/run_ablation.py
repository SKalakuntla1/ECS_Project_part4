"""Run ablation: vary hidden size and depth on the LSTM classifier."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import (train_classifier, plot_ablation, RESULTS_DIR,
                   FIGURES_DIR, DEVICE)

print(f"Device: {DEVICE}")
ablation = []
for hd in [64, 128, 192]:
    r = train_classifier(rnn_type="lstm", hidden_dim=hd, num_layers=1,
                         embed_dim=100, epochs=5, dropout=0.5)
    ablation.append({
        "label": f"LSTM h={hd}",
        "rnn_type": "lstm",
        "hidden_dim": hd, "num_layers": 1,
        "accuracy": r["accuracy"], "f1": r["f1"],
        "precision": r["precision"], "recall": r["recall"],
    })
    with open(os.path.join(RESULTS_DIR, "ablation_results.json"), "w") as fh:
        json.dump(ablation, fh, indent=2)

r = train_classifier(rnn_type="lstm", hidden_dim=128, num_layers=2,
                     embed_dim=100, epochs=5, dropout=0.5)
ablation.append({
    "label": "LSTM h=128, L=2",
    "rnn_type": "lstm", "hidden_dim": 128, "num_layers": 2,
    "accuracy": r["accuracy"], "f1": r["f1"],
    "precision": r["precision"], "recall": r["recall"],
})
with open(os.path.join(RESULTS_DIR, "ablation_results.json"), "w") as fh:
    json.dump(ablation, fh, indent=2)

plot_ablation(ablation,
              os.path.join(FIGURES_DIR, "ablation_accuracy.png"),
              ylabel="Test accuracy",
              title="Ablation: hidden size & depth (LSTM classifier)",
              key="accuracy")

print("\n=== ablation done ===")
for a in ablation:
    print(f"  {a['label']}: acc={a['accuracy']:.4f} f1={a['f1']:.4f}")
