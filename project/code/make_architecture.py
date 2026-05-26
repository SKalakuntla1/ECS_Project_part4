"""Render architecture diagram showing both classifier and generator."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "architecture.png")

fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))


def block(ax, x, y, w, h, label, color="#cfe2f3"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                         linewidth=1.2, edgecolor="#333", facecolor=color)
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=9.5)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=14, color="#333", lw=1.2))


def draw(ax, title, stages, out_label):
    ax.set_xlim(0, 10); ax.set_ylim(0, 12); ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold")
    y, h, w, x = 10.5, 1.0, 7.0, 1.5
    for i, (lbl, color) in enumerate(stages):
        block(ax, x, y, w, h, lbl, color=color)
        y -= 1.7
    for i in range(len(stages) - 1):
        arrow(ax, x + w / 2, 10.5 + h - i * 1.7, x + w / 2,
              10.5 - (i + 1) * 1.7 + h - 0.04)
    ax.text(x + w / 2, y + 1.4, out_label, ha="center", va="top",
            fontsize=10, style="italic", color="#1f4e79")


classifier_stages = [
    ("Input: word ids (B × T)\nIMDB review, max 150 tokens", "#f0f0f0"),
    ("Embedding\n(vocab_size → 100)",                       "#d9ead3"),
    ("RNN / LSTM / GRU\n(hidden=128, layers=1)",            "#cfe2f3"),
    ("Take final hidden state h_T\n(B × 128)",              "#fff2cc"),
    ("Dropout(0.5) → Linear(128 → 2)\n→ Softmax",           "#fce5cd"),
]
draw(axes[0], "Classifier: TextClassifier", classifier_stages,
     "Output: P(positive), P(negative)")

generator_stages = [
    ("Input: char ids (B × T)\nseed: 'Why did the'",         "#f0f0f0"),
    ("Embedding\n(vocab_size → 64)",                         "#d9ead3"),
    ("RNN / LSTM / GRU\n(hidden=192-256, layers=2)",         "#cfe2f3"),
    ("All time steps (B × T × H)",                           "#fff2cc"),
    ("Linear(H → vocab_size)\n→ Softmax (per char)",         "#fce5cd"),
]
draw(axes[1], "Generator: CharGenerator", generator_stages,
     "Output: next-char distribution\n(sampled to extend text)")

plt.tight_layout()
plt.savefig(OUT, dpi=150, bbox_inches="tight")
plt.close()
print("wrote", OUT)
