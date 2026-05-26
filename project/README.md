# ECS 170 Project — Stage 4: RNNs for Text Classification and Generation

**Student:** Saahith Kalakuntla (920895078, skalakuntla@davis.edu)
**Course:** ECS 170 Artificial Intelligence — Spring 2026
**Team:** Solo

This repository contains my Stage 4 deliverable for the ECS 170 course project,
covering recurrent neural networks (RNN / LSTM / GRU) applied to two tasks
on the instructor-provided datasets.

## Tasks

- **4-A Text Classification.** Train a word-level RNN, LSTM, and GRU on
  IMDB-style movie reviews (positive vs. negative). Evaluated with
  accuracy, precision, recall, F1.
- **4-B Text Generation.** Train a character-level RNN, LSTM, and GRU on
  the 1,623-joke short-jokes corpus. Generate continuations from the
  three-word seed `"Why did the"` at three sampling temperatures.
- **4-5 Ablation.** Vary hidden size (64 / 128 / 192) and depth (1 / 2
  layers) on the LSTM classifier.

## Layout

```
code/
  data_utils.py            # Vocab + Dataset classes for IMDB and jokes
  models.py                # TextClassifier and CharGenerator (RNN/LSTM/GRU)
  train.py                 # Shared training and evaluation routines
  run_classification.py    # Driver: 4-3 + 4-5 classification
  run_generation.py        # Driver: 4-4 + 4-5 generation
  run_generation_resume.py # Continuation driver for the generation piece
  run_ablation.py          # Driver: 3.7 ablation
  make_architecture.py     # Renders the model architecture diagram
  build_report.js          # Renders the Stage 4 docx report
data/                      # Instructor-provided datasets (not committed; see below)
  text_classification/
    train/{pos,neg}/*.txt
    test/{pos,neg}/*.txt
  text_generation/
    data                   # CSV of 1,623 jokes
figures/                   # Plots used in the report
results/                   # JSON results + training logs
Stage4_Report.docx         # The final 4-page report
README.md                  # This file
```

The `data/` directory is omitted from this repo because the instructor-
provided `stage_4_data.zip` is course material. To reproduce, unzip it
into the project root so the paths above resolve.

## How to run

```bash
# 1. Install dependencies
pip install torch scikit-learn matplotlib numpy

# 2. Unzip the instructor data so that data/text_classification/ and
#    data/text_generation/ exist.

# 3. Run the three experiments (each saves JSON to results/ and PNG to figures/)
python3 code/run_classification.py
python3 code/run_generation.py
python3 code/run_ablation.py

# 4. Re-render the architecture diagram (optional — already in figures/)
python3 code/make_architecture.py

# 5. Re-build the Word report (requires Node.js and `npm install -g docx`)
node code/build_report.js
```

The driver scripts auto-select CUDA / Apple MPS / CPU. All runs reported
here were on CPU.

## Results summary

### Classification (3,000-review train, 1,000-review test)

| Model | Accuracy | Precision | Recall | F1 | Train time |
|-------|---------:|----------:|-------:|---:|----------:|
| RNN   | 0.5220 | 0.5192 | 0.5960 | 0.5549 | 50.7 s |
| LSTM  | 0.5730 | 0.6103 | 0.4040 | 0.4862 | 39.3 s |
| GRU   | 0.6360 | 0.6308 | 0.6560 | 0.6431 | 39.9 s |

The vanilla RNN sits near chance — the classic vanishing-gradient
failure mode on 150-token sequences — while LSTM and GRU successfully
learn, illustrating exactly why those gated variants exist.

### Generation (139,330-char jokes corpus)

| Model | Epochs | Final loss (nats/char) | Trigram overlap |
|-------|------:|-----------------------:|----------------:|
| RNN   | 15 | 1.6410 | 0.075 |
| LSTM  | 10 | 2.0378 | 0.050 |
| GRU   | 10 | 1.7578 | 0.061 |

All three learn joke-corpus structure (spaces, punctuation, `<end>`
separators, and openings like `"Why did the"`, `"What do you call a"`
emerge). Word-level coherence is not achieved — expected for a
char-level RNN with ~140K characters.

### Ablation (LSTM, 5 epochs)

| Configuration | Accuracy | F1 |
|---------------|---------:|---:|
| h = 64        | 0.5500 | 0.5975 |
| h = 128       | 0.5550 | 0.4137 |
| h = 192       | 0.5280 | 0.4408 |
| h = 128, L=2  | 0.5530 | 0.6221 |

The largest single-layer model overfits the most; the two-layer model
yields the most balanced precision/recall.

See `Stage4_Report.docx` for the complete write-up, figures, and
generated samples.
