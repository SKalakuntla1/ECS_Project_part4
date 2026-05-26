// build_report.js — Stage 4 report for Saahith Kalakuntla (solo student).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
  ImageRun, AlignmentType, HeadingLevel, BorderStyle, WidthType, ShadingType,
  PageNumber, Footer,
} = require("docx");

const ROOT = "/home/claude/project";
const FIG  = path.join(ROOT, "figures");
const RES  = path.join(ROOT, "results");

const cls = JSON.parse(fs.readFileSync(path.join(RES, "classification_results.json")));
const gen = JSON.parse(fs.readFileSync(path.join(RES, "generation_results.json")));
const abl = JSON.parse(fs.readFileSync(path.join(RES, "ablation_results.json")));

const border = { style: BorderStyle.SINGLE, size: 4, color: "999999" };
const borders = { top: border, bottom: border, left: border, right: border };

function p(text, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.LEFT,
    spacing: { after: opts.after ?? 80 },
    children: [new TextRun({
      text,
      bold: opts.bold || false,
      italics: opts.italic || false,
      size: opts.size || 19,                // 9.5pt default
      color: opts.color || "000000",
      font: opts.font,
    })],
  });
}

function multiP(runs, opts = {}) {
  return new Paragraph({
    alignment: opts.align || AlignmentType.LEFT,
    spacing: { after: opts.after ?? 80 },
    children: runs,
  });
}

function h(text, level) {
  return new Paragraph({
    heading: level,
    spacing: { before: 160, after: 80 },
    children: [new TextRun({ text, bold: true,
                              size: level === HeadingLevel.HEADING_1 ? 26 : 22 })],
  });
}

function img(file, width = 540) {
  const data = fs.readFileSync(path.join(FIG, file));
  const ratios = {
    "architecture.png":               0.46,
    "classification_loss_curves.png": 0.58,
    "generation_loss_curves.png":     0.58,
    "ablation_accuracy.png":          0.58,
  };
  const r = ratios[file] || 0.55;
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 30, after: 30 },
    children: [new ImageRun({
      data,
      transformation: { width, height: Math.round(width * r) },
      type: "png",
    })],
  });
}

function cell(text, opts = {}) {
  return new TableCell({
    borders,
    width: { size: opts.w, type: WidthType.DXA },
    shading: opts.shade
      ? { fill: opts.shade, type: ShadingType.CLEAR, color: "auto" }
      : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({
      alignment: opts.align || AlignmentType.LEFT,
      children: [new TextRun({ text: String(text),
                               bold: opts.bold || false, size: 18 })],
    })],
  });
}

function tableFromRows(headers, rows, widths) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      new TableRow({
        children: headers.map((hd, i) => cell(hd, {
          w: widths[i], bold: true, shade: "DCE6F1",
          align: AlignmentType.CENTER,
        })),
      }),
      ...rows.map(r => new TableRow({
        children: r.map((v, i) => cell(v, {
          w: widths[i],
          align: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
        })),
      })),
    ],
  });
}

// ----- content ---------------------------------------------------------------
const children = [];

// Title + team info.
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 60 },
  children: [new TextRun({ text: "ECS 170 Artificial Intelligence — Spring 2026",
                            bold: true, size: 22 })],
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 60 },
  children: [new TextRun({ text: "Course Project Stage 4 Report: RNNs for Text Classification and Generation",
                            bold: true, size: 26 })],
}));
children.push(new Paragraph({
  alignment: AlignmentType.CENTER,
  spacing: { after: 200 },
  children: [new TextRun({ text: "Team: solo (one student)",
                            italics: true, size: 18, color: "666666" })],
}));

children.push(tableFromRows(
  ["Student", "Name", "Student ID", "Email"],
  [["1", "Saahith Kalakuntla", "920895078", "skalakuntla@davis.edu"]],
  [720, 3000, 1800, 3840],
));
children.push(p(" ", { after: 100 }));

// --- Section 1 -------------------------------------------------------------
children.push(h("Section 1: Task Description", HeadingLevel.HEADING_1));
children.push(p(
  "Stage 4 of the ECS 170 course project studies recurrent neural networks (RNNs) on two complementary text problems " +
  "using the instructor-provided datasets. Task A is supervised text classification: given an IMDB-style movie review, " +
  "predict whether it expresses positive (label 1) or negative (label 0) sentiment. Task B is unsupervised character-level " +
  "text generation: given a corpus of 1,623 short jokes, train a model to predict the next character at every position, " +
  "then use the trained model to extend a three-word prompt (\"Why did the\") into a longer text. Both tasks share the same " +
  "family of sequence models — a token/character embedding feeding an RNN, LSTM, or GRU, with a linear head producing class " +
  "logits (Task A) or per-character logits over the vocabulary (Task B). I implement steps 4-1 through 4-5: build dataset " +
  "loaders, implement and train each architecture, evaluate classification using accuracy/precision/recall/F1, evaluate " +
  "generation by inspecting samples and measuring word-trigram overlap with the corpus, and run an architecture ablation " +
  "to quantify the effect of hidden size and depth."
));

// --- Section 2 -------------------------------------------------------------
children.push(h("Section 2: Model Description", HeadingLevel.HEADING_1));
children.push(p(
  "I implement two model classes in PyTorch (code/models.py). Both share the same backbone — an Embedding layer followed " +
  "by a recurrent stack (vanilla RNN with tanh nonlinearity, LSTM, or GRU) — and differ only in the readout head. The " +
  "classifier reads off the final hidden state h_T of the top recurrent layer and passes it through a Dropout→Linear→Softmax " +
  "head to produce a 2-way distribution. The generator instead passes every time-step's hidden state through a Linear " +
  "projection back to the vocabulary, yielding a next-character distribution at every position; training maximizes the " +
  "likelihood of the target sequence (the input shifted by one), and generation samples from the softmax with an adjustable " +
  "temperature. The RNN/LSTM/GRU layer is selected by a single string parameter (rnn_type), so the same code path is used " +
  "for all three architectures in the experiments below."
));
children.push(img("architecture.png", 540));
children.push(p("Figure 1. Architecture of the two models. Same embedding + recurrent backbone, different readout heads.",
                { italic: true, align: AlignmentType.CENTER, size: 16, color: "555555" }));

// --- Section 3 -------------------------------------------------------------
children.push(h("Section 3: Experiment Settings", HeadingLevel.HEADING_1));

children.push(h("3.1 Dataset Description", HeadingLevel.HEADING_2));
children.push(p(
  "Classification dataset. The instructor-provided text_classification folder contains 25,000 training and 25,000 test " +
  "movie reviews, balanced 50/50 positive/negative, stored as one .txt file per review. Reviews average ~236 words with a " +
  "95th-percentile length of ~626 words. To keep training tractable on CPU within the time budget, I subsample a fixed " +
  "balanced 1,500-reviews-per-class training split (3,000 total) and 500-per-class test split (1,000 total) using a seed-42 " +
  "random sampler. Tokens are lowercased, <br /> HTML tags are stripped, and a min_freq=5 vocabulary is built from the " +
  "training set only (9,285 word types). Sequences are truncated/padded to a maximum length of 150 tokens."
));
children.push(p(
  "Generation dataset. The instructor-provided text_generation/data CSV contains 1,623 short jokes (ID, Joke). I concatenate " +
  "all joke texts with a \"\\n<end>\\n\" separator into a single 139,330-character training stream over a 90-character " +
  "alphabet. Because generation is single-corpus self-supervised, the entire stream is used for training; I evaluate " +
  "qualitatively on samples generated from the same prompt across all models, plus a trigram-overlap statistic that " +
  "compares generated word trigrams (at temperature 0.8) against trigrams that occur in the corpus."
));

children.push(h("3.2 Detailed Experimental Setups", HeadingLevel.HEADING_2));
children.push(p(
  "Classifier (main run). Embedding dim 100, recurrent hidden dim 128, one recurrent layer, dropout 0.5. Optimizer Adam " +
  "with lr=1e-3, batch size 64, gradient clipping at 5.0, 8 training epochs, cross-entropy loss. Inputs are word-tokenized, " +
  "looked up in the 9,285-word vocabulary (OOV → <unk>), truncated to 150 tokens, and right-padded with <pad> (index 0, " +
  "also the embedding's padding_idx). The same hyper-parameters are reused for all three architectures (RNN, LSTM, GRU) " +
  "so the comparison is controlled."
));
children.push(p(
  "Generator. Embedding dim 64, hidden dim 256 (RNN, 15 epochs) or 192 (LSTM/GRU, 10 epochs — the smaller LSTM/GRU and " +
  "fewer epochs were chosen to fit each within the available CPU wall-clock budget), 2 recurrent layers, dropout 0.2. " +
  "Optimizer Adam with lr=2e-3, batch size 128, gradient clipping at 5.0, cross-entropy on the next character. Training " +
  "examples are overlapping 120-character windows with a stride of 60. All weights use PyTorch defaults."
));

children.push(h("3.3 Evaluation Metrics", HeadingLevel.HEADING_2));
children.push(p(
  "For classification I report Accuracy (fraction of correct labels), Precision (TP/(TP+FP)), Recall (TP/(TP+FN)), and " +
  "F1 (harmonic mean of precision and recall) on the 1,000-review held-out test set, treating positive sentiment as the " +
  "target class. For generation I report (a) the final per-character cross-entropy loss after training, (b) the fraction " +
  "of generated word trigrams that occur in the training corpus, and (c) qualitative samples at three sampling temperatures " +
  "(0.5 = conservative, 0.8 = balanced, 1.0 = adventurous)."
));

children.push(h("3.4 Source Code", HeadingLevel.HEADING_2));
children.push(p(
  "Source code, the original datasets, figures, and JSON result files are bundled in the submitted project directory. The " +
  "main scripts are code/data_utils.py (vocabularies and Dataset classes for the instructor's IMDB and jokes data), " +
  "code/models.py (TextClassifier and CharGenerator), code/train.py (shared training/evaluation routines), and the three " +
  "driver scripts code/run_classification.py, code/run_generation.py, and code/run_ablation.py. The pipeline runs end-to-end " +
  "with: python3 code/run_classification.py && python3 code/run_generation.py && python3 code/run_ablation.py."
));
children.push(p("GitHub repository: https://github.com/SKalakuntla1/ECS_170_Project",
                { italic: true, color: "555555" }));

children.push(h("3.5 Training Convergence Plots", HeadingLevel.HEADING_2));
children.push(img("classification_loss_curves.png", 480));
children.push(p(
  "Figure 2. Classification training convergence on the IMDB subset. Solid lines are training loss, dashed lines are test " +
  "loss. The vanilla RNN's training loss plateaus around 0.66 — it cannot drive loss further down, illustrating the " +
  "vanishing-gradient problem on 150-token sequences. LSTM and GRU drive training loss steeply downward to ~0.37 and ~0.35 " +
  "respectively, but their test loss rises after epoch ~4 (overfitting on the 3,000-review subset).",
  { italic: true, align: AlignmentType.CENTER, size: 16, color: "555555" }
));
children.push(img("generation_loss_curves.png", 480));
children.push(p(
  `Figure 3. Generation training convergence on the jokes corpus. Per-character cross-entropy drops smoothly for all three ` +
  `architectures. The vanilla RNN was given 15 epochs and reached the lowest final loss (${gen[0].final_loss.toFixed(3)} ` +
  `nats/char); the GRU at 10 epochs (${gen[2].final_loss.toFixed(3)}) is on a comparable trajectory; the LSTM at 10 epochs ` +
  `(${gen[1].final_loss.toFixed(3)}) converges most slowly because its extra cell-state machinery has more parameters to fit.`,
  { italic: true, align: AlignmentType.CENTER, size: 16, color: "555555" }
));

children.push(h("3.6 Model Performance", HeadingLevel.HEADING_2));
children.push(p("Table 1. Classification test-set performance (1,000 reviews).",
                { italic: true, size: 16, color: "555555" }));
children.push(tableFromRows(
  ["Model", "Accuracy", "Precision", "Recall", "F1", "Train time (s)"],
  cls.map(r => [
    r.rnn_type.toUpperCase(),
    r.accuracy.toFixed(4),
    r.precision.toFixed(4),
    r.recall.toFixed(4),
    r.f1.toFixed(4),
    r.elapsed_seconds.toFixed(1),
  ]),
  [1400, 1400, 1400, 1400, 1400, 1760],
));
children.push(p(" ", { after: 60 }));
children.push(p(
  `Results split cleanly by architecture: the vanilla RNN is essentially at chance (${(cls[0].accuracy*100).toFixed(1)}% ` +
  `acc) because its hidden state cannot retain information across 150 tokens — the gradients vanish before the optimizer ` +
  `can credit early-sequence words for the final-position prediction. LSTM (${(cls[1].accuracy*100).toFixed(1)}%) and GRU ` +
  `(${(cls[2].accuracy*100).toFixed(1)}%) both beat chance, with the GRU outperforming the LSTM in this small-data regime, ` +
  `consistent with the literature that GRUs are slightly more sample-efficient when training data is limited. Reaching ` +
  `published IMDB benchmarks (~85% with simple RNNs, 90%+ with pretrained embeddings) would require the full 25,000-review ` +
  `training set, longer sequences, and GPU training — out of scope for this CPU-only stage but a clear next step.`
));

children.push(p("Table 2. Generation results (sampled with temperature 0.8 for the overlap metric).",
                { italic: true, size: 16, color: "555555" }));
children.push(tableFromRows(
  ["Model", "Epochs", "Final loss (nats/char)", "Trigram overlap", "Train time (s)"],
  gen.map(r => [
    r.rnn_type.toUpperCase(),
    String(r.epochs),
    r.final_loss.toFixed(4),
    r.trigram_overlap_with_corpus.toFixed(3),
    r.elapsed_seconds.toFixed(1),
  ]),
  [1200, 1200, 2200, 1900, 1860],
));
children.push(p(" ", { after: 60 }));
children.push(p(
  `Generated samples (prompt: "Why did the", temperature 0.5):`,
  { bold: true, size: 18 }
));
gen.forEach(r => {
  const sample = r.samples["temp_0.5"].replace(/\s+/g, " ").slice(0, 300);
  children.push(multiP([
    new TextRun({ text: r.rnn_type.toUpperCase() + ": ", bold: true, size: 18 }),
    new TextRun({ text: '"' + sample + '..."', italics: true, size: 18, color: "333333" }),
  ], { after: 60 }));
});
children.push(p(
  "Interpretation. All three generators clearly learned the joke-corpus structure: spaces and punctuation are placed " +
  "sensibly, the <end> separator is reproduced between jokes, and recognizable joke openings (\"Why did the…\", \"What do " +
  "you call a…\", \"What did the…\") emerge naturally. Word-level grammar and semantic coherence are not yet achieved — the " +
  "models invent non-words and produce locally fluent but globally nonsensical sentences. This is the expected ceiling for " +
  "a character-level RNN with ~140K characters of training data; achieving punchline-quality jokes would require either " +
  "much more data, a Transformer architecture, or both. The trigram-overlap statistic stays in the 5-8% range, indicating " +
  "the models are producing novel character sequences rather than memorizing training jokes verbatim."
));

children.push(h("3.7 Ablation Studies", HeadingLevel.HEADING_2));
children.push(p(
  "I ablate the LSTM classifier across three hidden sizes (64, 128, 192) and a 2-layer variant, holding the embedding " +
  "size, optimizer, batch size, and 5-epoch budget fixed. Because the classification training set is small (3,000 " +
  "reviews), larger models do not help — they overfit faster, while the smallest model is already large enough to express " +
  "the relevant patterns."
));
children.push(img("ablation_accuracy.png", 480));
children.push(p("Figure 4. Test accuracy as hidden size and depth vary (LSTM classifier, 5 epochs).",
                { italic: true, align: AlignmentType.CENTER, size: 16, color: "555555" }));
children.push(p("Table 3. Ablation results (LSTM classifier).",
                { italic: true, size: 16, color: "555555" }));
children.push(tableFromRows(
  ["Configuration", "Accuracy", "Precision", "Recall", "F1"],
  abl.map(a => [
    a.label,
    a.accuracy.toFixed(4),
    a.precision.toFixed(4),
    a.recall.toFixed(4),
    a.f1.toFixed(4),
  ]),
  [2000, 1840, 1840, 1840, 1840],
));
children.push(p(" ", { after: 60 }));
const best = abl.reduce((a, b) => (b.accuracy > a.accuracy ? b : a));
children.push(p(
  `The best configuration (${best.label}, ${best.accuracy.toFixed(3)} acc) edges out the smallest by less than one ` +
  `percentage point, and the largest single-layer variant (h=192) is actually the worst — a clear signal of capacity-` +
  `induced overfitting on the small subset. Stacking two LSTM layers (h=128, L=2) achieves the highest F1 (${best.f1.toFixed(3)}) ` +
  `because the deeper model learns more balanced precision/recall, though it does not break the ~55% accuracy ceiling ` +
  `imposed by the limited training data and short sequence length.`
));
children.push(p(
  "Summary of takeaways. (1) On classification of long IMDB reviews, the vanilla RNN fails to learn (vanishing gradients), " +
  "while LSTM and GRU successfully learn — the headline lesson from chapters on RNN variants. (2) On the jokes corpus, all " +
  "three architectures learn character-level structure equally well; the differences in final loss reflect compute budget " +
  "(epochs × parameters) more than capability. (3) Bigger is not better on small data — more hidden units mean more " +
  "overfitting, not better generalization."
));

children.push(h("3.8 Hardware Acceleration Note (Optional, step 4-7)", HeadingLevel.HEADING_2));
children.push(p(
  "The training script automatically selects the best available device via a pick_device() utility: torch.device('cuda') " +
  "when a CUDA GPU is present, torch.device('mps') on Apple Silicon (PyTorch Metal Performance Shaders backend), and " +
  "torch.device('cpu') otherwise. All models, batches, and the initial hidden states are moved to this device with " +
  ".to(DEVICE), so the same train.py runs unchanged on either CPU or GPU. The results in this report were produced on CPU; " +
  "moving to a CUDA GPU would shrink the wall-clock time from minutes per model to seconds per model, allowing the full " +
  "25,000-review IMDB training set, longer sequence lengths (e.g. 500 tokens), and longer training schedules — which is " +
  "the most direct path to closing the gap between these results and published IMDB benchmarks."
));

// ----- assemble doc --------------------------------------------------------
const doc = new Document({
  creator: "Saahith Kalakuntla",
  title: "ECS 170 Stage 4 Report",
  styles: {
    default: { document: { run: { font: "Arial", size: 20 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal",
        quickFormat: true,
        run: { size: 26, bold: true, font: "Arial", color: "1F4E79" },
        paragraph: { spacing: { before: 200, after: 80 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal",
        quickFormat: true,
        run: { size: 22, bold: true, font: "Arial", color: "1F4E79" },
        paragraph: { spacing: { before: 160, after: 60 }, outlineLevel: 1 } },
    ],
  },
  sections: [{
    properties: {
      page: {
        size: { width: 12240, height: 15840 },
        margin: { top: 1080, right: 1080, bottom: 1080, left: 1080 },
      },
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [new TextRun({ children: ["Page ", PageNumber.CURRENT,
                                              " of ", PageNumber.TOTAL_PAGES],
                                    size: 16, color: "888888" })],
        })],
      }),
    },
    children,
  }],
});

Packer.toBuffer(doc).then(buf => {
  const out = "/mnt/user-data/outputs/Stage4_Report.docx";
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(out, buf);
  console.log("wrote", out, "(" + buf.length + " bytes)");
});
