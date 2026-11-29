# Indonesian Sentiment Analysis with RNN, LSTM and BiLSTM

Classifying Indonesian reviews and comments as **positive**, **neutral** or **negative** with recurrent neural networks, and comparing a vanilla RNN, an LSTM and a bidirectional LSTM on the same data.

| Model | Test accuracy | Test macro-F1 | Parameters | Training time (CPU) |
|---|---|---|---|---|
| SimpleRNN | 0.750 | 0.711 | 1.19 M | 131 s |
| **LSTM** | 0.772 | **0.731** | 1.29 M | 226 s |
| **BiLSTM** | **0.798** | 0.726 | 1.43 M | 593 s |

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)

---

## 1. Introduction

Text is sequential: the meaning of a word depends on the words before it. *"enak"* (tasty) is positive, but *"tidak enak"* (not tasty) is negative. A plain feed-forward network on a bag of words loses that order. A **Recurrent Neural Network (RNN)** reads one token at a time and carries a hidden state forward, so every step can use what came before.

A vanilla RNN has trouble with long sentences. Its gradient is multiplied by the same weight matrix at every time step, so it shrinks toward zero (the *vanishing gradient* problem), and the network forgets early words. **Long Short-Term Memory (LSTM)** fixes this with a separate cell state controlled by three gates:

| Gate | Role |
|---|---|
| Forget gate `f_t` | decides what to erase from the cell state |
| Input gate `i_t` | decides what new information to write |
| Output gate `o_t` | decides what part of the cell state becomes the hidden state |

```
f_t = σ(W_f·[h_{t-1}, x_t] + b_f)
i_t = σ(W_i·[h_{t-1}, x_t] + b_i)
c̃_t = tanh(W_c·[h_{t-1}, x_t] + b_c)
c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t
o_t = σ(W_o·[h_{t-1}, x_t] + b_o)
h_t = o_t ⊙ tanh(c_t)
```

Because the cell state is updated by addition rather than repeated multiplication, information and gradients can flow across many time steps. A **Bidirectional LSTM (BiLSTM)** runs one LSTM left-to-right and another right-to-left and joins their final states, so the classifier sees the context on both sides of every word.

**Goal of this project:** build all three architectures from scratch in PyTorch, train them on a real Indonesian sentiment dataset under identical settings, and measure how much the LSTM's gating and bidirectionality actually help.

## 2. Case Description

**Problem.** Indonesian businesses, apps and public figures receive thousands of reviews and comments every day. Reading them by hand does not scale. An automatic sentiment classifier can:

- flag negative reviews for a customer-service team to answer first,
- track how opinion about a product or policy changes over time,
- summarise thousands of reviews into a single positive/neutral/negative breakdown.

**Task.** Given one Indonesian text (a restaurant review, a tweet, an app comment), predict one of three labels:

| Label | Example from the dataset (translated) |
|---|---|
| positive | "Strategic location… the place is comfortable… the paella is tasty." |
| neutral | "Hoping the scholars give guidance on which party to choose." |
| negative | "I thought the food would be good because it was expensive. It wasn't. Won't go back." |

**Why it is hard.**
- **Informal Indonesian:** slang (*gue*, *enggak*, *banget*), abbreviations and typos.
- **Negation and contrast:** *"tidak buruk"* (not bad), *"harganya mahal tapi enak"* (pricey but tasty).
- **Class imbalance:** neutral texts are only about 10% of the training data.
- **Mixed opinions:** a review can praise the food and criticise the service in the same paragraph.

**Approach.** Supervised multi-class text classification: word embeddings learned from scratch → recurrent encoder (RNN / LSTM / BiLSTM) → linear softmax classifier. Main metric: **macro-F1**, which weighs all three classes equally, so the small neutral class counts as much as the large positive class.

## 3. Data Description

**Source:** SmSA (*Sentiment analysis on Indonesian document-level text*), part of the [IndoNLU benchmark](https://github.com/IndoNLP/indonlu) (Wilie et al., 2020), originally collected by Purwarianti & Crisdayanti (2019). The texts come from Indonesian review sites and social media, and every one was labelled by annotators. The files are redistributed in `data/` under IndoNLU's Apache-2.0 license.

| File | Rows | Use |
|---|---|---|
| `data/train.tsv` | 11,000 | training the model and building the vocabulary |
| `data/valid.tsv` | 1,260 | early stopping and checkpoint selection |
| `data/test.tsv` | 500 | final evaluation only, never seen during training |

**Format:** tab-separated, no header, two columns: `text` (already lower-cased and tokenised with spaces) and `label` (`positive` / `neutral` / `negative`).

### Label distribution

![Label distribution](results/figures/label_distribution.png)

| Split | positive | negative | neutral |
|---|---|---|---|
| train | 6,416 (58%) | 3,436 (31%) | 1,148 (10%) |
| valid | 735 (58%) | 394 (31%) | 131 (10%) |
| test | 208 (42%) | 204 (41%) | 88 (18%) |

The training and validation sets are dominated by positive reviews. The **test set has a different class balance**: it is almost evenly split between positive and negative and has nearly twice the share of neutral texts. This difference matters a lot in Section 4.

### Text length

![Length distribution](results/figures/length_distribution.png)

| Split | mean tokens | median | 95th percentile | max |
|---|---|---|---|---|
| train | 32.9 | 28 | 71 | 110 |
| test | 24.9 | 22 | 52 | 90 |

Every text fits within the 128-token limit used by the model, so nothing is cut off.

### Preprocessing

1. Lower-case and split on spaces (the corpus is already tokenised).
2. Build a vocabulary from the **training set only**, keeping words that appear at least twice → **9,074 tokens** (plus `<pad>` and `<unk>`). Rarer words map to `<unk>`.
3. Convert each text to a list of token IDs. Batches are padded to their longest text, and the true lengths are kept so the RNN can skip the padding (`pack_padded_sequence`).
4. Out-of-vocabulary rate: **4.0%** of validation tokens and **7.3%** of test tokens are unknown words.

## 4. Performance Analysis

### Experimental setup

All three models share the same pipeline and hyper-parameters, so the only difference between them is the recurrent cell.

| Setting | Value |
|---|---|
| Embedding size | 128 (trained from scratch) |
| Hidden size | 128 (BiLSTM: 128 per direction) |
| Layers | 1 |
| Dropout | 0.4 on embeddings and before the classifier |
| Loss | cross-entropy with inverse-frequency class weights (neutral 3.19, negative 1.07, positive 0.57) |
| Optimizer | Adam, learning rate 1e-3, weight decay 1e-5, gradient clipping at 1.0 |
| Batch size | 64 |
| Epochs | up to 20, early stopping after 4 epochs without improvement in validation macro-F1 |
| Seed | 42 |
| Hardware | 2-core CPU, no GPU |

### Results on the test set

![Model comparison](results/figures/model_comparison.png)

| Model | Best epoch | Val macro-F1 | Test accuracy | Test macro-F1 | Test weighted-F1 |
|---|---|---|---|---|---|
| SimpleRNN | 16 | 0.845 | 0.750 | 0.711 | 0.743 |
| LSTM | 10 | 0.864 | 0.772 | **0.731** | 0.766 |
| BiLSTM | 16 | **0.871** | **0.798** | 0.726 | **0.782** |

Per-class F1 on the test set:

| Model | negative | neutral | positive |
|---|---|---|---|
| SimpleRNN | 0.777 | 0.573 | 0.783 |
| LSTM | 0.820 | **0.584** | 0.790 |
| BiLSTM | **0.852** | 0.489 | **0.837** |

### Training curves

![Training curves](results/figures/training_curves.png)

### Confusion matrices

![Confusion matrices](results/figures/confusion_matrices.png)

### Discussion

**1. LSTM gates beat the vanilla RNN.** With the same embedding size, hidden size and training budget, the LSTM improves test accuracy by 2.2 points and macro-F1 by 2.0 points over SimpleRNN. It also learns faster: it reached its best validation score at epoch 10, while SimpleRNN needed 16 epochs and still finished lower. Its validation curve also climbs smoothly, while SimpleRNN's jumps around in the early epochs, which fits the idea that gating gives steadier gradients.

**2. Bidirectionality helps the clear-cut classes.** BiLSTM has the best accuracy (0.798) and the best F1 on positive and negative texts. Reading the sentence from both ends helps with phrases where the deciding word comes late, for example *"…ternyata, boro-boro"* (…turns out, not even close). It costs 2.6× the training time of the LSTM and 10% more parameters.

**3. The neutral class is the main weakness.** All models find neutral texts hardest (F1 0.49–0.58). The confusion matrices show neutral texts are most often predicted as negative (about a third of them). Neutral texts in this corpus are often political or news-like comments that use emotionally loaded words without taking a side, which confuses a model that has learned to tie those words to a polarity. BiLSTM trades neutral recall (36%) for better positive recall (85%). That is why its macro-F1 falls slightly below the LSTM's even though its accuracy is higher. **Which model is "best" depends on the metric:** BiLSTM for overall accuracy, LSTM for balanced performance across classes.

**4. Validation-to-test gap.** Validation macro-F1 is about 0.86, but test macro-F1 is about 0.73. Three measurable causes:
- the test set has a different class balance (18% neutral vs 10% in training, and far fewer positives),
- the unknown-word rate almost doubles (4.0% → 7.3%), so more test words become `<unk>`,
- 14 validation texts also appear in the training set, while the test set has no overlap, so the validation score is slightly optimistic.

The test set is a harder, out-of-distribution check, which is how a real deployment would behave.

**5. Overfitting is controlled by early stopping.** Training loss keeps falling (BiLSTM reaches 0.06) while validation loss starts rising after about epoch 5–10. Without saving the checkpoint with the best validation F1, the final model would be clearly overfitted.

**6. Known failure: negation.** A quick check with `predict.py` shows the LSTM handles clear cases (*"tidak enak sama sekali"* → negative, 0.93) but struggles with double negatives: *"tidak buruk"* (not bad) is predicted negative (0.59 vs 0.41 positive), because both words appear mostly in negative reviews.

### Possible improvements

- Pre-trained Indonesian word embeddings (fastText `cc.id.300`) instead of training from scratch, to reduce the unknown-word problem.
- Attention pooling over all hidden states instead of using only the last one.
- Data augmentation or oversampling for the neutral class.
- Comparing against a pre-trained transformer such as IndoBERT, which IndoNLU reports as much stronger on this task, at a far higher compute cost.

## 5. Coding

### Repository structure

```
Indonesian-Sentiment-LSTM/
├── data/
│   ├── train.tsv          # 11,000 labelled texts
│   ├── valid.tsv          # 1,260 labelled texts
│   └── test.tsv           # 500 labelled texts
├── src/
│   ├── data.py            # loading, vocabulary, Dataset, padding collate
│   ├── models.py          # RNNClassifier (rnn / lstm / bilstm)
│   ├── train.py           # training loop, early stopping, evaluation
│   ├── plots.py           # all figures in this README
│   └── predict.py         # sentiment of new sentences
├── checkpoints/           # trained weights (rnn.pt, lstm.pt, bilstm.pt) and vocab.txt
├── results/
│   ├── metrics.json       # all metrics, confusion matrices and training history
│   └── figures/           # PNG charts
└── requirements.txt
```

### How to run

```bash
git clone https://github.com/krisvan123/Indonesian-Sentiment-LSTM.git
cd Indonesian-Sentiment-LSTM
pip install -r requirements.txt

python src/train.py                  # train SimpleRNN, LSTM and BiLSTM (~16 min on CPU)
python src/train.py --models lstm    # or train just one model
python src/plots.py                  # regenerate the figures
python src/predict.py "makanan nya enak banget , pelayanan nya ramah"
```

Example output of `predict.py` with the trained LSTM:

```
positive (negative=0.00, neutral=0.00, positive=1.00)  <- makanan nya enak banget , pelayanan nya ramah
negative (negative=0.96, neutral=0.01, positive=0.03)  <- aplikasi nya sering error , saya kecewa
neutral  (negative=0.00, neutral=0.99, positive=0.01)  <- besok saya ke kantor jam delapan
```

### Key code

**Model (`src/models.py`).** One class covers all three architectures. Only the recurrent layer changes.

```python
class RNNClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes=3, cell="lstm",
                 embed_dim=128, hidden_dim=128, num_layers=1, dropout=0.4):
        super().__init__()
        self.bidirectional = cell == "bilstm"
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_dropout = nn.Dropout(dropout)
        rnn_cls = nn.RNN if cell == "rnn" else nn.LSTM
        self.rnn = rnn_cls(embed_dim, hidden_dim, num_layers=num_layers,
                           batch_first=True, bidirectional=self.bidirectional)
        out_dim = hidden_dim * (2 if self.bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, x, lengths):
        emb = self.embed_dropout(self.embedding(x))
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, hidden = self.rnn(packed)
        h_n = hidden[0] if isinstance(hidden, tuple) else hidden   # LSTM → (h_n, c_n)
        last = torch.cat([h_n[-2], h_n[-1]], 1) if self.bidirectional else h_n[-1]
        return self.fc(self.dropout(last))
```

- `pack_padded_sequence` makes the RNN stop at each text's real last token, so the final hidden state is not diluted by padding.
- For the BiLSTM, the last forward state (which has read the whole sentence left-to-right) is joined with the last backward state (which has read it right-to-left).

**Handling class imbalance (`src/train.py`).** Each class is weighted by the inverse of its frequency, so a mistake on a neutral text costs about 5.6× as much as a mistake on a positive one:

```python
counts = np.bincount(datasets["train"].labels, minlength=3)
class_weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float)
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

**Training step with gradient clipping and early stopping (`src/train.py`):**

```python
for x, lengths, y in loader:
    optimizer.zero_grad()
    loss = criterion(model(x, lengths), y)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # prevents exploding gradients
    optimizer.step()

# after each epoch
if val_f1 > best_f1:                        # keep only the best validation checkpoint
    best_f1, patience_left = val_f1, args.patience
    torch.save(model.state_dict(), ckpt)
else:
    patience_left -= 1
    if patience_left == 0:
        break
```

**Vocabulary built only from training data (`src/data.py`)**, so no information from the validation or test sets leaks into the model:

```python
counts = Counter(tok for t in train_texts for tok in tokenize(t))
self.itos = [PAD, UNK] + sorted(w for w, c in counts.items() if c >= min_freq)
```

All hyper-parameters can be changed from the command line, for example `python src/train.py --hidden_dim 256 --dropout 0.5`. Run `python src/train.py --help` for the full list.

---

## References

- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Schuster, M., & Paliwal, K. K. (1997). Bidirectional Recurrent Neural Networks. *IEEE Transactions on Signal Processing*, 45(11), 2673–2681.
- Purwarianti, A., & Crisdayanti, I. A. P. A. (2019). Improving Bi-LSTM Performance for Indonesian Sentiment Analysis Using Paragraph Vector. *ICAICTA 2019*.
- Wilie, B., et al. (2020). IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding. *AACL-IJCNLP 2020*. https://github.com/IndoNLP/indonlu

## Author

**Kristian Novan** · Computer Science, BINUS University
