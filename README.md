# IMDB Sentiment Analysis: GRU, BiGRU and BERT

Binary sentiment classification on the IMDB movie reviews dataset. The project compares recurrent models trained from scratch (GRU and BiGRU) against a fine-tuned pretrained BERT, and isolates the effect of the tokenizer from the effect of pretraining.

## Highlights

- Fine-tuned BERT reaches **91.92%** test accuracy, about 3.8 points above the best GRU (88.16%).
- A pretrained BERT tokenizer on its own did **not** help the GRU (85.71% vs 88.16% with a custom BPE tokenizer). The gain comes from the pretrained weights, not from the tokenizer.
- A small GRU (2.6M parameters) gets within 4 points of BERT (about 110M parameters).
- BiGRU did not beat the unidirectional GRU on long reviews.

## Results

| Model | Tokenizer | Params | Best valid acc | Test acc |
|---|---|---|---|---|
| GRU | Custom BPE (20k) | 2.62M | 88.64% | 88.16% |
| BiGRU | Custom BPE (20k) | 2.71M | 87.92% | 84.59%* |
| GRU | BERT WordPiece (30k) | 3.97M | 87.82% | 85.71% |
| BiGRU | BERT WordPiece (30k) | 4.06M | 87.48% | 85.23% |
| **BERT fine-tuned** | WordPiece (30k, pretrained) | ~110M | 91.72% | **91.92%** |

\* Measured on the last epoch before early stopping, not on the best epoch (best epoch was 7, training stopped at 10). This model is biased toward the positive class, see the error analysis below.

## Error Analysis

Confusion matrices on the test set (25,000 reviews, 12,500 per class). Rows are the true class, columns are the prediction (negative, positive).

**GRU (BPE)**

|  | Pred negative | Pred positive |
|---|---|---|
| True negative | 11,233 | 1,267 |
| True positive | 1,692 | 10,808 |

Balanced errors, precision and recall between 0.86 and 0.90 for both classes.

**BiGRU (BPE)**

|  | Pred negative | Pred positive |
|---|---|---|
| True negative | 9,311 | 3,189 |
| True positive | 664 | 11,836 |

Negative recall is 0.74 and positive recall is 0.95. The model over-predicts the positive class, which is why its accuracy is lower than the GRU despite similar validation accuracy.

**BERT fine-tuned**

|  | Pred negative | Pred positive |
|---|---|---|
| True negative | 11,453 | 1,047 |
| True positive | 972 | 11,528 |

Precision, recall and F1 are 0.92 for both classes.

## Method

### Data

- Dataset: `stanfordnlp/imdb` from Hugging Face.
- The original train set is split 80/20 into train (20,000) and validation (5,000) with `seed=42`.
- The official test set (25,000) is used only for the final evaluation.
- All experiments use the same split, so the numbers are comparable.

### GRU and BiGRU

- Embedding (128) followed by a 2-layer GRU (hidden size 64) and a linear output layer.
- `pack_padded_sequence` so the GRU ignores padding; the last hidden state is used for classification.
- BiGRU concatenates the last hidden states of both directions.
- Loss: `BCEWithLogitsLoss`. Optimizer: NAdam with `weight_decay=1e-4`. Dropout 0.4.
- `ReduceLROnPlateau` scheduler, gradient clipping at 1.0, early stopping with patience 3.
- Custom BPE tokenizer: lowercase, 20k vocab, max length 500, batch size 256, 10 epochs.
- BERT tokenizer variant: `bert-base-uncased` tokenizer, max length 256, batch size 128, 15 epochs.

### BERT

- `bert-base-uncased` fine-tuned with the Hugging Face `Trainer`.
- Learning rate 2e-5, batch size 16, 3 epochs, weight decay 0.01, mixed precision (fp16), max length 256.
- The best epoch by validation accuracy is restored at the end of training.

## Project Structure

```
.
├── notebooks/
│   ├── 01_gru_bigru_bpe.ipynb
│   ├── 02_gru_bigru_bert_tokenizer.ipynb
│   └── 03_bert_finetuning.ipynb
├── models/
├── README.md
└── requirements.txt
```

Rename the notebook files to match your repository.

## Getting Started

```bash
git clone https://github.com/MostafaAttia-creator/<repo-name>.git
cd <repo-name>
pip install torch torchmetrics datasets tokenizers transformers accelerate scikit-learn pandas matplotlib
```

Run the notebooks in order. A GPU is recommended; the experiments were run on a Colab T4.

### Inference with the fine-tuned BERT

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis", model="bert_imdb_final", tokenizer="bert_imdb_final")
print(classifier("This movie was not bad at all, I actually enjoyed it."))
```

Labels: `LABEL_0` is negative and `LABEL_1` is positive.

## Limitations

- Reviews longer than the maximum length are truncated (500 tokens for BPE, 256 for BERT). In IMDB the verdict often appears at the end of a review.
- The GRU models struggle with negation and neutral sentences, for example "not bad at all".
- The BERT validation loss rises after the first epoch while accuracy stays flat, so the model becomes overconfident on its mistakes.
- The comparison between the BPE and BERT tokenizer runs is not perfectly controlled: max length, batch size and number of epochs differ.
- The BiGRU (BPE) result was measured on the last epoch rather than the best one. Restoring the best weights would likely bring it closer to the GRU.
- Each configuration was run once with a single seed, so differences below about one point may be noise.

## Future Work

- Restore the best weights for all recurrent models and rerun with multiple seeds.
- Initialize the GRU with pretrained embeddings.
- Try longer sequence lengths for BERT or a long-context model.
- Build a Streamlit demo for interactive predictions.

## Tech Stack

PyTorch, Hugging Face Transformers, Datasets, Tokenizers, TorchMetrics, scikit-learn, pandas, matplotlib.

## Author

Mostafa Attia, [GitHub](https://github.com/MostafaAttia-creator)
