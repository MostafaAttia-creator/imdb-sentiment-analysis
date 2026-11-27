<div align="center">

# IMDb Sentiment Analysis

### Comparing GRU, BiGRU, and Fine-Tuned BERT

Binary sentiment classification on 50,000 IMDb movie reviews. This project compares recurrent models trained from scratch with a fine-tuned pretrained BERT model.

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black" alt="Hugging Face Transformers">
  <img src="https://img.shields.io/badge/Dataset-IMDb-1F6FEB" alt="IMDb dataset">
</p>

</div>

## Project at a Glance

| Best model | Test accuracy | Parameters |
|:--|--:|--:|
| Fine-tuned BERT | **91.92%** | ~110M |
| GRU with custom BPE | **88.16%** | 2.62M |

> **Main finding:** Fine-tuned BERT performs best. In the GRU experiments, the pretrained BERT tokenizer did not outperform the custom BPE tokenizer. The comparison is informative, but not fully controlled because some training settings differ.

## Contents

- [Results](#results)
- [Error Analysis](#error-analysis)
- [Method](#method)
- [Inference](#inference)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Tech Stack](#tech-stack)
- [Author](#author)

## Results

| Model | Tokenizer | Parameters | Best validation accuracy | Test accuracy |
|:--|:--|--:|--:|--:|
| GRU | Custom BPE (20k) | 2.62M | 88.64% | **88.16%** |
| BiGRU | Custom BPE (20k) | 2.71M | 87.92% | 84.59%* |
| GRU | BERT WordPiece (30k) | 3.97M | 87.82% | 85.71% |
| BiGRU | BERT WordPiece (30k) | 4.06M | 87.48% | 85.23% |
| **Fine-tuned BERT** | **Pretrained WordPiece (30k)** | **~110M** | **91.72%** | **91.92%** |

\* The BiGRU BPE test result was measured at the final epoch rather than the best validation epoch. The best validation epoch was 7; training stopped at epoch 10.

## Error Analysis

Confusion matrices below use **rows for true labels** and **columns for predicted labels**. Label 0 is negative; label 1 is positive.

### GRU with custom BPE

|  | Predicted negative | Predicted positive |
|:--|--:|--:|
| **True negative** | 11,233 | 1,267 |
| **True positive** | 1,692 | 10,808 |

Errors are relatively balanced, with precision and recall between 0.86 and 0.90 for both classes.

### BiGRU with custom BPE

|  | Predicted negative | Predicted positive |
|:--|--:|--:|
| **True negative** | 9,311 | 3,189 |
| **True positive** | 664 | 11,836 |

The model favors positive predictions: negative recall is 0.74, while positive recall is 0.95. This helps explain its lower test accuracy despite similar validation accuracy.

### Fine-tuned BERT

|  | Predicted negative | Predicted positive |
|:--|--:|--:|
| **True negative** | 11,453 | 1,047 |
| **True positive** | 972 | 11,528 |

Precision, recall, and F1 are approximately 0.92 for both classes.

## Method

### Data and split

- **Dataset:** [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb)
- The original training set is split 80/20 into 20,000 training reviews and 5,000 validation reviews using `seed=42`.
- The official 25,000-review test set is reserved for final evaluation.
- All experiments use the same train/validation split.

### GRU and BiGRU

- 128-dimensional embeddings, followed by a 2-layer GRU with hidden size 64 and a linear classification layer.
- `pack_padded_sequence` excludes padding from recurrent processing.
- The BiGRU combines the top hidden states from both directions.
- **Loss:** `BCEWithLogitsLoss` · **Optimizer:** NAdam with `weight_decay=1e-4`
- Dropout 0.4, gradient clipping at 1.0, `ReduceLROnPlateau`, and early stopping with patience 3.
- **Custom BPE:** lowercase text, vocabulary size 20,000, maximum length 500, batch size 256, up to 10 epochs.
- **BERT tokenizer with recurrent models:** `bert-base-uncased`, maximum length 256, batch size 128, up to 15 epochs.

### BERT

- Fine-tuned `bert-base-uncased` using the Hugging Face `Trainer` API.
- Learning rate `2e-5`, batch size 16, 3 epochs, weight decay 0.01, and maximum sequence length 256.
- Mixed precision (`fp16`) was enabled; the best checkpoint by validation accuracy was restored.

Experiments were run in Google Colab with a T4 GPU. Run the notebooks in order to reproduce the experiments.

## Inference

Load the fine-tuned model and tokenizer from the saved `bert_imdb_final` directory:

```python
from transformers import pipeline

classifier = pipeline(
    "sentiment-analysis",
    model="bert_imdb_final",
    tokenizer="bert_imdb_final",
)

review = "This movie was not bad at all; I actually enjoyed it."
print(classifier(review))
```

The model returns `LABEL_0` for negative sentiment and `LABEL_1` for positive sentiment.

## Limitations

- Long reviews are truncated: at 500 tokens for BPE and 256 tokens for BERT. A review's conclusion may appear near its end.
- Recurrent models can struggle with negation and neutral statements, such as “not bad at all.”
- BERT validation loss rose after the first epoch while accuracy stayed nearly flat, suggesting increased confidence on some incorrect predictions.
- The BPE and BERT-tokenizer recurrent runs differ in maximum length, batch size, and epoch count, so the tokenizer comparison is not fully controlled.
- The BiGRU BPE test score uses the last epoch rather than the best checkpoint.
- Each setup was run once with a single seed; differences smaller than about one percentage point may be due to run-to-run variation.

## Future Work

- Restore the best checkpoint for every recurrent model and rerun the test evaluation.
- Repeat experiments with multiple random seeds.
- Initialize recurrent models with pretrained embeddings.
- Try longer input sequences or a long-context model.
- Build a small Streamlit demo for interactive predictions.

## Tech Stack

`Python` · `PyTorch` · `Hugging Face Transformers` · `Hugging Face Datasets` · `Tokenizers` · `TorchMetrics` · `scikit-learn` · `pandas` · `matplotlib`

## Author

[Mostafa Attia](https://github.com/MostafaAttia-creator)
