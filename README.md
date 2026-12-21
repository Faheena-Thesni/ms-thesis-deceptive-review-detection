# Detecting machine-generated product reviews with a Linformer classifier

MS thesis project, Integrated BS-MS in Data Science, IISER Thiruvananthapuram (supervisor: Dr. Saptarshi Bej).

**Task.** Classify Amazon-style product reviews as original (`OR`, human-written) or computer-generated (`CG`, produced by a language model), using the Kaggle *Fake Reviews Dataset* (40,432 reviews, 10 product categories, balanced). The model is a small attention classifier with a Linformer-style attention layer written from scratch as a custom Keras layer.

## What is in this repository

| File | What it is |
|---|---|
| `thesis_model_original.ipynb` | The thesis model: Embedding → Linformer attention → LayerNorm → average pooling → softmax. Includes the executed 140-epoch training run (final train accuracy 94.8%, validation accuracy 87.6%) and the analysis of predictions on unlabelled scraped reviews. |
| `linformer_review_classifier.ipynb` | A later variant of the model (padding masks, residual connections, feed-forward block), evaluated with the thesis protocol on 5 random stratified 80/20 splits: average F1 0.922 ± 0.004. This is **not** the architecture described in the thesis. |
| `fake_review_detection_v2.ipynb` | Post-thesis revision with a corrected evaluation protocol (see below). |
| `cnn_linformer_model.ipynb` | The CNN + Linformer architecture described in the thesis report (token + positional embeddings → Conv1D → multi-head Linformer encoder block → dense layers), re-implemented in Dec 2026 because the code originally run for the thesis was not kept. Evaluated with the corrected protocol: stratified 5-fold CV, vocabulary built per training fold, padding masked. |

The datasets are not included. The labelled data is the Kaggle "Fake Reviews Dataset" (`fake reviews dataset.csv`); the unlabelled reviews were scraped separately.

## Post-thesis revision 

After the thesis I re-checked the evaluation and found several problems. I re-ran the project with a corrected protocol. 

| Issue in the thesis code | Fix in the revision |
|---|---|
| Vocabulary built on training data plus unlabelled scraped text | Vocabulary built on the training fold only |
| Sequences padded to 1,297 tokens (driven by the scraped data); padding not masked | Maximum length 256 (covers ~96% of labelled reviews); padding masked in attention and pooling |
| `validation_split=0.1` takes the last 10% of the CSV, which is ~95% one product category | Stratified, shuffled splits; validation used only for early stopping; separate held-out test fold |
| No baseline | TF-IDF + logistic regression baseline |
| Learning rate 1e-6 for 140 epochs | Adam 3e-4 with early stopping |
| No position information | Learned positional embeddings (v2) |
| Only random splits | Additional test: train on 9 categories, test on the unseen 10th |

### Results (F1, mean ± std)

| Model | 5-fold CV | Unseen category (10 folds) |
|---|---|---|
| TF-IDF + logistic regression | 0.950 ± 0.003 | 0.927 ± 0.020 |
| Thesis architecture, corrected protocol (`linformer_v1`) | 0.941 ± 0.003 | 0.906 ± 0.042 |
| Improved Linformer (`linformer_v2`) | 0.950 ± 0.006 | 0.925 ± 0.020 |
| CNN + Linformer (thesis report architecture, re-implemented) | 0.908 ± 0.005 | – |
| Frozen MiniLM sentence embeddings + logistic regression | 0.802 ± 0.005 | – |

Observations:
- With a corrected protocol the thesis architecture reaches 0.941 F1; the improved model matches, but does not beat, the TF-IDF baseline.
- The improved model is more robust on unseen categories (e.g. Movies_and_TV: 0.895 vs 0.797 for the thesis architecture).
- Pretrained sentence embeddings, which capture meaning rather than wording, reach only 0.80. This suggests the signal separating generated from human reviews is mostly lexical and stylistic.
- The neural models overfit within 1–2 epochs (validation loss rises early); early stopping is essential.
- The CNN + Linformer model overfits most: training accuracy reaches ~99.8% while validation stays near 90%, with the best epoch between 2 and 5.

These numbers come from the revision and are separate from the results reported in the thesis.
