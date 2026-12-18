# GFEDL-DysHA

PyTorch implementation of **"Attention-Guided Gated Feature Learning for Multiclass Handwriting Image Classification"**.

The model classifies handwriting images into three categories from the Kaggle
Dyslexia Handwriting Dataset: **Normal**, **Reversal** and **Corrected**.

> These are the dataset's own handwriting labels, not clinical diagnoses.
> The model does image-level handwriting classification, not dyslexia diagnosis.


## Pipeline

```
Image
  -> Preprocessing   bilateral filter -> Sauvola threshold -> morphology -> skew/slant correction -> 224x224 -> min-max
  -> EfficientNet-B0 (ImageNet-pretrained), stage-4 (14x14) and stage-5 (7x7) feature maps
  -> GFEM            gated fusion of the two maps + residual (Eqs. 3-6)
  -> Attention pooling, 4 heads (Eq. 8)
  -> Gated linear classifier (Eq. 7)
  -> 3 classes
Loss: focal loss (gamma = 2, alpha = 0.25)    Optimiser: AdamW (lr 1e-3, weight decay 1e-4)
```


## Files

| File | Purpose |
|---|---|
| `config.py` | All paths, hyperparameters and experiment switches (values from Table 1 of the paper) |
| `preprocess.py` | Cleans every image once and caches it; stratified splits; PyTorch dataset and loaders |
| `model.py` | EfficientNet-B0 backbone, GFEM, attention pooling, gated linear classifier, focal loss |
| `train.py` | Training loop; runs the hold-out, ablation and k-fold experiments |
| `evaluate.py` | Metrics, confusion matrices, ablation and k-fold summary tables |
| `requirements.txt` | Python dependencies |


## Setup

1. Install Python 3.10+ and a CUDA-enabled PyTorch build for your GPU (see pytorch.org).
2. Install the rest:

   ```
   pip install -r requirements.txt
   ```

3. Download the dataset from
   https://www.kaggle.com/datasets/drizasazanitaisa/dyslexia-handwriting-dataset
   and unzip it.
4. In `config.py`, set `DATA_ROOT` to the unzipped folder.
   Any folder layout works, as long as each image sits somewhere under a folder named
   `Normal`, `Reversal` or `Corrected` (case does not matter).


## Usage

There are no command-line arguments. Change settings in `config.py`, then run the scripts in order:

```
python preprocess.py   # once: cleans all images into data/preprocessed/ and writes index.csv
python train.py        # trains every experiment switched on in config.py
python evaluate.py     # writes metric tables and confusion matrices to outputs/
```

Experiment switches in `config.py`:

| Switch | Paper reference | What it trains |
|---|---|---|
| `RUN_HOLDOUT` | Tables 2-3, Fig. 2 | 80:20 and 70:30 stratified splits |
| `RUN_ABLATION` | Table 5 | 4 variants on the 80:20 split |
| `RUN_KFOLD` | Table 6 | 10-fold stratified cross-validation |

A full run is 16 trainings of 25 epochs each.
On an 8 GB GPU, start with only `RUN_HOLDOUT = True`.


## Outputs

```
outputs/
├── holdout_20/              best.pt, history.csv, train/val/test.csv,
│                            metrics_test.csv, metrics_train.csv, confusion_*.png
├── holdout_30/
├── ablation_no_gfem/ ...    one folder per ablation
├── kfold/fold_01 ... fold_10/
├── ablation_summary.csv
└── kfold_summary.csv        per-fold metrics + mean, SD, 95% CI
```

Metrics are reported per class (one-vs-rest) as accuracy, precision, recall, F1, MCC and specificity,
with macro averages and overall multiclass accuracy, matching the layout of the paper's tables.


## Implementation choices

The paper leaves some details open. These are the choices made here; each can be changed in `config.py`.

- **Splits.** All dataset images are pooled and re-split with stratification (seed 42).
  10% of each training portion is held out as a validation set, and the checkpoint with the best
  validation macro-F1 is kept. The paper reports only train/test.
- **GFEM inputs.** S1 is the deeper 7x7 map and S2 the 14x14 map, because Eq. 3 upsamples S1
  and Eq. 6 adds the result back at S1's resolution. Both are projected to 128 channels
  (GFEM hidden units); the gate uses a 64-channel bottleneck (GFEM gate dimension).
- **Extra sigmoid in Eq. 3.** Left out by default since the gate already applies one;
  set `GFEM_OUTER_SIGMOID = True` to include it.
- **Preprocessing.** Both Sauvola thresholding (text) and morphological closing/opening (Table 1)
  are applied. Skew corrections above 15 degrees are skipped, since single letters can mislead the estimate.
- **"Without EfficientNet-B0" ablation.** Not defined in the paper; here the backbone is swapped for ResNet-18.
- **Augmentation.** Off by default. When on, it never flips images, because a mirrored letter would look like a Reversal.
- **Extras not in the paper.** Cosine learning-rate decay, mixed precision on GPU,
  an optional lower backbone learning rate (`BACKBONE_LR_MULT`) and optional exact-duplicate removal (`DEDUPLICATE`).


## Limitations

- The dataset has no participant IDs, so splits are image-level. Near-duplicate images can land in
  both training and test sets, which can inflate hold-out scores.
- Results will not exactly match the paper because of the choices listed above.
