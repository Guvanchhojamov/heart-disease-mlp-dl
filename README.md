# Heart Disease Prediction Using a Regularized Multi-Layer Perceptron (MLP)

A Deep Learning project predicting the presence of heart disease from clinical tabular data (**UCI Heart Disease dataset**). 
The project follows an iterative engineering workflow: 
Building a baseline PyTorch MLP, diagnosing overfitting, applying regularization (**Dropout + Weight Decay**), evaluating fairly against classical ML baselines via **Stratified 5-Fold Cross-Validation**, and exporting the final model to **ONNX** for cross-platform deployment.

---

## Project Overview

* **Task:** Binary classification (`0` = no heart disease, `1` = heart disease present)
* **Dataset:** UCI Heart Disease dataset loaded directly from this repository (`data/heart_disease_uci.csv`) [https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data]
* **Framework:** PyTorch (Deep Learning), scikit-learn (Preprocessing & Classical Baselines), ONNX / ONNX Runtime (Deployment Verification)
* **Reproducibility:** Fixed random seed (`SEED = 42`), `StandardScaler` fit strictly inside each training fold to prevent data leakage
* **Interactive Notebook:** [Open Google Collab](https://colab.research.google.com/drive/1gaHxQI79BfRM_JrXLI-lD2lOl9-WCLSF?usp=sharing)

--- 

### Model Architecture (`Input → 64 → 32 → 1`)

The PyTorch MLP uses a compact funnel architecture sized specifically for a small tabular dataset (~920 patient records) to avoid unnecessary memorization:

* **Input Layer:** Processed patient features (scaled numeric values + one-hot encoded categorical features).
* **Hidden Layer 1 (`64` neurons + ReLU):** Learns 64 broad combinations of patient measurements (e.g., age, blood pressure, chest pain type).
* **Hidden Layer 2 (`32` neurons + ReLU):** Compresses those patterns into 32 refined signals while dropping noise.
* **Output Layer (`1` neuron):** Produces a single raw score (logit) representing heart disease likelihood; applying a sigmoid converts it into a probability (`0%`–`100%`).

In the **Regularized MLP**, **Dropout (`0.3`)** is applied after both hidden layers, and training uses **AdamW (`weight_decay=1e-2`)** to reduce overfitting.

---

## Key Results (Stratified 5-Fold Cross-Validation)

All models were evaluated on the exact same 5 stratified folds to ensure a fair comparison. Results are reported as **mean ± standard deviation**.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Classical) | `0.8283 ± 0.0289` | `0.8370 ± 0.0179` | `0.8567 ± 0.0534` | `0.8459 ± 0.0293` | `0.8910 ± 0.0215` |
| Random Forest (Classical) | `0.8228 ± 0.0265` | `0.8228 ± 0.0174` | `0.8665 ± 0.0469` | `0.8435 ± 0.0263` | `0.8851 ± 0.0179` |
| Baseline MLP (PyTorch) | `0.8130 ± 0.0396` | `0.8262 ± 0.0277` | `0.8390 ± 0.0723` | `0.8311 ± 0.0413` | `0.8853 ± 0.0186` |
| **Regularized MLP: Dropout + WD (PyTorch)** | **`0.8370 ± 0.0292`** | **`0.8418 ± 0.0111`** | **`0.8685 ± 0.0569`** | **`0.8541 ± 0.0301`** | **`0.8984 ± 0.0186`** |

### Main Takeaway
On the first attempt, the unregularized **Baseline MLP** scored lower than both classical ML baselines (`0.8130` vs. `0.8283` Accuracy) and showed clear overfitting with higher variance. After adding **Dropout (`p=0.3`)** and **Weight Decay (`1e-2` with `AdamW`)**, the **Regularized MLP** outperformed every other model across all five evaluation metrics.

---

## Visual Summary

All generated figures are saved in the `figures/` directory:

* `figures/loss_curve-1.png` — Baseline MLP training vs. validation loss (no extensions)
* `figures/confusion_matrix-1.png` — Baseline MLP confusion matrix (no extensions)
* `figures/loss_curve_comparison-2_with_dropout_wd_kfold.png` — Side-by-side 5-fold average loss curves (Baseline vs. Regularized)
* `figures/confusion_matrix-2_with_dropout_wd_kfold.png` — Regularized MLP confusion matrix (last fold)
* `figures/final_comparison_summary-3.png` — 4-panel summary comparing learning curves, metrics, and confusion matrices

![Final Comparison Summary](figures/final_comparison_summary-3.png)

---

## Repository Structure

```text
heart-disease-mlp-dl/
├── data/
│   └── heart_disease_uci.csv        # UCI Heart Disease dataset
├── figures/                         # Auto-generated training & evaluation plots
│   ├── loss_curve-1.png
│   ├── confusion_matrix-1.png
│   ├── loss_curve_comparison-2_with_dropout_wd_kfold.png
│   ├── confusion_matrix-2_with_dropout_wd_kfold.png
│   └── final_comparison_summary-3.png
├── notebooks/
│   └── heart_disease_mlp.ipynb      # Complete reproducible Colab/Jupyter notebook
├── heart_disease_mlp.onnx           # Exported & verified ONNX model
└── README.md
```

---

## Extensions Implemented

1. **Dropout (`dropout_rate=0.3`):** Randomly disables 30% of hidden neurons during training so the network cannot memorize the dataset.
2. **Weight Decay (`weight_decay=1e-2` via `AdamW`):** Penalizes large weights (L2 regularization) to encourage simpler, more generalizable decision boundaries.
3. **Stratified 5-Fold Cross-Validation:** Evaluates all models across 5 balanced train/validation splits to produce reliable `mean ± std` metrics instead of relying on a single split.
4. **ONNX Export & Verification:** Exports the trained PyTorch model to `heart_disease_mlp.onnx` and verifies numerical equivalence against `onnxruntime`.

---

## How to Run

### Option 1: Google Colab
1. Open the notebook link above in Google Colab.
2. Click **Runtime → Run all**.
3. The notebook automatically loads the CSV directly from GitHub:
   ```text
   https://raw.githubusercontent.com/Guvanchhojamov/heart-disease-mlp-dl/refs/heads/main/data/heart_disease_uci.csv
   ```
4. All charts are saved to `figures/`, and the exported model is saved as `heart_disease_mlp.onnx`.

### Option 2: Run Locally
```bash
git clone https://github.com/Guvanchhojamov/heart-disease-mlp-dl.git
cd heart-disease-mlp-dl
pip install torch scikit-learn pandas numpy matplotlib seaborn onnx onnxscript onnxruntime
jupyter notebook notebooks/heart_disease_mlp.ipynb
```

---

## Inspecting the ONNX Model
You can visualize the exported `heart_disease_mlp.onnx` architecture directly in your browser by dragging and dropping it onto [Netron](https://netron.app).

---

## License & Attribution