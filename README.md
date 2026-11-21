# Towards Explainability with a Multi-Branch Gated and Cross-Attention Hybrid Rating Predictor Recommender System

Code for the paper by Sina Heydari, Amirreza Abbasi, and Mohsen Hooshmand.

Two-stage rating prediction on MovieLens 100K (u1 split) and 1M:

1. **CAAE** (Collaborative Attention Autoencoder with dropout) learns user and movie embeddings.
2. A predictor builds four interaction branches from the embeddings and side features and aggregates them with either:
   - **AFIN**: independent softmax gate over branches
   - **AFINca**: self-attention across branches before pooling

   Each is run with a frozen or fine-tuned encoder.

Branch-zeroing ablations test whether branch weights reflect causal importance. In AFIN they do not: the collaborative branch gets a middling weight, yet zeroing it raises RMSE by about 17%.

## Repository layout

| File | Purpose |
|---|---|
| `settings.py` | Shared configuration (paths, hyperparameters) |
| `helper.py` | Shared utilities |
| `data_ml1m.py`, `data_100k.py` | Load and preprocess ML-1M / ML-100K, build features |
| `models/attention_auto_encoder.py` | CAAE model definition |
| `train_attention_autoencoder_1m.py`, `train_attention_autoencoder_100k.py` | Train the user and movie CAAEs |
| `rating_predictor_afin_{1m,100k}.py` | AFIN, frozen encoder |
| `rating_predictor_afin_finetune_ae_{1m,100k}.py` | AFIN, fine-tuned encoder |
| `rating_predictor_afinca_{1m,100k}.py` | AFINca, frozen encoder |
| `rating_predictor_afinca_finetune_ae_{1m,100k}.py` | AFINca, fine-tuned encoder |
| `rating_predictor_gridsearch.py` | Hyperparameter search for the predictor |
| `analyze_interpretability_afin_{frozen,finetuned}.py` | Branch-weight analysis for AFIN |
| `analyze_interpretability_afinca_{frozen,finetuned}.py` | Branch-weight analysis for AFINca |
| `branch_zeroing_ablation_afin.py`, `branch_zeroing_ablation_afinca.py` | Inference-time branch-zeroing ablation (post-softmax, renormalized) |
| `bootstrap_rmse_comparison.py` | Bootstrap RMSE comparison |
| `bootstrap_afin_family_comparison.py` | Bootstrap comparison within the AFIN family |
| `compare_afin_vs_afinca.py` | AFIN vs AFINca comparison |

## Setup

- Python 3.10.12, PyTorch 2.12 (CUDA 13.0), scikit-learn, NumPy, pandas, matplotlib

```bash
python -m venv venv
source venv/bin/activate
pip install torch scikit-learn numpy pandas matplotlib
```

## Data

Download [MovieLens 100K and 1M](https://grouplens.org/datasets/movielens/) and extract them to `ml-100k/` and `ml-1m/` in the repo root (adjust paths in `settings.py` if needed). Datasets are not included in the repo.

## Usage

Run in this order (The `100k` and `1m` postfixes are for ML-100K and ML-1M datasets, respectively):

```bash
# 1. Train user and movie CAAEs
python train_attention_autoencoder_1m.py

# 2. Train a rating predictor (pick one)
python rating_predictor_afin_1m.py
python rating_predictor_afin_finetune_ae_1m.py
python rating_predictor_afinca_1m.py
python rating_predictor_afinca_finetune_ae_1m.py

# 3. Interpretability and ablation
python analyze_interpretability_afin_finetuned.py
python branch_zeroing_ablation_afin.py

# 4. Statistical comparisons
python bootstrap_rmse_comparison.py
python bootstrap_afin_family_comparison.py
python compare_afin_vs_afinca.py
```

Fine-tuned predictors and all analysis scripts require the checkpoints produced by the earlier steps.

## Training setup

- CAAE: 1000 epochs, AdamW (lr 1e-3, weight decay 1e-5), input dropout 0.5, embedding dim 128
- AFIN / AFINca: RMSE loss, AdamW (lr 3e-4, weight decay 0.1), cosine annealing, gradient clipping 1.0, batch size 16384, up to 200 epochs, early stopping on validation RMSE (patience 20), dropout 0.2
- Fine-tuning: encoder lr is 0.1x the predictor lr
- Checkpoints are selected by validation RMSE

## Results

| Model | ML-100K RMSE | ML-1M RMSE |
|---|---|---|
| AFIN (fine-tuned) | 0.9073 | 0.8497 |

See the paper for the full tables, multi-seed statistics, and ablations.

## Citation

```bibtex
@article{heydari_caae_afin,
  title   = {Towards Explainability with a Multi-Branch Gated and Cross-Attention Hybrid Rating Predictor Recommender System}
  .
  .
  .
}
```

## MIT License

```
Copyright (c) 2026 Sina Heydari, Amirreza Abbasi, Mohsen Hooshmand, Amirhossein Dadashzadeh Taromi

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
