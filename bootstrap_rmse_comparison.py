#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paired bootstrap comparison of test-set RMSE between models.

For each pair of models, resamples the (shared) test set with replacement
many times, computes RMSE for both models on each resample, and reports
the distribution of the RMSE delta (model_a - model_b). A 95% CI that
excludes 0 means the difference is significant at that level; a CI that
straddles 0 means the models are statistically indistinguishable — which
is exactly the evidence needed to support a "negative ablation" claim
(e.g. AFIN vs AFIN-v2).

Usage: fill in `load_predictions()` for however you currently generate
per-sample test predictions for each model, then run the script.
"""

import numpy as np
import pandas as pd
from itertools import combinations


# ---------------------------------------------------------------------------
# Core bootstrap routine
# ---------------------------------------------------------------------------

def bootstrap_rmse_delta(y_true, preds_a, preds_b, n_boot=10000, ci=0.95, seed=42):
    """
    y_true, preds_a, preds_b : 1D numpy arrays, same length, same sample order.

    Returns a dict with:
      rmse_a, rmse_b        : point-estimate RMSEs on the full test set
      delta                 : rmse_a - rmse_b (point estimate)
      boot_deltas           : (n_boot,) array of resampled deltas
      ci_low, ci_high       : percentile CI on the delta
      p_value               : two-sided bootstrap p-value for delta == 0
      significant           : True if the CI excludes 0
    """
    rng = np.random.default_rng(seed)
    y_true  = np.asarray(y_true)
    preds_a = np.asarray(preds_a)
    preds_b = np.asarray(preds_b)
    n = len(y_true)
    assert len(preds_a) == n and len(preds_b) == n

    def rmse(y, p):
        return np.sqrt(np.mean((y - p) ** 2))

    rmse_a = rmse(y_true, preds_a)
    rmse_b = rmse(y_true, preds_b)
    delta  = rmse_a - rmse_b

    boot_deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)          # resample WITH replacement
        boot_deltas[i] = rmse(y_true[idx], preds_a[idx]) - rmse(y_true[idx], preds_b[idx])

    alpha = 1 - ci
    ci_low, ci_high = np.percentile(boot_deltas, [100 * alpha / 2, 100 * (1 - alpha / 2)])

    # two-sided bootstrap p-value: proportion of resampled deltas on the
    # opposite side of 0 from the observed delta, doubled
    if delta >= 0:
        p_value = 2 * np.mean(boot_deltas <= 0)
    else:
        p_value = 2 * np.mean(boot_deltas >= 0)
    p_value = min(p_value, 1.0)

    return {
        'rmse_a': rmse_a,
        'rmse_b': rmse_b,
        'delta': delta,
        'boot_deltas': boot_deltas,
        'ci_low': ci_low,
        'ci_high': ci_high,
        'p_value': p_value,
        'significant': not (ci_low <= 0 <= ci_high),
    }


def run_all_pairs(y_true, model_preds: dict, n_boot=10000, ci=0.95, seed=42):
    """
    model_preds : {model_name: preds_array} for every model, all aligned to
                  the same y_true / same sample order.

    Returns a tidy DataFrame, one row per pair.
    """
    rows = []
    for name_a, name_b in combinations(model_preds.keys(), 2):
        result = bootstrap_rmse_delta(
            y_true, model_preds[name_a], model_preds[name_b],
            n_boot=n_boot, ci=ci, seed=seed,
        )
        rows.append({
            'model_a': name_a,
            'model_b': name_b,
            'rmse_a': result['rmse_a'],
            'rmse_b': result['rmse_b'],
            'delta (a-b)': result['delta'],
            f'ci_low_{int(ci*100)}': result['ci_low'],
            f'ci_high_{int(ci*100)}': result['ci_high'],
            'p_value': result['p_value'],
            'significant': result['significant'],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Prediction loading — fill this in for your checkpoints
# ---------------------------------------------------------------------------

def load_predictions(test_df, users_embeddings, movies_embeddings,
                      users_features, movies_features, device):
    """
    Returns (y_true, {model_name: preds}) for AFIN and AFIN-v2 on the
    shared test set. Adjust checkpoint paths / hyperparameters below to
    match your actual saved artifacts (read them off the corresponding
    *_grid_search_results.csv if unsure).
    """
    import torch
    from torch.utils.data import DataLoader

    y_true = test_df['rating'].values.astype(np.float32)
    model_preds = {}

    # ---- AFIN ----
    from rating_predictor_afin import AttentiveFactorizationInteractionNetwork
    from rating_predictor_afin import InteractionDataset as AfinDS
    afin = AttentiveFactorizationInteractionNetwork(
        user_emb_dim=users_embeddings.shape[1], movie_emb_dim=movies_embeddings.shape[1],
        user_feat_dim=users_features.shape[1], movie_feat_dim=movies_features.shape[1],
        interaction_dim=1536, hidden_dim=128, n_hidden=5, dropout=0.2,
    ).to(device)
    afin.load_state_dict(torch.load('1mdo5best/afin/afin_best.pt', map_location=device, weights_only=True))
    afin.eval()

    test_ds = AfinDS(test_df, users_embeddings, movies_embeddings, users_features, movies_features)
    loader = DataLoader(test_ds, batch_size=8192, shuffle=False)
    preds = []
    with torch.no_grad():
        for u_emb, m_emb, u_feat, m_feat, y in loader:
            u_emb, m_emb = u_emb.to(device), m_emb.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)
            preds.append(afin(u_emb, m_emb, u_feat, m_feat).cpu().numpy())
    model_preds['AFIN'] = np.concatenate(preds)

    # ---- AFIN-v2 ----
    from rating_predictor_afinv2 import AFIN_V2, InteractionDataset as AfinV2DS
    afinv2 = AFIN_V2(
        user_emb_dim=users_embeddings.shape[1], movie_emb_dim=movies_embeddings.shape[1],
        user_feat_dim=users_features.shape[1], movie_feat_dim=movies_features.shape[1],
        interaction_dim=128, n_attn_heads=8, n_attn_layers=1,
        hidden_dim=128, n_hidden=5, dropout=0.2, use_context_token=True,
    ).to(device)
    afinv2.load_state_dict(torch.load('1mdo5best/afinv2/afinv2_best.pt', map_location=device, weights_only=True))
    afinv2.eval()

    test_ds = AfinV2DS(test_df, users_embeddings, movies_embeddings, users_features, movies_features)
    loader = DataLoader(test_ds, batch_size=8192, shuffle=False)
    preds = []
    with torch.no_grad():
        for u_emb, m_emb, u_feat, m_feat, y in loader:
            u_emb, m_emb = u_emb.to(device), m_emb.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)
            preds.append(afinv2(u_emb, m_emb, u_feat, m_feat).cpu().numpy())
    model_preds['AFIN-v2'] = np.concatenate(preds)

    return y_true, model_preds


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import torch
    from data_ml1m import load_dataset
    from settings import MOVIE_LENS_1M_DATASET_PATH

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    users_embeddings  = torch.load(
        '1mdo5best/attae/users_embeddings_attention_autoencoder_128.pt',
        weights_only=True
    ).cpu()
    movies_embeddings = torch.load(
        '1mdo5best/attae/movies_embeddings_attention_autoencoder_128.pt',
        weights_only=True
    ).cpu()

    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    y_true, model_preds = load_predictions(
        test_df, users_embeddings, movies_embeddings,
        users_features, movies_features, device,
    )

    results = run_all_pairs(y_true, model_preds, n_boot=10000, ci=0.95, seed=42)
    pd.set_option('display.width', 120)
    print(results.to_string(index=False))
    results.to_csv('bootstrap_rmse_comparison_results.csv', index=False)
    print('\nSaved to bootstrap_rmse_comparison_results.csv')