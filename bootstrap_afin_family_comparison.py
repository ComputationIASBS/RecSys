#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pairwise bootstrap RMSE comparison across four models:
    1. AFIN            (frozen embeddings)   -> 1mdo5best/afin/afin_best.pt
    2. AFIN-v2          (frozen embeddings)   -> 1mdo5best/afinv2/afinv2_best.pt
    3. AFIN fine-tuned  (fine-tuned embeddings)-> 1mdo5best/afin_finetune_ae/
    4. AFIN-v2 fine-tuned (fine-tuned embeds)  -> 1mdo5best/afinv2_finetune_ae/

Generates per-sample predictions for all four models on the SAME test set,
in the SAME row order, so residuals are paired -- this is required for a
paired bootstrap (each resample draws the same indices for every model, so
differences reflect the models, not resampling noise).

For each of the 6 pairs, reports:
  - RMSE for both models
  - Mean and 95% CI of the bootstrapped RMSE difference (A - B)
  - Whether the CI excludes zero (i.e. the difference is significant)

ARCHITECTURE PARAMETERS
------------------------
AFIN and AFIN-v2 architecture hyperparameters below must match what was
actually used to produce the checkpoints being loaded (interaction_dim,
hidden_dim, n_hidden, dropout for AFIN; plus n_attn_heads / n_attn_layers /
use_context_token for AFIN-v2). Confirmed against grid search results before
running -- update ARCH_* dicts below if your winning configuration differs.
"""

import sys
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import root_mean_squared_error

from rating_predictor_afin import AttentiveFactorizationInteractionNetwork
from rating_predictor_afinv2 import AFIN_V2
from rating_predictor_afin_finetune_ae import Encoder as FinetuneEncoder

from data_ml1m import load_dataset
from settings import MOVIE_LENS_1M_DATASET_PATH


# ---------------------------------------------------------------------------
# Architecture configs -- MUST match the checkpoints being loaded
# ---------------------------------------------------------------------------

ARCH_AFIN = dict(
    interaction_dim = 1536,
    hidden_dim      = 128,
    n_hidden        = 5,
    dropout         = 0.2,
)

ARCH_AFINV2 = dict(
    interaction_dim   = 256,
    n_attn_heads      = 8,
    n_attn_layers     = 1,
    hidden_dim        = 128,
    n_hidden          = 5,
    dropout           = 0.2,
    use_context_token = True,
)

EMBEDDING_DIM = 128
AE_DROPOUT    = 0.5

CKPT = dict(
    afin_frozen       = '1mdo5best/afin/afin_best.pt',
    afinv2_frozen     = '1mdo5best/afinv2/afinv2_best.pt',
    afin_ft           = '1mdo5best/afin_finetune_ae/afin_finetuned_best.pt',
    afin_ft_users_enc = '1mdo5best/afin_finetune_ae/users_encoder_finetuned_best.pt',
    afin_ft_movies_enc= '1mdo5best/afin_finetune_ae/movies_encoder_finetuned_best.pt',
    afinv2_ft           = '1mdo5best/afinv2_finetune_ae/afinv2_finetuned_best.pt',
    afinv2_ft_users_enc = '1mdo5best/afinv2_finetune_ae/users_encoder_finetuned_best.pt',
    afinv2_ft_movies_enc= '1mdo5best/afinv2_finetune_ae/movies_encoder_finetuned_best.pt',
    users_embeddings  = '1mdo5best/attae/users_embeddings_attention_autoencoder_128.pt',
    movies_embeddings = '1mdo5best/attae/movies_embeddings_attention_autoencoder_128.pt',
)


# ---------------------------------------------------------------------------
# Prediction generation
# ---------------------------------------------------------------------------

def get_test_batches(test_df, batch_size=16384):
    """Yields (uid_tensor, mid_tensor, ratings_tensor) in a fixed row order."""
    uids = torch.tensor(test_df['user_id'].values,  dtype=torch.long)
    mids = torch.tensor(test_df['movie_id'].values, dtype=torch.long)
    ys   = torch.tensor(test_df['rating'].values,   dtype=torch.float32)
    for i in range(0, len(ys), batch_size):
        yield uids[i:i+batch_size], mids[i:i+batch_size], ys[i:i+batch_size]


def predict_frozen(model, test_df, users_embeddings, movies_embeddings,
                    users_features, movies_features, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for uid, mid, y in get_test_batches(test_df):
            u_emb = users_embeddings[uid].to(device)
            m_emb = movies_embeddings[mid].to(device)
            u_feat = users_features[uid].float().to(device)
            m_feat = movies_features[mid].float().to(device)
            y_hat = model(u_emb, m_emb, u_feat, m_feat)
            preds.append(y_hat.cpu())
    return torch.cat(preds).numpy()


def predict_finetuned(model, users_encoder, movies_encoder, test_df,
                       trainval_matrix, users_features, movies_features, device):
    model.eval(); users_encoder.eval(); movies_encoder.eval()
    preds = []
    with torch.no_grad():
        users_emb_full  = users_encoder(trainval_matrix)
        movies_emb_full = movies_encoder(trainval_matrix.T)
        for uid, mid, y in get_test_batches(test_df):
            uid_d, mid_d = uid.to(device), mid.to(device)
            u_emb = users_emb_full[uid_d]
            m_emb = movies_emb_full[mid_d]
            u_feat = users_features[uid].float().to(device)
            m_feat = movies_features[mid].float().to(device)
            y_hat = model(u_emb, m_emb, u_feat, m_feat)
            preds.append(y_hat.cpu())
    return torch.cat(preds).numpy()


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------

def paired_bootstrap_rmse_diff(y_true, preds_a, preds_b, n_boot=10000, seed=42):
    """
    Resamples row indices (with replacement) n_boot times; for each resample,
    computes RMSE(a) - RMSE(b) using THE SAME indices for both models
    (paired), so the difference isolates model performance, not resampling
    variance in which rows got picked.
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rmse_a = root_mean_squared_error(y_true[idx], preds_a[idx])
        rmse_b = root_mean_squared_error(y_true[idx], preds_b[idx])
        diffs[i] = rmse_a - rmse_b
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return diffs.mean(), ci_low, ci_high


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    users_features  = users_features.float()
    movies_features = movies_features.float()

    users_embeddings  = torch.load(CKPT['users_embeddings'],  weights_only=True).cpu()
    movies_embeddings = torch.load(CKPT['movies_embeddings'], weights_only=True).cpu()

    trainval_matrix = (train_rating_matrix + val_rating_matrix).to(torch.float32).to(device)

    n_users  = trainval_matrix.shape[0]
    n_movies = trainval_matrix.shape[1]

    y_true = test_df['rating'].values.astype(np.float32)

    print('Loading models and generating predictions...')

    # --- AFIN frozen ---------------------------------------------------
    afin_frozen = AttentiveFactorizationInteractionNetwork(
        user_emb_dim   = users_embeddings.shape[1],
        movie_emb_dim  = movies_embeddings.shape[1],
        user_feat_dim  = users_features.shape[1],
        movie_feat_dim = movies_features.shape[1],
        **ARCH_AFIN,
    ).to(device)
    afin_frozen.load_state_dict(torch.load(CKPT['afin_frozen'], weights_only=True, map_location=device))
    preds_afin_frozen = predict_frozen(
        afin_frozen, test_df, users_embeddings, movies_embeddings,
        users_features, movies_features, device
    )
    print(f'  AFIN frozen RMSE:            {root_mean_squared_error(y_true, preds_afin_frozen):.4f}')

    # --- AFIN-v2 frozen --------------------------------------------------
    afinv2_frozen = AFIN_V2(
        user_emb_dim   = users_embeddings.shape[1],
        movie_emb_dim  = movies_embeddings.shape[1],
        user_feat_dim  = users_features.shape[1],
        movie_feat_dim = movies_features.shape[1],
        **ARCH_AFINV2,
    ).to(device)
    afinv2_frozen.load_state_dict(torch.load(CKPT['afinv2_frozen'], weights_only=True, map_location=device))
    preds_afinv2_frozen = predict_frozen(
        afinv2_frozen, test_df, users_embeddings, movies_embeddings,
        users_features, movies_features, device
    )
    print(f'  AFIN-v2 frozen RMSE:         {root_mean_squared_error(y_true, preds_afinv2_frozen):.4f}')

    # --- AFIN fine-tuned --------------------------------------------------
    afin_ft = AttentiveFactorizationInteractionNetwork(
        user_emb_dim   = EMBEDDING_DIM,
        movie_emb_dim  = EMBEDDING_DIM,
        user_feat_dim  = users_features.shape[1],
        movie_feat_dim = movies_features.shape[1],
        **ARCH_AFIN,
    ).to(device)
    afin_ft.load_state_dict(torch.load(CKPT['afin_ft'], weights_only=True, map_location=device))
    afin_ft_users_enc  = FinetuneEncoder(n_movies, EMBEDDING_DIM, dropout=AE_DROPOUT).to(device)
    afin_ft_movies_enc = FinetuneEncoder(n_users,  EMBEDDING_DIM, dropout=AE_DROPOUT).to(device)
    afin_ft_users_enc.load_state_dict(torch.load(CKPT['afin_ft_users_enc'], weights_only=True, map_location=device))
    afin_ft_movies_enc.load_state_dict(torch.load(CKPT['afin_ft_movies_enc'], weights_only=True, map_location=device))
    preds_afin_ft = predict_finetuned(
        afin_ft, afin_ft_users_enc, afin_ft_movies_enc, test_df,
        trainval_matrix, users_features, movies_features, device
    )
    print(f'  AFIN fine-tuned RMSE:        {root_mean_squared_error(y_true, preds_afin_ft):.4f}')

    # --- AFIN-v2 fine-tuned -----------------------------------------------
    afinv2_ft = AFIN_V2(
        user_emb_dim   = EMBEDDING_DIM,
        movie_emb_dim  = EMBEDDING_DIM,
        user_feat_dim  = users_features.shape[1],
        movie_feat_dim = movies_features.shape[1],
        **ARCH_AFINV2,
    ).to(device)
    afinv2_ft.load_state_dict(torch.load(CKPT['afinv2_ft'], weights_only=True, map_location=device))
    afinv2_ft_users_enc  = FinetuneEncoder(n_movies, EMBEDDING_DIM, dropout=AE_DROPOUT).to(device)
    afinv2_ft_movies_enc = FinetuneEncoder(n_users,  EMBEDDING_DIM, dropout=AE_DROPOUT).to(device)
    afinv2_ft_users_enc.load_state_dict(torch.load(CKPT['afinv2_ft_users_enc'], weights_only=True, map_location=device))
    afinv2_ft_movies_enc.load_state_dict(torch.load(CKPT['afinv2_ft_movies_enc'], weights_only=True, map_location=device))
    preds_afinv2_ft = predict_finetuned(
        afinv2_ft, afinv2_ft_users_enc, afinv2_ft_movies_enc, test_df,
        trainval_matrix, users_features, movies_features, device
    )
    print(f'  AFIN-v2 fine-tuned RMSE:     {root_mean_squared_error(y_true, preds_afinv2_ft):.4f}')

    # --- Pairwise bootstrap -------------------------------------------------
    models = {
        'AFIN (frozen)':         preds_afin_frozen,
        'AFIN-v2 (frozen)':      preds_afinv2_frozen,
        'AFIN (fine-tuned)':     preds_afin_ft,
        'AFIN-v2 (fine-tuned)':  preds_afinv2_ft,
    }

    print('\n' + '=' * 70)
    print('PAIRWISE BOOTSTRAP RMSE COMPARISON  (10,000 resamples, 95% CI)')
    print('=' * 70)

    names = list(models.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            mean_diff, ci_low, ci_high = paired_bootstrap_rmse_diff(
                y_true, models[a], models[b]
            )
            significant = not (ci_low <= 0 <= ci_high)
            sig_str = 'SIGNIFICANT' if significant else 'not significant'
            print(f'\n{a}  vs  {b}')
            print(f'  RMSE({a}) = {root_mean_squared_error(y_true, models[a]):.4f}   '
                  f'RMSE({b}) = {root_mean_squared_error(y_true, models[b]):.4f}')
            print(f'  Mean diff (a - b): {mean_diff:+.4f}   95% CI: [{ci_low:+.4f}, {ci_high:+.4f}]   -> {sig_str}')

    print('\n' + '=' * 70)