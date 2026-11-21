#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Matched-capacity comparison: AFIN vs AFIN-v2.

The grid search results for AFIN-v2 landed in a suspiciously tight RMSE
band (0.850-0.852) regardless of heads/layers/interaction_dim. Before
concluding anything about cross-attention, we need to know two things:

  1. Does plain AFIN land in the *same* band at the *same* capacity
     (interaction_dim, hidden_dim, n_hidden)? If yes, the tight band is
     just this dataset's noise floor at this capacity, not evidence that
     cross-attention is a no-op.
  2. Is the attention inside AFIN-v2 actually doing selective routing
     between branches, or has it collapsed to near-identity / near-uniform
     (in which case it IS effectively a no-op, and the matched RMSE
     would be expected)?

This script trains both models once each at a fixed, matched capacity,
prints RMSEs side by side, and runs attention_diagnostics on the v2 model.
"""

import sys
import torch
import gc

from rating_predictor_attention import train as train_afin
from rating_predictor_attention_v2 import (
    train as train_afin_v2,
    AFIN_V2,
    InteractionDataset,
    attention_diagnostics,
)
from torch.utils.data import DataLoader
from data_ml1m import load_dataset
from settings import MOVIE_LENS_1M_DATASET_PATH

# ---------------------------------------------------------------------------
# Matched capacity config -- change these together, keep them identical
# across both models for a fair comparison.
# ---------------------------------------------------------------------------
MATCHED = dict(
    interaction_dim = 256,
    hidden_dim      = 128,
    n_hidden        = 5,
    dropout         = 0.2,
    lr              = 3e-4,
    weight_decay    = 1e-1,
)
FIXED = dict(epochs=200, batch_size=16384, patience=20)

# AFIN-v2-only params
V2_EXTRA = dict(n_attn_heads=8, n_attn_layers=2, use_context_token=True)


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    users_embeddings_file  = '1mdo5best/attae/users_embeddings_attention_autoencoder_128.pt'
    movies_embeddings_file = '1mdo5best/attae/movies_embeddings_attention_autoencoder_128.pt'
    users_embeddings  = torch.load(users_embeddings_file,  weights_only=True).cpu()
    movies_embeddings = torch.load(movies_embeddings_file, weights_only=True).cpu()

    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    print('=' * 60)
    print(f'MATCHED CAPACITY: {MATCHED}')
    print('=' * 60)

    # --- AFIN (no cross-attention) -----------------------------------------
    print('\n--- Training AFIN (baseline gate, no cross-attention) ---')
    afin_model, afin_hist, afin_test_rmse = train_afin(
        train_df, val_df, test_df,
        users_embeddings, movies_embeddings,
        users_features, movies_features,
        **MATCHED, **FIXED,
    )
    afin_val_rmse = min(afin_hist['val_rmse'])
    del afin_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- AFIN-v2 (cross-attention) ------------------------------------------
    print('\n--- Training AFIN-v2 (cross-attention over branches) ---')
    v2_model, v2_hist, v2_test_rmse = train_afin_v2(
        train_df, val_df, test_df,
        users_embeddings, movies_embeddings,
        users_features, movies_features,
        **MATCHED, **V2_EXTRA, **FIXED,
    )
    v2_val_rmse = min(v2_hist['val_rmse'])

    # --- Side-by-side ---------------------------------------------------------
    print('\n' + '=' * 60)
    print('RESULTS (matched capacity)')
    print('=' * 60)
    print(f'{"Model":<12} {"val_rmse":>10} {"test_rmse":>10}')
    print(f'{"AFIN":<12} {afin_val_rmse:>10.4f} {afin_test_rmse:>10.4f}')
    print(f'{"AFIN-v2":<12} {v2_val_rmse:>10.4f} {v2_test_rmse:>10.4f}')
    delta = afin_test_rmse - v2_test_rmse
    pct = 100 * delta / afin_test_rmse
    print(f'\nDelta (AFIN - AFIN-v2) on test RMSE: {delta:+.4f}  ({pct:+.2f}%)')
    if abs(pct) < 0.5:
        print('-> Difference is within noise; cross-attention is likely '
              'NOT contributing meaningfully at this capacity.')
    elif delta > 0:
        print('-> AFIN-v2 improves over AFIN at matched capacity.')
    else:
        print('-> AFIN-v2 is WORSE than AFIN at matched capacity -- '
              'cross-attention may be adding optimisation difficulty '
              'without benefit here.')

    # --- Attention diagnostics on the trained v2 model ------------------------
    val_ds = InteractionDataset(val_df, users_embeddings, movies_embeddings,
                                users_features, movies_features)
    val_loader = DataLoader(val_ds, batch_size=FIXED['batch_size'], shuffle=False)
    attention_diagnostics(v2_model, val_loader, device)


if __name__ == '__main__':
    main()
