#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ML-100k (u1 split) entry point for AFIN-v2 (frozen embeddings).

Reuses train()/AFIN_V2/Tee unmodified from rating_predictor_afinv2.py via
import -- only the data source, embedding paths, and entry point differ.

PREREQUISITE: this script loads frozen embedding tensors, not encoder state
dicts, so it depends on train_attention_autoencoder_100k.py having already
been run for ED=128 and having saved:
    users_embeddings_attention_autoencoder_128.pt
    movies_embeddings_attention_autoencoder_128.pt
into AE_OUT_DIR below.
"""

import sys
import os
import torch

from rating_predictor_afinv2 import train, Tee
from data_100k import load_dataset
from settings import MOVIE_LENS_100k_DATASET_PATH

SPLIT = 1
AE_OUT_DIR = f'100k_u{SPLIT}_do5best'   # must match train_attention_autoencoder_100k.py's output_dir
OUT_DIR    = f'100k_u{SPLIT}/afinv2'

os.makedirs(OUT_DIR, exist_ok=True)
sys.stdout = Tee(f'{OUT_DIR}/afinv2_log.txt')
print(f'Logging to {OUT_DIR}/afinv2_log.txt')

users_embeddings_file  = f'{AE_OUT_DIR}/users_embeddings_attention_autoencoder_128.pt'
movies_embeddings_file = f'{AE_OUT_DIR}/movies_embeddings_attention_autoencoder_128.pt'

users_embeddings  = torch.load(users_embeddings_file,  weights_only=True).cpu()
movies_embeddings = torch.load(movies_embeddings_file, weights_only=True).cpu()

train_df, val_df, test_df, \
train_rating_matrix, val_rating_matrix, test_rating_matrix, \
users_features, movies_features = load_dataset(
    MOVIE_LENS_100k_DATASET_PATH, split=SPLIT, val_size=0.15
)

model, history, test_rmse = train(
    train_df, val_df, test_df,
    users_embeddings, movies_embeddings,
    users_features, movies_features,
    interaction_dim    = 256,   # 100k is much smaller than 1M -- start
                                  # narrower than the 1M grid's winning value
                                  # and widen only if val RMSE underfits
    n_attn_heads       = 8,
    n_attn_layers       = 1,
    hidden_dim          = 128,
    n_hidden            = 3,
    dropout             = 0.2,
    use_context_token   = True,
    lr                  = 3e-4,
    weight_decay        = 1e-1,
    epochs              = 200,
    batch_size          = 4096,   # 100k has far fewer rows than 1M
    patience            = 20,
)

torch.save(model.state_dict(), f'{OUT_DIR}/afinv2_best.pt')

print('\n' + '=' * 60)
print('AFIN-V2 (FROZEN) COMPLETE (ML-100k, u1)')
print(f'Test RMSE: {test_rmse:.4f}')
print('=' * 60)
