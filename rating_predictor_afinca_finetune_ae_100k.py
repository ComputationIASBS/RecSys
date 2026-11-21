#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ML-100k (u1 split) entry point for fine-tuned AFIN-v2 (joint encoder +
AFIN-v2 training, differential LR).

Reuses train()/Encoder/load_pretrained_encoder/Tee unmodified from
rating_predictor_afinv2_finetune_ae.py via import -- only the data source,
checkpoint paths, and entry point differ.

PREREQUISITE: this script loads pretrained encoder *state dicts*, not full
embeddings. train_attention_autoencoder_100k.py needs to save
model.encoder.state_dict() (see rating_predictor_afin_finetune_ae_100k.py
for the exact insertion points) before this script has anything to load,
i.e.:
    torch.save(model.encoder.state_dict(),
               f"{output_dir}/users_encoder_state_{ED}.pt")   # users block
    torch.save(model.encoder.state_dict(),
               f"{output_dir}/movies_encoder_state_{ED}.pt")  # movies block
rerun for ED=128 (matching embedding_dim below) so the two checkpoint files
referenced here actually exist.
"""

import sys
import os
import torch

from rating_predictor_afinv2_finetune_ae import train, Tee
from data_100k import load_dataset
from settings import MOVIE_LENS_100k_DATASET_PATH

SPLIT = 1
AE_OUT_DIR = f'100k_u{SPLIT}_do5best'          # must match train_attention_autoencoder_100k.py's output_dir
OUT_DIR    = f'100k_u{SPLIT}/afinv2_finetune_ae'

os.makedirs(OUT_DIR, exist_ok=True)
sys.stdout = Tee(f'{OUT_DIR}/afinv2_finetune_ae_log.txt')
print(f'Logging to {OUT_DIR}/afinv2_finetune_ae_log.txt')

train_df, val_df, test_df, \
train_rating_matrix, val_rating_matrix, test_rating_matrix, \
users_features, movies_features = load_dataset(
    MOVIE_LENS_100k_DATASET_PATH, split=SPLIT, val_size=0.15
)

afin, users_encoder, movies_encoder, history, test_rmse, test_mae = train(
    train_df, val_df, test_df,
    train_rating_matrix, val_rating_matrix,
    users_features, movies_features,
    users_encoder_ckpt   = f'{AE_OUT_DIR}/users_encoder_state_128.pt',
    movies_encoder_ckpt  = f'{AE_OUT_DIR}/movies_encoder_state_128.pt',
    embedding_dim        = 128,
    interaction_dim       = 256,   # match the frozen AFIN-v2 100k run
                                     # (rating_predictor_afinv2_100k.py) so
                                     # the fine-tuned comparison starts from
                                     # the same architecture
    n_attn_heads          = 8,
    n_attn_layers         = 1,
    use_context_token     = True,
    hidden_dim            = 128,
    n_hidden              = 3,
    dropout               = 0.2,
    afin_lr               = 3e-4,
    encoder_lr_mult        = 0.1,
    weight_decay            = 1e-1,
    epochs                  = 200,
    batch_size              = 4096,   # 100k has far fewer rows than 1M
    patience                = 20,
)

torch.save(afin.state_dict(),
           f'{OUT_DIR}/afinv2_finetuned_best.pt')
torch.save(users_encoder.state_dict(),
           f'{OUT_DIR}/users_encoder_finetuned_best.pt')
torch.save(movies_encoder.state_dict(),
           f'{OUT_DIR}/movies_encoder_finetuned_best.pt')

print('\n' + '=' * 60)
print('FINE-TUNED AFIN-V2 COMPLETE (ML-100k, u1)')
print(f'Test RMSE: {test_rmse:.4f}')
print(f'Test MAE:  {test_mae:.4f}')
print('Compare against frozen-embedding AFIN-v2 on the same 100k split '
      '(see rating_predictor_afinv2_100k.py results).')
print('=' * 60)
