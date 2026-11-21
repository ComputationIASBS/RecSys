#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AFIN-v2 + fine-tuned autoencoder embeddings (Option 3: pretrain, then unfreeze).

Same idea as rating_predictor_afin_finetune_ae.py, applied to AFIN-v2 (the
cross-branch self-attention variant) instead of AFIN. Useful comparison: AFIN
fine-tuned improved meaningfully over frozen AFIN (0.8505 vs 0.8571) -- this
checks whether AFIN-v2's extra branch-to-branch attention capacity actually
makes better use of fine-tuned embeddings, or whether it remains a wash the
way it was with frozen embeddings (0.8637 vs AFIN's 0.8571).

WHY THIS SCRIPT EXISTS
-----------------------
The existing pipeline is two-stage and fully decoupled:
  Stage 1 (train_user_attention_autoencoder.py / train_movie_attention_autoencoder.py)
      trains the AttentionAutoEncoder to minimise *reconstruction* RMSE on the
      rating matrix, then saves only the extracted embedding tensors.
  Stage 2 (rating_predictor_afin.py, etc.)
      loads those embeddings as frozen inputs -- no gradient from the rating-
      prediction loss ever reaches the encoder.

This script keeps Stage 1 as pretraining, but instead of freezing the
resulting embeddings, it keeps the encoder attached to the graph and lets
AFIN's rating loss fine-tune it (with a lower learning rate than AFIN's own
parameters, since the encoder starts from a good pretrained point and rating-
loss gradients are noisier / sparser per sample than the full matrix
reconstruction signal used in Stage 1).

This gives you a directly-comparable new row for your ablation table:
"AFIN, frozen embeddings" (existing 0.8571 result) vs.
"AFIN, fine-tuned embeddings" (this script).

PREREQUISITE -- ONE-TIME CHANGE TO STAGE 1 SCRIPTS
----------------------------------------------------
Your current AE training scripts only save the *extracted embeddings*, not
the encoder's weights, so there is nothing to resume fine-tuning from yet.
Add these two lines to each script, right after the existing
`torch.save(..._embeddings, ...)` call, then rerun them once:

  train_user_attention_autoencoder.py:
      torch.save(model.encoder.state_dict(),
                 f'1mdo5best/attae/users_encoder_state_{ED}.pt')

  train_movie_attention_autoencoder.py:
      torch.save(model.encoder.state_dict(),
                 f'1mdo5best/attae/movies_encoder_state_{ED}.pt')

Until those checkpoints exist, this script will raise a clear FileNotFoundError
telling you which one is missing.

NOTE ON WHAT "ENCODER" MEANS HERE
-----------------------------------
`AttentionAutoEncoder.encoder` (see attention_auto_encoder.py) is the plain
Dropout -> Linear -> LeakyReLU -> Linear -> LeakyReLU stack. It does NOT
include the cross-entity attention smoothing (fc1_attention / fc2_attention /
sim_matrix) that happens inside `forward()` -- the embeddings you've been
using all along (and the ones this script fine-tunes) are the raw encoder
output, consistent with how Stage 1 extracts them
(`model.encoder(train_rating_matrix.T)` / `model.encoder(train_rating_matrix)`).
"""

import sys
import os
import copy
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

from rating_predictor_afinv2 import (
    AFIN_V2,
    ResidualBlock,   # noqa: F401  (imported for reuse / clarity, used inside AFIN_V2)
    Tee,
)


# ---------------------------------------------------------------------------
# Encoder (structurally identical to AttentionAutoEncoder.encoder, so
# pretrained state dicts load in directly)
# ---------------------------------------------------------------------------

class Encoder(nn.Module):
    def __init__(self, input_dim, embedding_dim, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(input_dim, embedding_dim * 2),
            nn.LeakyReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LeakyReLU(),
        )

    def forward(self, x):
        return self.net(x)


def load_pretrained_encoder(state_dict_path, input_dim, embedding_dim, dropout=0.5):
    if not os.path.exists(state_dict_path):
        raise FileNotFoundError(
            f'Missing pretrained encoder checkpoint: {state_dict_path}\n'
            f'See the PREREQUISITE section at the top of this file -- you need '
            f'to add a `torch.save(model.encoder.state_dict(), ...)` line to the '
            f'corresponding Stage 1 script and rerun it once.'
        )
    encoder = Encoder(input_dim, embedding_dim, dropout=dropout)
    state = torch.load(state_dict_path, weights_only=True, map_location='cpu')
    # state_dict keys come from AttentionAutoEncoder.encoder, a bare
    # nn.Sequential (keys like "1.weight"), not from our Encoder wrapper
    # (keys like "net.1.weight") -- load into the inner Sequential directly.
    encoder.net.load_state_dict(state)
    return encoder


# ---------------------------------------------------------------------------
# Dataset -- yields indices, not precomputed embeddings, since embeddings are
# now computed on the fly (with gradient) inside the training loop.
# ---------------------------------------------------------------------------

class IndexDataset(Dataset):
    def __init__(self, df, users_features, movies_features):
        self.user_ids  = torch.tensor(df['user_id'].values,  dtype=torch.long)
        self.movie_ids = torch.tensor(df['movie_id'].values, dtype=torch.long)
        self.ratings   = torch.tensor(df['rating'].values,   dtype=torch.float32)
        self.u_feat = users_features.float()
        self.m_feat = movies_features.float()

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        uid = self.user_ids[idx]
        mid = self.movie_ids[idx]
        return uid, mid, self.u_feat[uid], self.m_feat[mid], self.ratings[idx]


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    train_df, val_df, test_df,
    train_rating_matrix, val_rating_matrix,
    users_features, movies_features,
    users_encoder_ckpt, movies_encoder_ckpt,
    embedding_dim     = 128,
    ae_dropout        = 0.5,
    interaction_dim   = 256,
    n_attn_heads      = 8,
    n_attn_layers     = 1,
    use_context_token = True,
    hidden_dim        = 128,
    n_hidden          = 5,
    dropout           = 0.2,
    afin_lr         = 3e-4,
    encoder_lr_mult = 0.1,      # encoder LR = afin_lr * encoder_lr_mult
    weight_decay    = 1e-1,
    epochs          = 200,
    batch_size      = 16384,
    patience        = 20,
    device          = None,
):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    n_users  = train_rating_matrix.shape[0]
    n_movies = train_rating_matrix.shape[1]

    # --- encoders: pretrained init, then fine-tuned jointly -----------------
    users_encoder  = load_pretrained_encoder(
        users_encoder_ckpt,  input_dim=n_movies, embedding_dim=embedding_dim, dropout=ae_dropout
    ).to(device)
    movies_encoder = load_pretrained_encoder(
        movies_encoder_ckpt, input_dim=n_users,  embedding_dim=embedding_dim, dropout=ae_dropout
    ).to(device)

    # rating matrices used as encoder *input* -- train-only during training
    # to avoid leaking val ratings into the signal the encoder trains on.
    train_matrix_dev = train_rating_matrix.to(torch.float32).to(device)
    trainval_matrix_dev = (train_rating_matrix + val_rating_matrix).to(torch.float32).to(device)

    afin = AFIN_V2(
        user_emb_dim      = embedding_dim,
        movie_emb_dim     = embedding_dim,
        user_feat_dim     = users_features.shape[1],
        movie_feat_dim    = movies_features.shape[1],
        interaction_dim   = interaction_dim,
        n_attn_heads      = n_attn_heads,
        n_attn_layers     = n_attn_layers,
        hidden_dim        = hidden_dim,
        n_hidden          = n_hidden,
        dropout           = dropout,
        use_context_token = use_context_token,
    ).to(device)

    train_ds = IndexDataset(train_df, users_features, movies_features)
    val_ds   = IndexDataset(val_df,   users_features, movies_features)
    test_ds  = IndexDataset(test_df,  users_features, movies_features)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                               num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                               num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                               num_workers=2, pin_memory=True)

    optimizer = torch.optim.AdamW([
        {'params': afin.parameters(),           'lr': afin_lr},
        {'params': users_encoder.parameters(),  'lr': afin_lr * encoder_lr_mult},
        {'params': movies_encoder.parameters(), 'lr': afin_lr * encoder_lr_mult},
    ], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn   = nn.MSELoss()

    best_val_rmse = float('inf')
    best_state    = None
    patience_ctr  = 0
    history = {'train_rmse': [], 'val_rmse': []}

    def embed(uid, mid, matrix):
        # Full-matrix forward each step so gradients reach the encoder for
        # exactly the rows touched by this batch. Cheap: the encoder is a
        # small MLP, not the full autoencoder (no attention smoothing here).
        users_emb_full  = users_encoder(matrix)          # (n_users, ED)
        movies_emb_full = movies_encoder(matrix.T)        # (n_movies, ED)
        return users_emb_full[uid], movies_emb_full[mid]

    for epoch in range(1, epochs + 1):
        # --- train ------------------------------------------------------
        afin.train()
        users_encoder.train()
        movies_encoder.train()
        preds_all, targets_all = [], []
        for uid, mid, u_feat, m_feat, y in train_loader:
            uid, mid = uid.to(device), mid.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            u_emb, m_emb = embed(uid, mid, train_matrix_dev)
            y_hat = afin(u_emb, m_emb, u_feat, m_feat)
            loss = loss_fn(y_hat, y)
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(afin.parameters()) + list(users_encoder.parameters()) +
                list(movies_encoder.parameters()), 1.0
            )
            optimizer.step()

            preds_all.append(y_hat.detach().cpu())
            targets_all.append(y.cpu())

        scheduler.step()
        train_rmse = root_mean_squared_error(
            torch.cat(targets_all).numpy(), torch.cat(preds_all).numpy()
        )

        # --- validate -----------------------------------------------------
        # embeddings at val time are recomputed from train-only matrix still
        # (val ratings must not leak into the encoder's input at selection time)
        afin.eval()
        users_encoder.eval()
        movies_encoder.eval()
        preds_all, targets_all = [], []
        with torch.no_grad():
            for uid, mid, u_feat, m_feat, y in val_loader:
                uid, mid = uid.to(device), mid.to(device)
                u_feat, m_feat = u_feat.to(device), m_feat.to(device)
                u_emb, m_emb = embed(uid, mid, train_matrix_dev)
                y_hat = afin(u_emb, m_emb, u_feat, m_feat)
                preds_all.append(y_hat.cpu())
                targets_all.append(y)

        val_rmse = root_mean_squared_error(
            torch.cat(targets_all).numpy(), torch.cat(preds_all).numpy()
        )

        history['train_rmse'].append(train_rmse)
        history['val_rmse'].append(val_rmse)
        print(f'[{epoch:3d}/{epochs}] train_rmse={train_rmse:.4f}  '
              f'val_rmse={val_rmse:.4f}  best={best_val_rmse:.4f}')

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state = {
                'afin':            copy.deepcopy(afin.state_dict()),
                'users_encoder':   copy.deepcopy(users_encoder.state_dict()),
                'movies_encoder':  copy.deepcopy(movies_encoder.state_dict()),
            }
            patience_ctr = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f'Early stopping at epoch {epoch}.')
                break

    # --- test -------------------------------------------------------------
    # final embeddings use train+val combined, matching Stage 1's convention
    # for how embeddings are extracted once training is finished.
    afin.load_state_dict(best_state['afin'])
    users_encoder.load_state_dict(best_state['users_encoder'])
    movies_encoder.load_state_dict(best_state['movies_encoder'])
    afin.eval(); users_encoder.eval(); movies_encoder.eval()

    preds_all, targets_all = [], []
    with torch.no_grad():
        for uid, mid, u_feat, m_feat, y in test_loader:
            uid, mid = uid.to(device), mid.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)
            u_emb, m_emb = embed(uid, mid, trainval_matrix_dev)
            y_hat = afin(u_emb, m_emb, u_feat, m_feat)
            preds_all.append(y_hat.cpu())
            targets_all.append(y)

    test_targets_np = torch.cat(targets_all).numpy()
    test_preds_np   = torch.cat(preds_all).numpy()
    test_rmse = root_mean_squared_error(test_targets_np, test_preds_np)
    test_mae  = mean_absolute_error(test_targets_np, test_preds_np)
    print(f'\nTest RMSE (fine-tuned embeddings): {test_rmse:.4f}')
    print(f'Test MAE  (fine-tuned embeddings): {test_mae:.4f}')
    print('Note: model selected on best validation RMSE (early stopping); '
          'MAE is reported on that same checkpoint, not separately optimised.')

    return afin, users_encoder, movies_encoder, history, test_rmse, test_mae


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    from data_ml1m import load_dataset
    from settings import MOVIE_LENS_1M_DATASET_PATH

    os.makedirs('1mdo5best/afinv2_finetune_ae', exist_ok=True)
    sys.stdout = Tee('1mdo5best/afinv2_finetune_ae/afinv2_finetune_ae_log.txt')
    print('Logging to afinv2_finetune_ae_log.txt')

    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    # NOTE: interaction_dim / n_attn_heads / n_attn_layers below are set to
    # match the AFIN-v2 grid search space, but I don't have your actual
    # winning combination on hand -- check afinv2_grid_search_results.csv
    # (sorted by val_rmse, top row) and set these three to match exactly,
    # so the fine-tuned run starts from the same architecture as your
    # reported 0.8637 frozen-embedding AFIN-v2 result.
    afin, users_encoder, movies_encoder, history, test_rmse, test_mae = train(
        train_df, val_df, test_df,
        train_rating_matrix, val_rating_matrix,
        users_features, movies_features,
        users_encoder_ckpt  = '1mdo5best/users_encoder_state_128.pt',
        movies_encoder_ckpt = '1mdo5best/movies_encoder_state_128.pt',
        embedding_dim     = 128,
        interaction_dim   = 256,   # <-- confirm against grid search results
        n_attn_heads      = 8,     # <-- confirm against grid search results
        n_attn_layers     = 1,     # <-- confirm against grid search results
        use_context_token = True,
        hidden_dim        = 128,
        n_hidden          = 5,
        dropout            = 0.2,
        afin_lr         = 3e-4,    # <-- confirm against grid search results
        encoder_lr_mult = 0.1,
        weight_decay    = 1e-1,
        epochs          = 200,
        batch_size      = 16384,
        patience        = 20,
    )

    torch.save(afin.state_dict(),
               '1mdo5best/afinv2_finetune_ae/afinv2_finetuned_best.pt')
    torch.save(users_encoder.state_dict(),
               '1mdo5best/afinv2_finetune_ae/users_encoder_finetuned_best.pt')
    torch.save(movies_encoder.state_dict(),
               '1mdo5best/afinv2_finetune_ae/movies_encoder_finetuned_best.pt')

    print('\n' + '=' * 60)
    print('FINE-TUNED AFIN-V2 COMPLETE')
    print(f'Test RMSE: {test_rmse:.4f}')
    print(f'Test MAE:  {test_mae:.4f}')
    print('Compare against:')
    print('  frozen-embedding AFIN-v2: 0.8637 (RMSE)')
    print('  frozen-embedding AFIN:    0.8571 (RMSE)')
    print('  fine-tuned AFIN:          0.8505 (RMSE)')
    print('=' * 60)