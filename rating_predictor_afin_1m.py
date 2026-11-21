#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Attentive Factorization-style Interaction Network (AFIN) for rating prediction.

Extends FIN with a branch-level attention mechanism. Instead of concatenating
the four interaction branches equally, a small attention head computes a
per-sample softmax weight over all four branches, then takes a weighted sum.

This means the model learns — per (user, movie) pair — which signal matters:
  - A user with many ratings  → collaborative branch gets higher weight
  - A user with rich demographics → feature-affinity branch gets higher weight
  - etc.

The attention weights are also returned so they can be analysed / visualised
in the paper to demonstrate interpretability.

Branches:
  1. Collaborative signal:  user_emb  ⊙ movie_emb
  2. Feature affinity:      user_feat ⊙ movie_feat
  3. Cross-signal (u→m):   user_emb  ⊙ movie_feat  (projected)
  4. Cross-signal (m→u):   movie_emb ⊙ user_feat   (projected)
"""

import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
import numpy as np


# ---------------------------------------------------------------------------
# Dataset  (unchanged from FIN)
# ---------------------------------------------------------------------------

class InteractionDataset(Dataset):
    def __init__(self, df, users_embeddings, movies_embeddings,
                 users_features, movies_features):
        self.user_ids  = torch.tensor(df['user_id'].values,  dtype=torch.long)
        self.movie_ids = torch.tensor(df['movie_id'].values, dtype=torch.long)
        self.ratings   = torch.tensor(df['rating'].values,   dtype=torch.float32)

        self.u_emb  = users_embeddings.float()
        self.m_emb  = movies_embeddings.float()
        self.u_feat = users_features.float()
        self.m_feat = movies_features.float()

    def __len__(self):
        return len(self.ratings)

    def __getitem__(self, idx):
        uid = self.user_ids[idx]
        mid = self.movie_ids[idx]
        return (
            self.u_emb[uid],
            self.m_emb[mid],
            self.u_feat[uid],
            self.m_feat[mid],
            self.ratings[idx],
        )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class BranchAttention(nn.Module):
    """
    Computes a softmax weight over N branches conditioned on a context vector.

    The context is the concatenation of the raw inputs (u_emb, m_emb,
    u_feat, m_feat), projected down to `context_dim`. This lets the gate
    depend on the actual user/movie identity, not just the branch outputs.

    Shape:
        context  : (B, context_dim)
        branches : (B, N, interaction_dim)   N = 4
        output   : (B, interaction_dim)      weighted sum across branches
        weights  : (B, N)                    for analysis / visualisation
    """
    def __init__(self, context_dim, interaction_dim, n_branches=4, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(context_dim, n_branches * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(n_branches * 2, n_branches),
        )

    def forward(self, context, branches):
        # branches: (B, N, D)
        weights = torch.softmax(self.gate(context), dim=-1)   # (B, N)
        # weighted sum: (B, N, 1) * (B, N, D) → sum over N → (B, D)
        out = (weights.unsqueeze(-1) * branches).sum(dim=1)
        return out, weights


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class AttentiveFactorizationInteractionNetwork(nn.Module):
    """
    Parameters
    ----------
    user_emb_dim    : dimension of user autoencoder embeddings
    movie_emb_dim   : dimension of movie autoencoder embeddings
    user_feat_dim   : dimension of hand-crafted user features
    movie_feat_dim  : dimension of hand-crafted movie features
    interaction_dim : shared projection dim for all four branches
    hidden_dim      : width of the final MLP
    n_hidden        : number of residual blocks in the final MLP
    dropout         : dropout rate
    """
    def __init__(
        self,
        user_emb_dim:   int,
        movie_emb_dim:  int,
        user_feat_dim:  int,
        movie_feat_dim: int,
        interaction_dim: int   = 64,
        hidden_dim:      int   = 128,
        n_hidden:        int   = 2,
        dropout:         float = 0.3,
    ):
        super().__init__()

        # --- Branch projections ------------------------------------------

        # Branch 1 — collaborative
        collab_dim = min(user_emb_dim, movie_emb_dim)
        self.u_emb_proj = nn.Linear(user_emb_dim,  collab_dim)
        self.m_emb_proj = nn.Linear(movie_emb_dim, collab_dim)
        self.collab_summariser = nn.Sequential(
            nn.Linear(collab_dim, interaction_dim), nn.GELU()
        )

        # Branch 2 — feature affinity
        feat_dim = min(user_feat_dim, movie_feat_dim)
        self.u_feat_proj = nn.Linear(user_feat_dim,  feat_dim)
        self.m_feat_proj = nn.Linear(movie_feat_dim, feat_dim)
        self.feat_summariser = nn.Sequential(
            nn.Linear(feat_dim, interaction_dim), nn.GELU()
        )

        # Branch 3 — cross: user_emb × movie_feat
        self.cross_um_u = nn.Linear(user_emb_dim,  interaction_dim)
        self.cross_um_m = nn.Linear(movie_feat_dim, interaction_dim)

        # Branch 4 — cross: movie_emb × user_feat
        self.cross_mu_m = nn.Linear(movie_emb_dim, interaction_dim)
        self.cross_mu_u = nn.Linear(user_feat_dim,  interaction_dim)

        # --- Attention gate ----------------------------------------------
        # Context = raw inputs concatenated, projected to a compact vector
        raw_context_dim = user_emb_dim + movie_emb_dim + user_feat_dim + movie_feat_dim
        context_dim = interaction_dim  # project down before gate
        self.context_proj = nn.Sequential(
            nn.Linear(raw_context_dim, context_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attention = BranchAttention(
            context_dim     = context_dim,
            interaction_dim = interaction_dim,
            n_branches      = 4,
            dropout         = dropout,
        )

        # --- Final MLP ---------------------------------------------------
        # Input is the attention-weighted sum of 4 branches → interaction_dim
        layers = [
            nn.Linear(interaction_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ]
        for _ in range(n_hidden):
            layers.append(ResidualBlock(hidden_dim, dropout))
        layers.append(nn.Linear(hidden_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, u_emb, m_emb, u_feat, m_feat, return_weights=False):
        # --- Four branches -----------------------------------------------
        branch1 = self.collab_summariser(
            self.u_emb_proj(u_emb) * self.m_emb_proj(m_emb)
        )
        branch2 = self.feat_summariser(
            self.u_feat_proj(u_feat) * self.m_feat_proj(m_feat)
        )
        branch3 = self.cross_um_u(u_emb)  * self.cross_um_m(m_feat)
        branch4 = self.cross_mu_m(m_emb)  * self.cross_mu_u(u_feat)

        # Stack: (B, 4, interaction_dim)
        branches = torch.stack([branch1, branch2, branch3, branch4], dim=1)

        # --- Attention ---------------------------------------------------
        context = self.context_proj(
            torch.cat([u_emb, m_emb, u_feat, m_feat], dim=1)
        )
        combined, weights = self.attention(context, branches)  # (B, D), (B, 4)

        # --- Predict -----------------------------------------------------
        rating = self.mlp(combined).squeeze(1)

        if return_weights:
            return rating, weights
        return rating


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    train_df, val_df, test_df,
    users_embeddings, movies_embeddings,
    users_features, movies_features,
    interaction_dim = 64,
    hidden_dim      = 128,
    n_hidden        = 2,
    dropout         = 0.3,
    lr              = 1e-3,
    weight_decay    = 1e-4,
    epochs          = 200,
    batch_size      = 8192,
    patience        = 15,
    device          = None,
):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    train_ds = InteractionDataset(train_df, users_embeddings, movies_embeddings,
                                  users_features, movies_features)
    val_ds   = InteractionDataset(val_df,   users_embeddings, movies_embeddings,
                                  users_features, movies_features)
    test_ds  = InteractionDataset(test_df,  users_embeddings, movies_embeddings,
                                  users_features, movies_features)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    model = AttentiveFactorizationInteractionNetwork(
        user_emb_dim    = users_embeddings.shape[1],
        movie_emb_dim   = movies_embeddings.shape[1],
        user_feat_dim   = users_features.shape[1],
        movie_feat_dim  = movies_features.shape[1],
        interaction_dim = interaction_dim,
        hidden_dim      = hidden_dim,
        n_hidden        = n_hidden,
        dropout         = dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn   = nn.MSELoss()

    best_val_rmse = float('inf')
    best_state    = None
    patience_ctr  = 0
    history       = {'train_rmse': [], 'val_rmse': []}

    for epoch in range(1, epochs + 1):
        # --- train -------------------------------------------------------
        model.train()
        preds_all, targets_all = [], []
        for u_emb, m_emb, u_feat, m_feat, y in train_loader:
            u_emb, m_emb   = u_emb.to(device),  m_emb.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)
            y              = y.to(device)

            optimizer.zero_grad()
            y_hat = model(u_emb, m_emb, u_feat, m_feat)
            loss  = loss_fn(y_hat, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            preds_all.append(y_hat.detach().cpu())
            targets_all.append(y.cpu())

        scheduler.step()
        train_rmse = root_mean_squared_error(
            torch.cat(targets_all).numpy(),
            torch.cat(preds_all).numpy()
        )

        # --- validate ----------------------------------------------------
        model.eval()
        preds_all, targets_all = [], []
        with torch.no_grad():
            for u_emb, m_emb, u_feat, m_feat, y in val_loader:
                u_emb, m_emb   = u_emb.to(device),  m_emb.to(device)
                u_feat, m_feat = u_feat.to(device), m_feat.to(device)
                y_hat = model(u_emb, m_emb, u_feat, m_feat)
                preds_all.append(y_hat.cpu())
                targets_all.append(y)

        val_rmse = root_mean_squared_error(
            torch.cat(targets_all).numpy(),
            torch.cat(preds_all).numpy()
        )

        history['train_rmse'].append(train_rmse)
        history['val_rmse'].append(val_rmse)
        print(f'[{epoch:3d}/{epochs}] train_rmse={train_rmse:.4f}  '
              f'val_rmse={val_rmse:.4f}  best={best_val_rmse:.4f}')

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f'Early stopping at epoch {epoch}.')
                break

    # --- test ------------------------------------------------------------
    model.load_state_dict(best_state)
    model.eval()
    preds_all, targets_all = [], []
    with torch.no_grad():
        for u_emb, m_emb, u_feat, m_feat, y in test_loader:
            u_emb, m_emb   = u_emb.to(device),  m_emb.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)
            y_hat = model(u_emb, m_emb, u_feat, m_feat)
            preds_all.append(y_hat.cpu())
            targets_all.append(y)

    test_targets_np = torch.cat(targets_all).numpy()
    test_preds_np   = torch.cat(preds_all).numpy()
    test_rmse = root_mean_squared_error(test_targets_np, test_preds_np)
    test_mae  = mean_absolute_error(test_targets_np, test_preds_np)
    print(f'\nTest RMSE: {test_rmse:.4f}')
    print(f'Test MAE:  {test_mae:.4f}')
    print('Note: model selected on best validation RMSE (early stopping); '
          'MAE is reported on that same checkpoint, not separately optimised.')

    return model, history, test_rmse, test_mae


# ---------------------------------------------------------------------------
# Tee  (mirrors print output to log file)
# ---------------------------------------------------------------------------

class Tee:
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log      = open(log_path, 'w', buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import pandas as pd
    from sklearn.model_selection import ParameterGrid
    from tqdm import tqdm
    import gc
    from data_ml1m import load_dataset
    from settings import MOVIE_LENS_1M_DATASET_PATH

    sys.stdout = Tee('1mdo5best/afin/afin_grid_search_log.txt')
    print('Logging to afin_grid_search_log.txt')

    users_embeddings_file  = '1mdo5best/attae/users_embeddings_attention_autoencoder_128.pt'
    movies_embeddings_file = '1mdo5best/attae/movies_embeddings_attention_autoencoder_128.pt'

    users_embeddings  = torch.load(users_embeddings_file,  weights_only=True).cpu()
    movies_embeddings = torch.load(movies_embeddings_file, weights_only=True).cpu()

    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    param_grid = {
        'interaction_dim': [1536],
        'hidden_dim':      [128],
        'n_hidden':        [5],
        'dropout':         [0.2],
        'lr':              [3e-4],
        'weight_decay':    [1e-1],
    }
    
    FIXED = dict(epochs=200, batch_size=16384, patience=20)
    best_val_rmse = float('inf')
    best_test_rmse = None
    best_test_mae  = None
    best_params   = {}
    best_model    = None
    all_results   = []
    param_list   = list(ParameterGrid(param_grid))
    progress_bar = tqdm(total=len(param_list))
    for params in param_list:
        progress_bar.update(1)
        print(f'\nTrying: {params}')
        try:
            model, history, test_rmse, test_mae = train(
                train_df, val_df, test_df,
                users_embeddings, movies_embeddings,
                users_features, movies_features,
                **params,
                **FIXED,
            )
            run_val_rmse = min(history['val_rmse'])
            all_results.append({**params, 'val_rmse': run_val_rmse, 'test_rmse': test_rmse, 'test_mae': test_mae})
            print(f'  -> best val RMSE this run:  {run_val_rmse:.4f}')
            print(f'  -> test RMSE this run:      {test_rmse:.4f}')
            print(f'  -> test MAE this run:       {test_mae:.4f}')
            print(f'  -> overall best val so far: {best_val_rmse:.4f}')
            if run_val_rmse < best_val_rmse:
                best_val_rmse = run_val_rmse
                best_test_rmse = test_rmse
                best_test_mae  = test_mae
                best_params   = params
                best_model    = model
                torch.save(model.state_dict(), '1mdo5best/afin/afin_best.pt')
                print('  * best weights saved.')
        except Exception as e:
            print(f'  ! run failed: {e}')
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    progress_bar.close()
    print('\n' + '='*60)
    print('GRID SEARCH COMPLETE')
    print(f'Best val RMSE  : {best_val_rmse:.4f}')
    print(f'Best test RMSE : {best_test_rmse:.4f}')
    print(f'Best test MAE  : {best_test_mae:.4f}')
    print('Best params    :')
    for k, v in best_params.items():
        print(f'  {k}: {v}')
    results_df = pd.DataFrame(all_results).sort_values('val_rmse')
    print('\nAll runs (sorted by val RMSE):')
    print(results_df.to_string(index=False))
    results_df.to_csv('1mdo5best/afin/afin_grid_search_results.csv', index=False)
    print('\nResults saved to afin_grid_search_results.csv')