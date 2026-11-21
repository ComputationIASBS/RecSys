#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AFIN-v2: Cross-Attention Factorization-style Interaction Network.

Extends AFIN (branch-level gating) with genuine cross-branch attention.

In AFIN, a small gate looks at the raw (u_emb, m_emb, u_feat, m_feat)
context and produces one softmax weight per branch — but the branches
never interact with each other. Branch 1 (collaborative) and Branch 2
(feature affinity) are computed completely independently, then just
summed with a scalar weight each.

AFIN-v2 replaces that independent gating with a standard multi-head
self-attention block over the four branch tokens (optionally plus a
fifth "global context" token). This means:

  - Branch 1 (collaborative) can be *modulated* by what Branch 2
    (feature affinity) is saying about the same (user, movie) pair,
    and vice versa — not just independently reweighted.
  - The attention matrix is now (B, heads, N, N) instead of (B, N):
    for each sample we get a full branch-to-branch attention map,
    which is a richer object for the interpretability analysis in
    the paper (e.g. "for cold-start users, does the feature-affinity
    branch attend strongly to the collaborative branch, effectively
    borrowing its signal?").
  - After cross-attention, branches are pooled (mean, or a learned
    gate identical to AFIN's) into a single vector for the final MLP,
    so AFIN-v2 is a drop-in upgrade of AFIN's forward interface.

Branches (unchanged from FIN / AFIN):
  1. Collaborative signal:  user_emb  x movie_emb
  2. Feature affinity:      user_feat x movie_feat
  3. Cross-signal (u->m):   user_emb  x movie_feat  (projected)
  4. Cross-signal (m->u):   movie_emb x user_feat   (projected)
"""

import sys
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import root_mean_squared_error, mean_absolute_error
import numpy as np


# ---------------------------------------------------------------------------
# Dataset  (unchanged from FIN / AFIN)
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


class BranchCrossAttention(nn.Module):
    """
    Multi-head self-attention across the N interaction branches (+ an
    optional global context token), followed by a small feed-forward
    block. Standard pre-norm Transformer encoder layer, but applied to
    a sequence of length N (+1), not to tokens/words.

    Shapes:
        tokens  : (B, N, D)     the N branch vectors (D = interaction_dim)
        context : (B, D)        optional global context, prepended as a
                                 (N+1)-th token so branches can also attend
                                 to "who is this user/movie pair" directly
        output  : (B, N, D)     attended branch tokens (context token dropped)
        attn    : (B, heads, S, S)  raw attention weights, S = N (+1)
    """
    def __init__(self, dim, n_heads=4, dropout=0.1, use_context_token=True):
        super().__init__()
        self.use_context_token = use_context_token
        self.mha = nn.MultiheadAttention(
            embed_dim=dim, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, context=None):
        n_branches = tokens.size(1)
        if self.use_context_token and context is not None:
            seq = torch.cat([context.unsqueeze(1), tokens], dim=1)  # (B, N+1, D)
        else:
            seq = tokens

        normed = self.norm1(seq)
        attn_out, attn_weights = self.mha(
            normed, normed, normed, need_weights=True, average_attn_weights=False
        )
        seq = seq + self.dropout(attn_out)
        seq = seq + self.ff(self.norm2(seq))

        if self.use_context_token and context is not None:
            branch_tokens = seq[:, 1:, :]          # drop the context token
        else:
            branch_tokens = seq

        return branch_tokens, attn_weights  # (B, N, D), (B, heads, S, S)


class BranchPooling(nn.Module):
    """
    Learned weighted pooling over the (now cross-attended) branch tokens,
    mirroring AFIN's original gate — but now the tokens it pools already
    carry information from every other branch, so the pooling weights and
    the branch content are not independent stories.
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
        out = (weights.unsqueeze(-1) * branches).sum(dim=1)
        return out, weights


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class AFIN_V2(nn.Module):
    """
    Parameters
    ----------
    user_emb_dim     : dimension of user autoencoder embeddings
    movie_emb_dim    : dimension of movie autoencoder embeddings
    user_feat_dim    : dimension of hand-crafted user features
    movie_feat_dim   : dimension of hand-crafted movie features
    interaction_dim  : shared projection dim for all four branches (must be
                        divisible by n_attn_heads)
    n_attn_heads     : number of heads in the branch cross-attention
    n_attn_layers    : number of stacked cross-attention layers
    hidden_dim       : width of the final MLP
    n_hidden         : number of residual blocks in the final MLP
    dropout          : dropout rate
    use_context_token : if True, a 5th "global context" token (raw inputs,
                        projected) is included in the attention sequence so
                        branches can attend directly to user/movie identity,
                        not only to each other.
    """
    def __init__(
        self,
        user_emb_dim:    int,
        movie_emb_dim:   int,
        user_feat_dim:   int,
        movie_feat_dim:  int,
        interaction_dim: int   = 64,
        n_attn_heads:    int   = 4,
        n_attn_layers:   int   = 1,
        hidden_dim:      int   = 128,
        n_hidden:        int   = 2,
        dropout:         float = 0.3,
        use_context_token: bool = True,
    ):
        super().__init__()

        if interaction_dim % n_attn_heads != 0:
            raise ValueError(
                f'interaction_dim ({interaction_dim}) must be divisible by '
                f'n_attn_heads ({n_attn_heads})'
            )

        # --- Branch projections (identical to AFIN) -----------------------

        collab_dim = min(user_emb_dim, movie_emb_dim)
        self.u_emb_proj = nn.Linear(user_emb_dim,  collab_dim)
        self.m_emb_proj = nn.Linear(movie_emb_dim, collab_dim)
        self.collab_summariser = nn.Sequential(
            nn.Linear(collab_dim, interaction_dim), nn.GELU()
        )

        feat_dim = min(user_feat_dim, movie_feat_dim)
        self.u_feat_proj = nn.Linear(user_feat_dim,  feat_dim)
        self.m_feat_proj = nn.Linear(movie_feat_dim, feat_dim)
        self.feat_summariser = nn.Sequential(
            nn.Linear(feat_dim, interaction_dim), nn.GELU()
        )

        self.cross_um_u = nn.Linear(user_emb_dim,  interaction_dim)
        self.cross_um_m = nn.Linear(movie_feat_dim, interaction_dim)

        self.cross_mu_m = nn.Linear(movie_emb_dim, interaction_dim)
        self.cross_mu_u = nn.Linear(user_feat_dim,  interaction_dim)

        # --- Context projection (shared by attention token + pooling gate)
        raw_context_dim = user_emb_dim + movie_emb_dim + user_feat_dim + movie_feat_dim
        self.context_proj = nn.Sequential(
            nn.Linear(raw_context_dim, interaction_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # --- Cross-branch attention stack ---------------------------------
        self.use_context_token = use_context_token
        self.attn_layers = nn.ModuleList([
            BranchCrossAttention(
                dim=interaction_dim,
                n_heads=n_attn_heads,
                dropout=dropout,
                use_context_token=use_context_token,
            )
            for _ in range(n_attn_layers)
        ])

        # --- Final pooling over attended branches --------------------------
        self.pooling = BranchPooling(
            context_dim=interaction_dim,
            interaction_dim=interaction_dim,
            n_branches=4,
            dropout=dropout,
        )

        # --- Final MLP ------------------------------------------------------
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
        # --- Four branches (identical computation to AFIN) ----------------
        branch1 = self.collab_summariser(
            self.u_emb_proj(u_emb) * self.m_emb_proj(m_emb)
        )
        branch2 = self.feat_summariser(
            self.u_feat_proj(u_feat) * self.m_feat_proj(m_feat)
        )
        branch3 = self.cross_um_u(u_emb)  * self.cross_um_m(m_feat)
        branch4 = self.cross_mu_m(m_emb)  * self.cross_mu_u(u_feat)

        branches = torch.stack([branch1, branch2, branch3, branch4], dim=1)  # (B, 4, D)

        context = self.context_proj(
            torch.cat([u_emb, m_emb, u_feat, m_feat], dim=1)
        )  # (B, D)

        # --- Cross-branch attention ----------------------------------------
        attn_maps = []
        for layer in self.attn_layers:
            branches, attn_w = layer(
                branches, context if self.use_context_token else None
            )
            attn_maps.append(attn_w)  # (B, heads, S, S)

        # --- Pool attended branches into one vector -------------------------
        combined, pool_weights = self.pooling(context, branches)

        # --- Predict ----------------------------------------------------------
        rating = self.mlp(combined).squeeze(1)

        if return_weights:
            # attn_maps: list of (B, heads, S, S) per layer, for interpretability
            # pool_weights: (B, 4) final branch importance, same shape as AFIN's
            return rating, {'cross_attn': attn_maps, 'pool_weights': pool_weights}
        return rating


# ---------------------------------------------------------------------------
# Attention diagnostics
# ---------------------------------------------------------------------------

def attention_diagnostics(model, loader, device, max_batches=20):
    """
    Checks whether the cross-branch attention is actually doing anything,
    or collapsing to a degenerate (near-identity / near-uniform) pattern.

    For each attention layer, reports (averaged over heads and samples):
      - mean diagonal mass    : how much each token attends to itself.
                                 ~1/S would mean "no self-preference";
                                 close to 1.0 means near-identity (i.e.
                                 branches are effectively ignoring each
                                 other -> attention is a no-op).
      - mean off-diagonal mass: 1 - diagonal mass. Low values mean
                                 branches barely look at each other.
      - mean entropy          : entropy of each attention row, normalised
                                 to [0, 1] by dividing by log(S). Values
                                 near 1.0 mean attention is close to
                                 uniform (also close to a no-op, just a
                                 different failure mode than identity
                                 collapse). Values well below 1.0 and
                                 below the "near-identity" regime mean
                                 attention is doing selective, informative
                                 routing between branches.

    Also reports the entropy / spread of the final pooling weights
    (equivalent to AFIN's original gate) for a like-for-like comparison
    against AFIN's branch-importance analysis.
    """
    model.eval()
    n_layers = len(model.attn_layers)
    diag_mass   = [[] for _ in range(n_layers)]
    entropy     = [[] for _ in range(n_layers)]
    pool_w_all  = []

    with torch.no_grad():
        for i, (u_emb, m_emb, u_feat, m_feat, y) in enumerate(loader):
            if i >= max_batches:
                break
            u_emb, m_emb   = u_emb.to(device),  m_emb.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)

            _, weights = model(u_emb, m_emb, u_feat, m_feat, return_weights=True)
            pool_w_all.append(weights['pool_weights'].cpu())

            for l, attn in enumerate(weights['cross_attn']):
                # attn: (B, heads, S, S)
                B, H, S, _ = attn.shape
                attn_avg_heads = attn.mean(dim=1)  # (B, S, S)

                diag = torch.diagonal(attn_avg_heads, dim1=-2, dim2=-1)  # (B, S)
                diag_mass[l].append(diag.mean().item())

                eps = 1e-12
                ent = -(attn_avg_heads * (attn_avg_heads + eps).log()).sum(dim=-1)  # (B, S)
                ent_norm = ent / np.log(S)
                entropy[l].append(ent_norm.mean().item())

    pool_w_all = torch.cat(pool_w_all, dim=0)  # (N, 4)
    pool_entropy = -(pool_w_all * (pool_w_all + 1e-12).log()).sum(dim=-1) / np.log(4)

    print('\n' + '=' * 60)
    print('ATTENTION DIAGNOSTICS')
    print('=' * 60)
    for l in range(n_layers):
        d = float(np.mean(diag_mass[l]))
        e = float(np.mean(entropy[l]))
        print(f'Layer {l}: mean diagonal mass = {d:.3f}   '
              f'mean normalised entropy = {e:.3f}')
        if d > 0.7:
            print('   -> WARNING: attention is close to identity '
                  '(branches mostly ignoring each other).')
        if e > 0.9:
            print('   -> WARNING: attention is close to uniform '
                  '(no selective routing between branches).')
        if d <= 0.7 and e <= 0.9:
            print('   -> attention looks non-degenerate (selective routing).')

    print(f'\nFinal pooling weights: mean normalised entropy = '
          f'{pool_entropy.mean().item():.3f} (1.0 = uniform over 4 branches, '
          f'0.0 = always picks one branch)')
    print(f'Pooling weight std across branches (per sample, averaged): '
          f'{pool_w_all.std(dim=1).mean().item():.4f}')
    print('=' * 60 + '\n')

    return {
        'diag_mass':    [float(np.mean(d)) for d in diag_mass],
        'entropy':      [float(np.mean(e)) for e in entropy],
        'pool_entropy': pool_entropy.mean().item(),
        'pool_std':     pool_w_all.std(dim=1).mean().item(),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    train_df, val_df, test_df,
    users_embeddings, movies_embeddings,
    users_features, movies_features,
    interaction_dim   = 256,
    n_attn_heads      = 8,
    n_attn_layers     = 1,
    hidden_dim        = 128,
    n_hidden          = 5,
    dropout           = 0.2,
    use_context_token = True,
    lr                = 3e-4,
    weight_decay      = 1e-1,
    epochs            = 200,
    batch_size        = 16384,
    patience          = 20,
    device            = None,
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

    model = AFIN_V2(
        user_emb_dim      = users_embeddings.shape[1],
        movie_emb_dim     = movies_embeddings.shape[1],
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

    # --- test --------------------------------------------------------------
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

    sys.stdout = Tee('1mdo5best/afinv2/afinv2_grid_search_log.txt')
    print('Logging to afinv2_grid_search_log.txt')

    users_embeddings_file  = '1mdo5best/attae/users_embeddings_attention_autoencoder_128.pt'
    movies_embeddings_file = '1mdo5best/attae/movies_embeddings_attention_autoencoder_128.pt'

    users_embeddings  = torch.load(users_embeddings_file,  weights_only=True).cpu()
    movies_embeddings = torch.load(movies_embeddings_file, weights_only=True).cpu()

    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    # NOTE: interaction_dim must be divisible by n_attn_heads.
    param_grid = {
        'interaction_dim':   [256],
        'n_attn_heads':      [8],
        'n_attn_layers':     [1],
        'hidden_dim':        [128],
        'n_hidden':          [5],
        'dropout':           [0.2],
        'use_context_token': [True],
        'lr':                [3e-4],
        'weight_decay':      [1e-1],
    }

    FIXED = dict(epochs=200, batch_size=16384, patience=20)
    best_val_rmse  = float('inf')
    best_test_rmse = None
    best_test_mae  = None
    best_params    = {}
    best_model     = None
    all_results    = []

    # filter out invalid (interaction_dim, n_attn_heads) combos up front
    param_list = [
        p for p in ParameterGrid(param_grid)
        if p['interaction_dim'] % p['n_attn_heads'] == 0
    ]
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
                best_val_rmse  = run_val_rmse
                best_test_rmse = test_rmse
                best_test_mae  = test_mae
                best_params    = params
                best_model     = model
                torch.save(model.state_dict(), '1mdo5best/afinv2/afinv2_best.pt')
                print('  * best weights saved.')
        except Exception as e:
            print(f'  ! run failed: {e}')
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    progress_bar.close()

    print('\n' + '=' * 60)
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
    results_df.to_csv('1mdo5best/afinv2/afinv2_grid_search_results.csv', index=False)
    print('\nResults saved to afinv2_grid_search_results.csv')