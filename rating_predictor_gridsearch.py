#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Factorization-style Interaction Network (FIN) for rating prediction.

Replaces XGBoost with a neural model that explicitly decomposes
user-movie interactions into four complementary signal types:
  1. Collaborative signal:     user_emb ⊙ movie_emb
  2. Feature affinity:         user_feat ⊙ movie_feat
  3. Cross-signal (u→m):       user_emb ⊙ movie_feat  (projected to same dim)
  4. Cross-signal (m→u):       movie_emb ⊙ user_feat  (projected to same dim)

Each branch is independently summarised, then all four are concatenated
and passed through a small residual MLP to produce the rating prediction.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import root_mean_squared_error


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class InteractionDataset(Dataset):
    def __init__(self, df, users_embeddings, movies_embeddings,
                 users_features, movies_features):
        self.user_ids   = torch.tensor(df['user_id'].values,  dtype=torch.long)
        self.movie_ids  = torch.tensor(df['movie_id'].values, dtype=torch.long)
        self.ratings    = torch.tensor(df['rating'].values,   dtype=torch.float32)

        # store as float tensors (embeddings already are; features may not be)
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
# Model
# ---------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """One hidden layer with a residual skip, BN, and dropout."""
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


class FactorizationInteractionNetwork(nn.Module):
    """
    Parameters
    ----------
    user_emb_dim  : dimension of user autoencoder embeddings
    movie_emb_dim : dimension of movie autoencoder embeddings
    user_feat_dim : dimension of hand-crafted user features
    movie_feat_dim: dimension of hand-crafted movie features
    interaction_dim: projected dimension for cross-signals and branch summaries
    hidden_dim    : width of the final MLP
    n_hidden      : number of residual blocks in the final MLP
    dropout       : dropout rate
    """
    def __init__(
        self,
        user_emb_dim:   int,
        movie_emb_dim:  int,
        user_feat_dim:  int,
        movie_feat_dim: int,
        interaction_dim: int = 64,
        hidden_dim:     int = 128,
        n_hidden:       int = 2,
        dropout:        float = 0.3,
    ):
        super().__init__()

        # --- Branch projections ------------------------------------------
        # Collaborative branch: user_emb and movie_emb must share a dim
        collab_dim = min(user_emb_dim, movie_emb_dim)
        self.u_emb_proj = nn.Linear(user_emb_dim,  collab_dim)
        self.m_emb_proj = nn.Linear(movie_emb_dim, collab_dim)

        # Feature branch: user_feat and movie_feat must share a dim
        feat_dim = min(user_feat_dim, movie_feat_dim)
        self.u_feat_proj = nn.Linear(user_feat_dim,  feat_dim)
        self.m_feat_proj = nn.Linear(movie_feat_dim, feat_dim)

        # Cross-signal projections to interaction_dim
        self.cross_um_u = nn.Linear(user_emb_dim,   interaction_dim)
        self.cross_um_m = nn.Linear(movie_feat_dim,  interaction_dim)
        self.cross_mu_m = nn.Linear(movie_emb_dim,  interaction_dim)
        self.cross_mu_u = nn.Linear(user_feat_dim,   interaction_dim)

        # --- Branch summarisers ------------------------------------------
        self.collab_summariser = nn.Sequential(
            nn.Linear(collab_dim, interaction_dim),
            nn.GELU(),
        )
        self.feat_summariser = nn.Sequential(
            nn.Linear(feat_dim, interaction_dim),
            nn.GELU(),
        )

        # --- Final MLP ---------------------------------------------------
        # 4 branches, each of size interaction_dim
        mlp_input_dim = interaction_dim * 4

        layers = [
            nn.Linear(mlp_input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        ]
        for _ in range(n_hidden):
            layers.append(ResidualBlock(hidden_dim, dropout))
        layers.append(nn.Linear(hidden_dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, u_emb, m_emb, u_feat, m_feat):
        # Branch 1 — collaborative (embedding × embedding)
        u_e = self.u_emb_proj(u_emb)
        m_e = self.m_emb_proj(m_emb)
        collab = self.collab_summariser(u_e * m_e)

        # Branch 2 — feature affinity (feature × feature)
        u_f = self.u_feat_proj(u_feat)
        m_f = self.m_feat_proj(m_feat)
        feat_aff = self.feat_summariser(u_f * m_f)

        # Branch 3 — cross signal: user embedding × movie features
        cross_um = self.cross_um_u(u_emb) * self.cross_um_m(m_feat)

        # Branch 4 — cross signal: movie embedding × user features
        cross_mu = self.cross_mu_m(m_emb) * self.cross_mu_u(u_feat)

        # Concatenate all branches and predict
        combined = torch.cat([collab, feat_aff, cross_um, cross_mu], dim=1)
        return self.mlp(combined).squeeze(1)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    train_df, val_df, test_df,
    users_embeddings, movies_embeddings,
    users_features, movies_features,
    interaction_dim=64,
    hidden_dim=128,
    n_hidden=2,
    dropout=0.3,
    lr=1e-3,
    weight_decay=1e-4,
    epochs=100,
    batch_size=4096,
    patience=10,
    device=None,
):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Datasets & loaders
    train_ds = InteractionDataset(train_df, users_embeddings, movies_embeddings,
                                  users_features, movies_features)
    val_ds   = InteractionDataset(val_df,   users_embeddings, movies_embeddings,
                                  users_features, movies_features)
    test_ds  = InteractionDataset(test_df,  users_embeddings, movies_embeddings,
                                  users_features, movies_features)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Model
    model = FactorizationInteractionNetwork(
        user_emb_dim   = users_embeddings.shape[1],
        movie_emb_dim  = movies_embeddings.shape[1],
        user_feat_dim  = users_features.shape[1],
        movie_feat_dim = movies_features.shape[1],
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
    history = {'train_rmse': [], 'val_rmse': []}

    for epoch in range(1, epochs + 1):
        # --- train ---
        model.train()
        preds_all, targets_all = [], []
        for u_emb, m_emb, u_feat, m_feat, y in train_loader:
            u_emb, m_emb = u_emb.to(device), m_emb.to(device)
            u_feat, m_feat, y = u_feat.to(device), m_feat.to(device), y.to(device)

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

        # --- validate ---
        model.eval()
        preds_all, targets_all = [], []
        with torch.no_grad():
            for u_emb, m_emb, u_feat, m_feat, y in val_loader:
                u_emb, m_emb = u_emb.to(device), m_emb.to(device)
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

        print(f'[{epoch:3d}/{epochs}] train_rmse={train_rmse:.4f}  val_rmse={val_rmse:.4f}  best={best_val_rmse:.4f}')

        # early stopping
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_state    = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr  = 0
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f'Early stopping at epoch {epoch}.')
                break

    # --- test ---
    model.load_state_dict(best_state)
    model.eval()
    preds_all, targets_all = [], []
    with torch.no_grad():
        for u_emb, m_emb, u_feat, m_feat, y in test_loader:
            u_emb, m_emb = u_emb.to(device), m_emb.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)
            y_hat = model(u_emb, m_emb, u_feat, m_feat)
            preds_all.append(y_hat.cpu())
            targets_all.append(y)

    test_rmse = root_mean_squared_error(
        torch.cat(targets_all).numpy(),
        torch.cat(preds_all).numpy()
    )
    print(f'\nTest RMSE: {test_rmse:.4f}')

    torch.save(model.state_dict(), 'fin_rating_predictor.pt')
    return model, history, test_rmse


# ---------------------------------------------------------------------------
# Entry point  (mirrors the structure of your XGBoost script)
# ---------------------------------------------------------------------------

class Tee:
    """Mirrors all print() output to both stdout and a log file."""
    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log      = open(log_path, 'w', buffering=1)  # line-buffered

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


if __name__ == '__main__':
    import sys
    import pandas as pd
    from data_ml1m import load_dataset
    from settings import MOVIE_LENS_1M_DATASET_PATH

    sys.stdout = Tee('fin_grid_search_log.txt')
    print('Logging to fin_grid_search_log.txt')

    users_embeddings_file  = 'users_embeddings_attention_autoencoder_64_0.5.pt'
    movies_embeddings_file = 'movies_embeddings_attention_autoencoder_64_0.5.pt'

    # Embeddings are extracted from the autoencoders and saved as .pt files.
    # They are loaded here frozen — the FIN trains only its own parameters.
    users_embeddings  = torch.load(users_embeddings_file,  weights_only=True).cpu()
    movies_embeddings = torch.load(movies_embeddings_file, weights_only=True).cpu()

    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    from sklearn.model_selection import ParameterGrid
    from tqdm import tqdm
    import gc

    param_grid = {
        'interaction_dim': [64, 128, 256],
        'hidden_dim':      [128, 256],
        'n_hidden':        [2, 3],
        'dropout':         [0.2, 0.4],
        'lr':              [1e-3, 5e-4],
        'weight_decay':    [1e-4, 1e-3],
    }

    # fixed across all runs so results are comparable
    FIXED = dict(
        epochs     = 200,
        batch_size = 8192,
        patience   = 15,
    )

    best_val_rmse = float('inf')
    best_params   = {}
    best_model    = None
    all_results   = []

    param_list   = list(ParameterGrid(param_grid))
    progress_bar = tqdm(total=len(param_list))

    for params in param_list:
        progress_bar.update(1)
        print(f'\nTrying: {params}')

        try:
            model, history, _ = train(
                train_df, val_df, test_df,
                users_embeddings, movies_embeddings,
                users_features, movies_features,
                **params,
                **FIXED,
            )

            run_val_rmse = min(history['val_rmse'])
            all_results.append({**params, 'val_rmse': run_val_rmse})

            print(f'  -> best val RMSE this run: {run_val_rmse:.4f}')
            print(f'  -> overall best so far:    {best_val_rmse:.4f}')

            if run_val_rmse < best_val_rmse:
                best_val_rmse = run_val_rmse
                best_params   = params
                best_model    = model
                torch.save(model.state_dict(), 'fin_best.pt')
                print('  * best weights saved.')

        except Exception as e:
            print(f'  ! run failed: {e}')

        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    progress_bar.close()

    # ---- summary --------------------------------------------------------
    print('\n' + '='*60)
    print('GRID SEARCH COMPLETE')
    print(f'Best val RMSE : {best_val_rmse:.4f}')
    print('Best params   :')
    for k, v in best_params.items():
        print(f'  {k}: {v}')

    results_df = pd.DataFrame(all_results).sort_values('val_rmse')
    print('\nAll runs (sorted by val RMSE):')
    print(results_df.to_string(index=False))
    results_df.to_csv('fin_grid_search_results.csv', index=False)
    print('\nResults saved to fin_grid_search_results.csv')