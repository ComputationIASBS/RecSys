#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interpretability analysis for AFIN branch attention weights, run across two
variants — AFIN (frozen embeddings) and AFIN (fine-tuned encoder) — and then
compared side by side.

AFIN's attention gate produces a per-(user, movie) softmax weight over the
four interaction branches:
    1. Collaborative signal   (user_emb  x movie_emb)
    2. Feature affinity       (user_feat x movie_feat)
    3. Cross-signal u->m      (user_emb  x movie_feat)
    4. Cross-signal m->u      (movie_emb x user_feat)

This script:
  1. Runs each variant's forward pass over the test set, collecting per-
     sample branch weights + activity metadata (as before).
  2. Writes each variant's outputs to its own subfolder so frozen and
     fine-tuned results never collide.
  3. Loads both variants' results back and produces a single comparison
     table + grouped bar chart: does fine-tuning shift branch reliance,
     the cold-start effect, or per-branch error rates?

Outputs (written to ./interpretability_analysis/):
  <variant>/branch_weights_test.csv       per-sample branch weights + activity
  <variant>/branch_by_activity.png        branch weight vs. activity, per variant
  <variant>/branch_dominance_hist.png     histogram of dominant branch, per variant
  <variant>/case_studies.txt              concrete dominance examples, per variant
  comparison_summary.csv                  frozen vs. fine-tuned, side by side
  comparison_branch_weights.png           grouped bar: mean weight per branch
  comparison_cold_start_shift.png         grouped bar: cold-start delta per branch
"""

import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr

from data_ml1m import load_dataset
from settings import MOVIE_LENS_1M_DATASET_PATH
from rating_predictor_afin import AttentiveFactorizationInteractionNetwork
from rating_predictor_afin_finetune_ae import Encoder
from torch.utils.data import DataLoader, Dataset

OUT_DIR = 'interpretability_analysis'
os.makedirs(OUT_DIR, exist_ok=True)

BRANCH_NAMES = [
    'Branch 1-Collaborative (u_e ⊙ m_e)',
    'Branch 2-Feature Affinity (u_f ⊙ m_f)',
    'Branch 3-Cross (u_e ⊙ m_f)',
    'Branch 4-Cross (m_e ⊙ u_f)',
]

# ---------------------------------------------------------------------------
# Config -- one entry per variant to analyse.
#
# 'frozen'     : the original AFIN, trained on top of frozen CAAE
#                embeddings (users_embeddings/movies_embeddings loaded once
#                from disk, never updated).
# 'finetuned'  : AFIN with the CAAE encoder fine-tuned jointly. Because the
#                encoder itself changes, this variant must NOT reuse the
#                frozen embedding files -- it loads the fine-tuned encoder
#                state dicts and recomputes embeddings via forward pass.
# ---------------------------------------------------------------------------

RUN_CONFIGS = {
    'afin_frozen': dict(
        label='AFIN (frozen)',
        checkpoint='1mdo5best/afin/afin_best.pt',
        users_emb_file='1mdo5best/attae/users_embeddings_attention_autoencoder_128.pt',
        movies_emb_file='1mdo5best/attae/movies_embeddings_attention_autoencoder_128.pt',
        emb_source='tensor',
        model_hparams=dict(interaction_dim=1536, hidden_dim=128, n_hidden=5, dropout=0.2),
        model_cls='afin',
    ),
    'afin_finetuned': dict(
        label='AFIN (fine-tuned)',

        checkpoint='1mdo5best/afin_finetune_ae/afin_finetuned_best.pt',
        users_emb_file='1mdo5best/afin_finetune_ae/users_encoder_finetuned_best.pt',
        movies_emb_file='1mdo5best/afin_finetune_ae/movies_encoder_finetuned_best.pt',
        emb_source='encoder_state_dict',   # 'tensor' or 'encoder_state_dict'
        encoder_embedding_dim=128,
        encoder_dropout=0.5,               # DO used when training CAAE
        model_hparams=dict(interaction_dim=1536, hidden_dim=128, n_hidden=5, dropout=0.2),
        model_cls='afin_finetuned',
    ),
}


# ---------------------------------------------------------------------------
# Dataset (mirrors InteractionDataset from rating_predictor_afin.py)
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


def load_model(cfg, users_embeddings, movies_embeddings,
               users_features, movies_features, device):
    if cfg['model_cls'] == 'afin':
        model = AttentiveFactorizationInteractionNetwork(
            user_emb_dim   = users_embeddings.shape[1],
            movie_emb_dim  = movies_embeddings.shape[1],
            user_feat_dim  = users_features.shape[1],
            movie_feat_dim = movies_features.shape[1],
            **cfg['model_hparams'],
        )
    elif cfg['model_cls'] == 'afin_finetuned':
        # The fine-tuned checkpoint (afin_finetuned_best.pt) is just the
        # AttentiveFactorizationInteractionNetwork's own state dict --
        # the encoders are saved and reloaded separately (see
        # compute_embeddings_from_encoder_ckpt below). So the same class
        # is architecturally correct here, not a placeholder fallback.
        model = AttentiveFactorizationInteractionNetwork(
            user_emb_dim   = users_embeddings.shape[1],
            movie_emb_dim  = movies_embeddings.shape[1],
            user_feat_dim  = users_features.shape[1],
            movie_feat_dim = movies_features.shape[1],
            **cfg['model_hparams'],
        )
    else:
        raise ValueError(f"Unknown model_cls: {cfg['model_cls']}")

    state = torch.load(cfg['checkpoint'], map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def compute_embeddings_from_encoder_ckpt(users_ckpt, movies_ckpt, embedding_dim,
                                          dropout, train_matrix, val_matrix, device):
    """
    Rebuilds the (fine-tuned) users/movies encoders from their saved state
    dicts and runs a forward pass over the combined train+val rating matrix
    to produce embedding tensors -- mirroring how Stage 1 extracts frozen
    embeddings, and how `embed()` inside
    rating_predictor_afin_finetune_ae.py computes them during training.
    """
    n_users, n_movies = train_matrix.shape

    # NOTE: these checkpoints are saved via
    # `torch.save(users_encoder.state_dict(), ...)` in
    # rating_predictor_afin_finetune_ae.py's __main__ -- i.e. the *wrapper*
    # Encoder's state dict (keys like "net.1.weight"), NOT the Stage-1
    # convention of `torch.save(model.encoder.state_dict(), ...)` (bare
    # nn.Sequential, keys like "1.weight"). So load directly into the
    # wrapper, not into `.net`.
    users_encoder = Encoder(n_movies, embedding_dim, dropout=dropout).to(device)
    users_encoder.load_state_dict(
        torch.load(users_ckpt, weights_only=True, map_location=device)
    )

    movies_encoder = Encoder(n_users, embedding_dim, dropout=dropout).to(device)
    movies_encoder.load_state_dict(
        torch.load(movies_ckpt, weights_only=True, map_location=device)
    )

    trainval = (train_matrix + val_matrix).to(torch.float32).to(device)

    users_encoder.eval()
    movies_encoder.eval()
    with torch.no_grad():
        users_embeddings  = users_encoder(trainval).cpu()
        movies_embeddings = movies_encoder(trainval.T).cpu()

    return users_embeddings, movies_embeddings


# ---------------------------------------------------------------------------
# Per-variant analysis (same logic as the original single-model script,
# just parameterised by `cfg` / `variant_name` and writing to a subfolder)
# ---------------------------------------------------------------------------

def run_variant(variant_name, cfg, device):
    out_dir = os.path.join(OUT_DIR, variant_name)
    os.makedirs(out_dir, exist_ok=True)
    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    emb_source = cfg.get('emb_source', 'tensor')

    if emb_source == 'tensor':
        users_embeddings  = torch.load(cfg['users_emb_file'],  weights_only=True)
        movies_embeddings = torch.load(cfg['movies_emb_file'], weights_only=True)
    elif emb_source == 'encoder_state_dict':
        users_embeddings, movies_embeddings = compute_embeddings_from_encoder_ckpt(
            users_ckpt    = cfg['users_emb_file'],
            movies_ckpt   = cfg['movies_emb_file'],
            embedding_dim = cfg['encoder_embedding_dim'],
            dropout       = cfg['encoder_dropout'],
            train_matrix  = train_rating_matrix,
            val_matrix    = val_rating_matrix,
            device        = device,
        )
    else:
        raise ValueError(f"Unknown emb_source: {emb_source}")

    model = load_model(cfg, users_embeddings, movies_embeddings,
                        users_features, movies_features, device)

    user_activity  = train_df['user_id'].value_counts()
    movie_activity = train_df['movie_id'].value_counts()

    test_ds = InteractionDataset(test_df, users_embeddings, movies_embeddings,
                                 users_features, movies_features)
    test_loader = DataLoader(test_ds, batch_size=8192, shuffle=False)

    all_weights, all_preds, all_targets = [], [], []
    with torch.no_grad():
        for u_emb, m_emb, u_feat, m_feat, y in test_loader:
            u_emb, m_emb   = u_emb.to(device),  m_emb.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)

            y_hat, w = model(u_emb, m_emb, u_feat, m_feat, return_weights=True)
            # AFIN returns weights directly (B,4); AFIN-v2-style dicts would
            # need `w['pool_weights']` -- keep this branch for safety.
            pool_w = w['pool_weights'] if isinstance(w, dict) else w

            all_weights.append(pool_w.cpu().numpy())
            all_preds.append(y_hat.cpu().numpy())
            all_targets.append(y.numpy())

    weights = np.concatenate(all_weights, axis=0)
    preds   = np.concatenate(all_preds,   axis=0)
    targets = np.concatenate(all_targets, axis=0)

    results = test_df.reset_index(drop=True).copy()
    for i, name in enumerate(BRANCH_NAMES):
        results[f'w_{i+1}'] = weights[:, i]
    results['pred'] = preds
    results['abs_error'] = np.abs(preds - targets)
    results['user_activity']  = results['user_id'].map(user_activity).fillna(0).astype(int)
    results['movie_activity'] = results['movie_id'].map(movie_activity).fillna(0).astype(int)
    results['dominant_branch'] = weights.argmax(axis=1) + 1

    # --- collab vs. activity diagnostics ---------------------------------
    is_collab_dominant = (results['dominant_branch'] == 1).astype(int)
    r_weight, p_weight = pearsonr(results['w_1'], results['user_activity'])
    r_dom, p_dom       = spearmanr(is_collab_dominant, results['user_activity'])

    print(f'\n[{cfg["label"]}] Collaborative branch vs. user activity (continuous):')
    print(f'  corr(w_1, user_activity)               : r={r_weight:.4f}, p={p_weight:.2e}')
    print(f'  corr(dominant==collab, user_activity)  : rho={r_dom:.4f}, p={p_dom:.2e}')

    dom_by_q = results.groupby('user_activity', observed=True)['dominant_branch'].apply(
        lambda x: (x == 1).mean()
    )
    print(f'\n[{cfg["label"]}] Fraction where collaborative dominates, by activity:')
    print(dom_by_q.to_string())

    results['movie_activity_q'] = pd.qcut(results['movie_activity'].rank(method='first'), 4,
                                           labels=['Q1 (coldest)', 'Q2', 'Q3', 'Q4 (warmest)'],
                                           duplicates='drop')
    print(results['movie_activity_q'].value_counts(dropna=False))
    dom_by_movie_q = results.groupby('movie_activity_q', observed=True)['dominant_branch'].apply(
        lambda x: (x == 1).mean()
    )
    print(f'\n[{cfg["label"]}] Fraction where collaborative dominates, by movie activity quartile:')
    print(dom_by_movie_q.to_string())

    err_when_dom     = results.loc[results['dominant_branch'] == 1, 'abs_error'].mean()
    err_when_not_dom = results.loc[results['dominant_branch'] != 1, 'abs_error'].mean()
    print(f'\n[{cfg["label"]}] Mean abs error when collaborative dominates    : '
          f'{err_when_dom:.4f}  (n={(results["dominant_branch"]==1).sum()})')
    print(f'[{cfg["label"]}] Mean abs error when it does NOT dominate        : '
          f'{err_when_not_dom:.4f}  (n={(results["dominant_branch"]!=1).sum()})')

    results.to_csv(os.path.join(out_dir, 'branch_weights_test.csv'), index=False, float_format='%.4f')
    print(f'[{cfg["label"]}] Wrote {len(results)} rows to {out_dir}/branch_weights_test.csv')

    # --- branch 2 near-miss diagnostic ------------------------------------
    w_cols = [f'w_{i+1}' for i in range(len(BRANCH_NAMES))]
    max_other = results[[c for c in w_cols if c != 'w_2']].max(axis=1)
    gap = max_other - results['w_2']
    print(f'\n[{cfg["label"]}] Branch 2 (feature affinity) vs. current max-weight branch:')
    print(f'  mean gap to top branch     : {gap.mean():.4f}')
    print(f'  median gap                 : {gap.median():.4f}')
    for thresh in [0.01, 0.02, 0.05]:
        frac = (gap <= thresh).mean()
        print(f'  fraction within {thresh:.2f} of winning: {frac:.3%}')

    # --- branch weight vs. activity quartile plot -------------------------
    results['user_activity_q'] = pd.qcut(results['user_activity'].rank(method='first'), 4,
                                          labels=['Q1 (coldest)', 'Q2', 'Q3', 'Q4 (warmest)'],
                                          duplicates='drop')
    print(results['user_activity_q'].value_counts(dropna=False))
    summary = results.groupby('user_activity_q', observed=True)[
        [f'w_{i+1}' for i in range(4)]
    ].mean()
    print(f'\n[{cfg["label"]}] Mean branch weight by user activity quartile:')
    print(summary.to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    summary.plot(kind='bar', ax=ax)
    ax.set_ylabel('Mean attention weight')
    ax.set_xlabel('User activity quartile')
    # ax.set_title(f'Branch reliance vs. user activity -- {cfg["label"]}')
    plt.xticks(rotation=25, ha='right', fontsize=8)
    ax.legend(BRANCH_NAMES, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'branch_by_activity.png'), dpi=150)
    plt.close()

    # --- dominant branch histogram -----------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = results['dominant_branch'].value_counts().reindex(
        range(1, len(BRANCH_NAMES) + 1), fill_value=0
    ).sort_index()
    ax.bar(BRANCH_NAMES, counts.values)
    ax.set_ylabel('Number of test samples')
    # ax.set_title(f'Dominant branch counts -- {cfg["label"]}')
    plt.xticks(rotation=25, ha='right', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'branch_dominance_hist.png'), dpi=150)
    plt.close()
    print(f'[{cfg["label"]}] Saved branch_dominance_hist.png')
    print(counts.to_string())

    # --- case studies --------------------------------------------------------
    with open(os.path.join(out_dir, 'case_studies.txt'), 'w') as f:
        f.write(f'{cfg["label"]} branch-attention case studies\n')
        f.write('=' * 60 + '\n\n')

        for i, name in enumerate(BRANCH_NAMES):
            col = f'w_{i+1}'
            # dedup by user AND movie before taking top-5, so case studies
            # aren't just the same user or movie repeated (per known issue)
            top = (results.sort_values(col, ascending=False)
                          .drop_duplicates(subset='user_id')
                          .drop_duplicates(subset='movie_id')
                          .nlargest(5, col))
            f.write(f'Branch {i+1} -- {name}\n')
            f.write('Top 5 samples where this branch dominates (deduped by user & movie):\n')
            for _, row in top.iterrows():
                f.write(
                    f"  user={row['user_id']:<6} movie={row['movie_id']:<6} "
                    f"true={row['rating']:.1f} pred={row['pred']:.2f}  "
                    f"weight={row[col]:.3f}  "
                    f"user_activity={row['user_activity']:<4} "
                    f"movie_activity={row['movie_activity']:<4}\n"
                )
            f.write('\n')

        f.write('-' * 60 + '\n')
        f.write('Cold-start contrast (bottom vs top activity quartile)\n')
        f.write('-' * 60 + '\n')
        cold = results[results['user_activity_q'] == 'Q1 (coldest)']
        warm = results[results['user_activity_q'] == 'Q4 (warmest)']
        for i, name in enumerate(BRANCH_NAMES):
            col = f'w_{i+1}'
            f.write(f'Branch {i+1} ({name}):\n')
            f.write(f'  cold-start mean weight = {cold[col].mean():.4f}\n')
            f.write(f'  warm-user  mean weight = {warm[col].mean():.4f}\n')
            f.write(f'  delta (cold - warm)    = {cold[col].mean() - warm[col].mean():+.4f}\n\n')

        cold_rmse = np.sqrt(((cold['pred'] - cold['rating']) ** 2).mean())
        warm_rmse = np.sqrt(((warm['pred'] - warm['rating']) ** 2).mean())
        overall_rmse = np.sqrt(((results['pred'] - results['rating']) ** 2).mean())
        f.write(f'RMSE, coldest quartile users: {cold_rmse:.4f}\n')
        f.write(f'RMSE, warmest quartile users: {warm_rmse:.4f}\n')
        f.write(f'RMSE, overall test set      : {overall_rmse:.4f}\n')

    print(f'[{cfg["label"]}] Saved case_studies.txt\n')

    return results


# ---------------------------------------------------------------------------
# Cross-variant comparison
# ---------------------------------------------------------------------------

def compare_variants(all_results):
    """
    all_results: dict of {variant_name: results_df}
    Produces a merged summary table and two comparison plots:
      - mean branch weight per branch, frozen vs fine-tuned
      - cold-start delta (cold - warm mean weight) per branch, frozen vs fine-tuned
    """
    rows = []
    mean_weights = {}
    cold_deltas = {}

    for variant_name, results in all_results.items():
        label = RUN_CONFIGS[variant_name]['label']
        overall_rmse = np.sqrt(((results['pred'] - results['rating']) ** 2).mean())
        cold = results[results['user_activity_q'] == 'Q1 (coldest)']
        warm = results[results['user_activity_q'] == 'Q4 (warmest)']
        cold_rmse = np.sqrt(((cold['pred'] - cold['rating']) ** 2).mean())
        warm_rmse = np.sqrt(((warm['pred'] - warm['rating']) ** 2).mean())

        w_cols = [f'w_{i+1}' for i in range(len(BRANCH_NAMES))]
        mean_w = results[w_cols].mean()
        mean_weights[label] = mean_w.values
        cold_deltas[label] = (cold[w_cols].mean() - warm[w_cols].mean()).values

        dom_counts = results['dominant_branch'].value_counts(normalize=True).reindex(
            range(1, len(BRANCH_NAMES) + 1), fill_value=0.0
        )

        row = {
            'variant': label,
            'overall_rmse': overall_rmse,
            'cold_rmse': cold_rmse,
            'warm_rmse': warm_rmse,
        }
        for i, name in enumerate(BRANCH_NAMES):
            row[f'mean_w_branch{i+1}'] = mean_w[f'w_{i+1}']
            row[f'dominant_frac_branch{i+1}'] = dom_counts.get(i + 1, 0.0)
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(os.path.join(OUT_DIR, 'comparison_summary.csv'), index=False, float_format='%.4f')
    print('\n' + '=' * 60)
    print('FROZEN vs FINE-TUNED COMPARISON')
    print('=' * 60)
    print(summary_df.to_string(index=False))
    print(f'\nSaved comparison_summary.csv')

    # --- grouped bar: mean weight per branch, per variant ------------------
    labels = list(mean_weights.keys())
    x = np.arange(len(BRANCH_NAMES))
    width = 0.8 / max(len(labels), 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, label in enumerate(labels):
        ax.bar(x + i * width, mean_weights[label], width, label=label)
    ax.set_xticks(x + width * (len(labels) - 1) / 2)
    ax.set_xticklabels(BRANCH_NAMES, rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('Mean attention weight')
    # ax.set_title('Mean branch weight: frozen vs. fine-tuned')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'comparison_branch_weights.png'), dpi=150)
    plt.close()
    print('Saved comparison_branch_weights.png')

    # --- grouped bar: cold-start delta per branch, per variant -------------
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, label in enumerate(labels):
        ax.bar(x + i * width, cold_deltas[label], width, label=label)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x + width * (len(labels) - 1) / 2)
    ax.set_xticklabels(BRANCH_NAMES, rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('Mean weight delta (cold - warm)')
    # ax.set_title('Cold-start reliance shift: frozen vs. fine-tuned')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'comparison_cold_start_shift.png'), dpi=150)
    plt.close()
    print('Saved comparison_cold_start_shift.png')


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    all_results = {}
    for variant_name, cfg in RUN_CONFIGS.items():
        print(f'\n{"#" * 70}\nRunning variant: {cfg["label"]}\n{"#" * 70}')
        try:
            all_results[variant_name] = run_variant(variant_name, cfg, device)
        except FileNotFoundError as e:
            print(f'  ! Skipping {cfg["label"]}: missing file ({e}). '
                  f'Check checkpoint/embedding paths in RUN_CONFIGS.')

    if len(all_results) >= 2:
        compare_variants(all_results)
    else:
        print('\nOnly one variant ran successfully -- skipping cross-variant comparison.')

    print(f'\nAll outputs written to ./{OUT_DIR}/')


if __name__ == '__main__':
    main()