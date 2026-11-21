#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interpretability analysis for AFIN / AFIN-v2 branch attention weights.

AFIN's attention gate produces a per-(user, movie) softmax weight over the
four interaction branches:
    1. Collaborative signal   (user_emb  x movie_emb)
    2. Feature affinity       (user_feat x movie_feat)
    3. Cross-signal u->m      (user_emb  x movie_feat)
    4. Cross-signal m->u      (movie_emb x user_feat)

This is a genuinely interesting object to analyse: it tells us, for every
prediction, which *kind* of signal the model leaned on. This script turns
that into concrete evidence for the paper:

  1. Does branch reliance shift with user/movie activity (cold-start vs.
     warm)? e.g. hypothesis: users with few ratings should lean more on
     Branch 2 (feature affinity) or Branch 4 (movie_emb x user_feat),
     since their collaborative embedding is less informative.
  2. Concrete case studies: specific (user, movie) pairs where one branch
     clearly dominates, to quote directly in the paper.
  3. Aggregate branch-importance statistics, split by activity quartile,
     for a summary table/figure.

Outputs (written to ./interpretability_analysis/):
  - branch_weights_test.csv       per-sample branch weights + activity counts
  - branch_by_activity.png        branch weight vs. user/movie activity
  - branch_dominance_hist.png     histogram of which branch "wins" per sample
  - case_studies.txt              concrete examples of branch dominance
"""

import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from data_ml1m import load_dataset
from settings import MOVIE_LENS_1M_DATASET_PATH
from rating_predictor_afin import AttentiveFactorizationInteractionNetwork
from rating_predictor_afinv2 import AFIN_V2, InteractionDataset
from torch.utils.data import DataLoader

OUT_DIR = 'interpretability_analysis'
os.makedirs(OUT_DIR, exist_ok=True)

BRANCH_NAMES = [
    'collaborative (u_emb x m_emb)',
    'feature affinity (u_feat x m_feat)',
    'cross u->m (u_emb x m_feat)',
    'cross m->u (m_emb x u_feat)',
]

# ---------------------------------------------------------------------------
# Config -- point these at whichever trained model you want to analyse.
# ---------------------------------------------------------------------------
MODEL_KIND = 'afin'   # 'afin' or 'afin_v2'
CHECKPOINT = '1mdo5best/afin/afin_best.pt'

AFIN_BEST = dict(interaction_dim=1536, hidden_dim=128, n_hidden=5, dropout=0.2)
# AFIN_V2_BEST = dict(interaction_dim=128, hidden_dim=128, n_hidden=5, dropout=0.2)
# V2_EXTRA = dict(n_attn_heads=8, n_attn_layers=1, use_context_token=True)

USERS_EMB_FILE  = '1mdo5best/attae/users_embeddings_attention_autoencoder_128.pt'
MOVIES_EMB_FILE = '1mdo5best/attae/movies_embeddings_attention_autoencoder_128.pt'


def load_model(users_embeddings, movies_embeddings, users_features, movies_features, device):
    if MODEL_KIND == 'afin':
        model = AttentiveFactorizationInteractionNetwork(
            user_emb_dim   = users_embeddings.shape[1],
            movie_emb_dim  = movies_embeddings.shape[1],
            user_feat_dim  = users_features.shape[1],
            movie_feat_dim = movies_features.shape[1],
            **AFIN_BEST,
        )
    else:
        model = AFIN_V2(
            user_emb_dim   = users_embeddings.shape[1],
            movie_emb_dim  = movies_embeddings.shape[1],
            user_feat_dim  = users_features.shape[1],
            movie_feat_dim = movies_features.shape[1],
            **AFIN_V2_BEST, **V2_EXTRA,
        )
    state = torch.load(CHECKPOINT, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    users_embeddings  = torch.load(USERS_EMB_FILE,  weights_only=True).cpu()
    movies_embeddings = torch.load(MOVIES_EMB_FILE, weights_only=True).cpu()

    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    model = load_model(users_embeddings, movies_embeddings,
                        users_features, movies_features, device)

    # --- activity counts (from train, i.e. what the model would have "seen") -
    user_activity  = train_df['user_id'].value_counts()
    movie_activity = train_df['movie_id'].value_counts()

    # --- run inference over the test set, collect weights + metadata --------
    test_ds = InteractionDataset(test_df, users_embeddings, movies_embeddings,
                                 users_features, movies_features)
    test_loader = DataLoader(test_ds, batch_size=8192, shuffle=False)

    all_weights, all_preds, all_targets = [], [], []
    with torch.no_grad():
        for u_emb, m_emb, u_feat, m_feat, y in test_loader:
            u_emb, m_emb   = u_emb.to(device),  m_emb.to(device)
            u_feat, m_feat = u_feat.to(device), m_feat.to(device)

            if MODEL_KIND == 'afin':
                y_hat, w = model(u_emb, m_emb, u_feat, m_feat, return_weights=True)
                pool_w = w
            else:
                y_hat, w = model(u_emb, m_emb, u_feat, m_feat, return_weights=True)
                pool_w = w['pool_weights']

            all_weights.append(pool_w.cpu().numpy())
            all_preds.append(y_hat.cpu().numpy())
            all_targets.append(y.numpy())

    weights = np.concatenate(all_weights, axis=0)   # (N, 4)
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
    
    # ------------------------------------------------------------------
    # Diagnostic: does collaborative's dominance vary with activity,
    # even if the *magnitude* of mean weight barely shifts?
    # ------------------------------------------------------------------
    from scipy.stats import pearsonr, spearmanr

    is_collab_dominant = (results['dominant_branch'] == 1).astype(int)

    # correlation between raw weight / dominance and activity (continuous)
    r_weight, p_weight = pearsonr(results['w_1'], results['user_activity'])
    r_dom, p_dom       = spearmanr(is_collab_dominant, results['user_activity'])

    print('\nCollaborative branch vs. user activity (continuous):')
    print(f'  corr(w_1, user_activity)               : r={r_weight:.4f}, p={p_weight:.2e}')
    print(f'  corr(dominant==collab, user_activity)  : rho={r_dom:.4f}, p={p_dom:.2e}')

    # fraction of samples where collaborative dominates, per quartile
    dom_by_q = results.groupby('user_activity', observed=True)['dominant_branch'].apply(
        lambda x: (x == 1).mean()
    )
    print('\nFraction of samples where collaborative dominates, by activity quartile:')
    print(dom_by_q.to_string())

    # same, but for movie activity instead of user activity
    results['movie_activity_q'] = pd.qcut(results['movie_activity'], 4,
                                           labels=['Q1 (coldest)', 'Q2', 'Q3', 'Q4 (warmest)'],
                                           duplicates='drop')
    dom_by_movie_q = results.groupby('movie_activity_q', observed=True)['dominant_branch'].apply(
        lambda x: (x == 1).mean()
    )
    print('\nFraction of samples where collaborative dominates, by movie activity quartile:')
    print(dom_by_movie_q.to_string())

    # is there a systematic error-rate difference when collaborative dominates vs. not?
    err_when_dom     = results.loc[results['dominant_branch'] == 1, 'abs_error'].mean()
    err_when_not_dom  = results.loc[results['dominant_branch'] != 1, 'abs_error'].mean()
    print(f'\nMean abs error when collaborative dominates    : {err_when_dom:.4f}  (n={ (results["dominant_branch"]==1).sum() })')
    print(f'Mean abs error when it does NOT dominate        : {err_when_not_dom:.4f}  (n={ (results["dominant_branch"]!=1).sum() })')
    results.to_csv(os.path.join(OUT_DIR, 'branch_weights_test.csv'), index=False)
    print(f'Wrote {len(results)} rows to branch_weights_test.csv')
    
    # ------------------------------------------------------------------
    # Diagnostic: is branch 2 a "near-miss" runner-up, or genuinely far behind?
    # ------------------------------------------------------------------
    w_cols = [f'w_{i+1}' for i in range(len(BRANCH_NAMES))]
    max_other = results[[c for c in w_cols if c != 'w_2']].max(axis=1)
    gap = max_other - results['w_2']
    
    print('\nBranch 2 (feature affinity) vs. current max-weight branch:')
    print(f'  mean gap to top branch     : {gap.mean():.4f}')
    print(f'  median gap                 : {gap.median():.4f}')
    for thresh in [0.01, 0.02, 0.05]:
        frac = (gap <= thresh).mean()
        print(f'  fraction within {thresh:.2f} of winning: {frac:.3%}')
        
    # ------------------------------------------------------------------
    # 1. Branch weight vs. activity quartile
    # ------------------------------------------------------------------
    results['user_activity_q'] = pd.qcut(results['user_activity'], 4,
                                          labels=['Q1 (coldest)', 'Q2', 'Q3', 'Q4 (warmest)'],
                                          duplicates='drop')

    summary = results.groupby('user_activity_q', observed=True)[
        [f'w_{i+1}' for i in range(4)]
    ].mean()
    print('\nMean branch weight by user activity quartile:')
    print(summary.to_string())

    fig, ax = plt.subplots(figsize=(8, 5))
    summary.plot(kind='bar', ax=ax)
    ax.set_ylabel('Mean attention weight')
    ax.set_xlabel('User activity quartile')
    # ax.set_title('Branch reliance vs. user activity (cold-start effect)')
    plt.xticks(rotation=25, ha='right', fontsize=8)
    ax.legend(BRANCH_NAMES, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'branch_by_activity.png'), dpi=150)
    plt.close()
    print(f'Saved branch_by_activity.png')

    # ------------------------------------------------------------------
    # 2. Histogram of dominant branch overall
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = results['dominant_branch'].value_counts().reindex(
        range(1, len(BRANCH_NAMES) + 1), fill_value=0
    ).sort_index()
    ax.bar(BRANCH_NAMES, counts.values)
    ax.set_ylabel('Number of test samples')
    # ax.set_title('Which branch dominates the prediction most often?')
    plt.xticks(rotation=25, ha='right', fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'branch_dominance_hist.png'), dpi=150)
    plt.close()
    print('Saved branch_dominance_hist.png')
    print(counts.to_string())

    # ------------------------------------------------------------------
    # 3. Concrete case studies: strongest examples of each branch dominating,
    #    contrasted between cold and warm users, for direct quoting in the paper
    # ------------------------------------------------------------------
    with open(os.path.join(OUT_DIR, 'case_studies.txt'), 'w') as f:
        f.write('AFIN branch-attention case studies\n')
        f.write('=' * 60 + '\n\n')

        for i, name in enumerate(BRANCH_NAMES):
            col = f'w_{i+1}'
            top = results.nlargest(5, col)
            f.write(f'Branch {i+1} -- {name}\n')
            f.write('Top 5 samples where this branch dominates:\n')
            for _, row in top.iterrows():
                f.write(
                    f"  user={row['user_id']:<6} movie={row['movie_id']:<6} "
                    f"true={row['rating']:.1f} pred={row['pred']:.2f}  "
                    f"weight={row[col]:.3f}  "
                    f"user_activity={row['user_activity']:<4} "
                    f"movie_activity={row['movie_activity']:<4}\n"
                )
            f.write('\n')

        # cold vs warm contrast for the feature-based branches (2 and 4),
        # which are the ones we'd expect to matter more for cold-start users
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
        f.write(f'RMSE, coldest quartile users: {cold_rmse:.4f}\n')
        f.write(f'RMSE, warmest quartile users: {warm_rmse:.4f}\n')

    print('Saved case_studies.txt')
    print(f'\nAll outputs written to ./{OUT_DIR}/')


if __name__ == '__main__':
    main()
