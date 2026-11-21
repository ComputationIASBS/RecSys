#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Branch-zeroing causal ablation for AFINca branch attention weights, run
across both variants (frozen embeddings, fine-tuned encoder) and compared
side by side against the pooling gate's own reported importance.

WHY THIS SCRIPT EXISTS
-----------------------
analyze_interpretability_v2_ft.py answers "what does the pooling gate say
is important" (mean weight per branch, dominant-branch fraction, activity
quartile shifts). It does NOT answer whether the gate's stated importance
is causally load-bearing -- a branch could have low mean weight simply
because the softmax spreads mass elsewhere, without that meaning the branch
contributes nothing to the prediction.

This script complements that file with the causal check: for each of the
four branches, force its FINAL POOLING weight to zero and renormalize the
remaining three so they still sum to 1, leaving the OTHER branches'
relative weighting untouched. Re-run inference with this ablated gate and
measure the RMSE degradation. A branch whose removal barely moves RMSE is
one the model isn't actually relying on, regardless of what its raw mean
attention weight suggested; a branch whose removal causes a large RMSE
jump is causally load-bearing even if its mean weight looked modest.

AFINca vs AFIN, what changes here:
  AFIN has ONE gate (context -> softmax over 4 branches) that directly
  produces the weights consumed by the weighted sum. AFINca instead
  runs the four branch tokens through cross-branch self-attention layers
  FIRST (so branches can influence each other's representations), and only
  THEN pools the (now cross-attended) branch tokens with a gate identical
  in shape/semantics to AFIN's own (model.pooling.gate). Zeroing here
  targets that final pooling gate's weights -- i.e. the same causal lever
  as AFIN's ablation (the gate's own attention-share), just applied after
  the cross-attention stage rather than in place of it. The cross-attention
  layers themselves are left untouched; this ablation is not testing
  whether branch-to-branch attention matters, only whether the pooling
  gate's stated branch importance is causally load-bearing.

Zeroing is done at the POOLING-WEIGHT level (not by zeroing the branch's
raw vector before the weighted sum, and not inside the cross-attention
layers), for the same reason as in the AFIN version: the paper's claim
under test is specifically about the gate's weight allocation, not about
the raw branch signal existing at all. Weight-level zeroing with
renormalization isolates the gate's own attention-share as the causal
lever.

This script reuses RUN_CONFIGS / load_model / InteractionDataset from
analyze_interpretability_v2_ft.py so it stays in sync with whatever
checkpoint paths and hyperparameters are already confirmed working there
(interaction_dim=256, n_attn_heads=8, n_attn_layers=1, hidden_dim=128,
n_hidden=5, dropout=0.2 -- confirmed against the winning grid-search row).
Import rather than duplicate.

OUTPUTS (written to ./interpretability_analysis_v2/):
  <variant>/branch_zeroing_ablation.csv   per-branch RMSE / MAE under ablation
  branch_zeroing_comparison.png           grouped bar: RMSE delta per branch, frozen vs fine-tuned
  branch_zeroing_comparison.csv           merged table, both variants side by side
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import root_mean_squared_error, mean_absolute_error

from data_ml1m import load_dataset
from settings import MOVIE_LENS_1M_DATASET_PATH
from analyze_interpretability_v2_ft import (
    RUN_CONFIGS,
    BRANCH_NAMES,
    InteractionDataset,
    load_model,
)
OUT_DIR = 'interpretability_analysis_v2/branch_zeroing'
N_BRANCHES = len(BRANCH_NAMES)


# ---------------------------------------------------------------------------
# Ablated forward pass
# ---------------------------------------------------------------------------
#
# model(...) with return_weights=True normally returns (rating, {'cross_attn':
# ..., 'pool_weights': ...}) for AFINca, where the mlp consumes `combined =
# (pool_weights.unsqueeze(-1) * branches).sum(dim=1)` -- branches here being
# the CROSS-ATTENDED tokens, not the raw branch1..4 stack. We can't
# intercept that internal sum without touching model internals, so instead
# we recompute the branch stack, run it through the model's own
# cross-attention stack unmodified, then zero + renormalize the target
# branch's POOLING weight, recombine, and run the recombined vector through
# model.mlp. This exactly mirrors AFIN_V2.forward, so if that architecture
# changes, this needs to change with it.

def forward_with_branch_zeroed(model, u_emb, m_emb, u_feat, m_feat, zero_branch_idx):
    branch1 = model.collab_summariser(
        model.u_emb_proj(u_emb) * model.m_emb_proj(m_emb)
    )
    branch2 = model.feat_summariser(
        model.u_feat_proj(u_feat) * model.m_feat_proj(m_feat)
    )
    branch3 = model.cross_um_u(u_emb) * model.cross_um_m(m_feat)
    branch4 = model.cross_mu_m(m_emb) * model.cross_mu_u(u_feat)

    branches = torch.stack([branch1, branch2, branch3, branch4], dim=1)  # (B, 4, D)

    context = model.context_proj(
        torch.cat([u_emb, m_emb, u_feat, m_feat], dim=1)
    )  # (B, D)

    # --- cross-branch attention, unmodified -------------------------------
    for layer in model.attn_layers:
        branches, _ = layer(
            branches, context if model.use_context_token else None
        )

    # --- pooling gate: zero + renormalize the target branch's weight ------
    weights = torch.softmax(model.pooling.gate(context), dim=-1)  # (B, 4)

    if zero_branch_idx is not None:
        weights = weights.clone()
        weights[:, zero_branch_idx] = 0.0
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        weights = weights / denom

    combined = (weights.unsqueeze(-1) * branches).sum(dim=1)
    rating = model.mlp(combined).squeeze(1)
    return rating, weights


# ---------------------------------------------------------------------------
# Fine-tuned variant needs on-the-fly embeddings (encoder attached), not a
# static tensor -- mirrors embed() in rating_predictor_afinv2_finetune_ae.py.
# We only need it here if RUN_CONFIGS['afinv2_finetuned']['emb_source'] is
# 'encoder_state_dict' (encoder state dicts, not precomputed tensors).
# ---------------------------------------------------------------------------

def maybe_load_encoders_and_embed(cfg, train_rating_matrix, val_rating_matrix, device):
    """
    Returns (users_embeddings, movies_embeddings) as static tensors either
    way. If cfg uses precomputed tensors, just loads and returns them
    (matches analyze_interpretability_v2_ft.py's run_variant). If cfg
    points at encoder state dicts, rebuilds the encoder and runs it once
    over train+val (test-time convention, matching Stage 1 extraction) to
    get a static embedding tensor for this ablation run. Ablation here
    holds the encoder FIXED at its post-fine-tune state -- we are not
    re-fine-tuning during ablation, only measuring the already-trained
    model's causal reliance on each branch.
    """
    if cfg.get('emb_source', 'tensor') == 'tensor':
        users_embeddings = torch.load(cfg['users_emb_file'], weights_only=True)
        movies_embeddings = torch.load(cfg['movies_emb_file'], weights_only=True)
        return users_embeddings, movies_embeddings

    # encoder_state_dict case
    from rating_predictor_afinv2_finetune_ae import Encoder

    n_users = train_rating_matrix.shape[0]
    n_movies = train_rating_matrix.shape[1]
    ed = cfg['encoder_embedding_dim']
    do = cfg['encoder_dropout']

    users_encoder = Encoder(input_dim=n_movies, embedding_dim=ed, dropout=do)
    movies_encoder = Encoder(input_dim=n_users, embedding_dim=ed, dropout=do)

    users_state = torch.load(cfg['users_emb_file'], weights_only=True, map_location='cpu')
    movies_state = torch.load(cfg['movies_emb_file'], weights_only=True, map_location='cpu')
    users_encoder.load_state_dict(users_state)
    movies_encoder.load_state_dict(movies_state)
    users_encoder.to(device).eval()
    movies_encoder.to(device).eval()

    trainval_matrix = (train_rating_matrix + val_rating_matrix).to(torch.float32).to(device)

    with torch.no_grad():
        users_embeddings = users_encoder(trainval_matrix).cpu()
        movies_embeddings = movies_encoder(trainval_matrix.T).cpu()

    return users_embeddings, movies_embeddings


# ---------------------------------------------------------------------------
# Per-variant ablation run
# ---------------------------------------------------------------------------

def run_ablation(variant_name, cfg, device):
    out_dir = os.path.join(OUT_DIR, variant_name)
    os.makedirs(out_dir, exist_ok=True)

    train_df, val_df, test_df, \
    train_rating_matrix, val_rating_matrix, test_rating_matrix, \
    users_features, movies_features = load_dataset(
        MOVIE_LENS_1M_DATASET_PATH, val_size=0.15
    )

    users_embeddings, movies_embeddings = maybe_load_encoders_and_embed(
        cfg, train_rating_matrix, val_rating_matrix, device
    )

    model = load_model(cfg, users_embeddings, movies_embeddings,
                        users_features, movies_features, device)

    test_ds = InteractionDataset(test_df, users_embeddings, movies_embeddings,
                                  users_features, movies_features)
    test_loader = DataLoader(test_ds, batch_size=8192, shuffle=False)

    def run_pass(zero_branch_idx):
        preds_all, targets_all = [], []
        with torch.no_grad():
            for u_emb, m_emb, u_feat, m_feat, y in test_loader:
                u_emb, m_emb = u_emb.to(device), m_emb.to(device)
                u_feat, m_feat = u_feat.to(device), m_feat.to(device)
                y_hat, _ = forward_with_branch_zeroed(
                    model, u_emb, m_emb, u_feat, m_feat, zero_branch_idx
                )
                preds_all.append(y_hat.cpu().numpy())
                targets_all.append(y.numpy())
        preds = np.concatenate(preds_all)
        targets = np.concatenate(targets_all)
        rmse = root_mean_squared_error(targets, preds)
        mae = mean_absolute_error(targets, preds)
        return rmse, mae

    baseline_rmse, baseline_mae = run_pass(zero_branch_idx=None)
    print(f'\n[{cfg["label"]}] Baseline (unablated) test RMSE: {baseline_rmse:.4f}  MAE: {baseline_mae:.4f}')

    rows = []
    for i, name in enumerate(BRANCH_NAMES):
        rmse_i, mae_i = run_pass(zero_branch_idx=i)
        delta_rmse = rmse_i - baseline_rmse
        delta_mae = mae_i - baseline_mae
        pct_rmse = 100.0 * delta_rmse / baseline_rmse
        print(f'[{cfg["label"]}] Zero branch {i+1} ({name}): '
              f'RMSE={rmse_i:.4f} (Δ={delta_rmse:+.4f}, {pct_rmse:+.2f}%)  '
              f'MAE={mae_i:.4f} (Δ={delta_mae:+.4f})')
        rows.append({
            'variant': cfg['label'],
            'branch_idx': i + 1,
            'branch_name': name,
            'baseline_rmse': baseline_rmse,
            'ablated_rmse': rmse_i,
            'delta_rmse': delta_rmse,
            'pct_delta_rmse': pct_rmse,
            'baseline_mae': baseline_mae,
            'ablated_mae': mae_i,
            'delta_mae': delta_mae,
        })

    result_df = pd.DataFrame(rows)
    result_df.to_csv(os.path.join(out_dir, 'branch_zeroing_ablation.csv'), index=False, float_format='%.4f')
    print(f'[{cfg["label"]}] Wrote branch_zeroing_ablation.csv\n')
    return result_df


# ---------------------------------------------------------------------------
# Cross-variant comparison plot
# ---------------------------------------------------------------------------

def compare_ablations(all_ablations):
    merged = pd.concat(all_ablations.values(), ignore_index=True)
    merged.to_csv(os.path.join(OUT_DIR, 'branch_zeroing_comparison.csv'), index=False, float_format='%.4f')

    labels = [cfg['label'] for cfg in
              (RUN_CONFIGS[v] for v in all_ablations.keys())]
    x = np.arange(N_BRANCHES)
    width = 0.8 / max(len(labels), 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (variant_name, df) in enumerate(all_ablations.items()):
        label = RUN_CONFIGS[variant_name]['label']
        df_sorted = df.sort_values('branch_idx')
        ax.bar(x + i * width, df_sorted['pct_delta_rmse'].values, width, label=label)
    ax.axhline(0, color='black', linewidth=0.8)
    ax.set_xticks(x + width * (len(labels) - 1) / 2)
    ax.set_xticklabels(BRANCH_NAMES, rotation=20, ha='right', fontsize=8)
    ax.set_ylabel('RMSE degradation when branch zeroed (%)')
    # ax.set_title('AFINca: branch-zeroing')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'branch_zeroing_comparison.png'), dpi=150)
    plt.close()
    print('Saved branch_zeroing_comparison.png')
    print('\n' + '=' * 60)
    print('BRANCH-ZEROING ABLATION (AFINca) -- FROZEN vs FINE-TUNED')
    print('=' * 60)
    print(merged.to_string(index=False))


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    all_ablations = {}
    for variant_name, cfg in RUN_CONFIGS.items():
        print(f'\n{"#" * 70}\nBranch-zeroing ablation: {cfg["label"]}\n{"#" * 70}')
        try:
            all_ablations[variant_name] = run_ablation(variant_name, cfg, device)
        except FileNotFoundError as e:
            print(f'  ! Skipping {cfg["label"]}: missing file ({e}).')

    if len(all_ablations) >= 2:
        compare_ablations(all_ablations)
    else:
        print('\nOnly one variant ran successfully -- skipping cross-variant comparison.')

    print(f'\nAll outputs written to ./{OUT_DIR}/')


if __name__ == '__main__':
    main()
