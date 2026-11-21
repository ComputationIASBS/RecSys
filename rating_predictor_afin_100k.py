"""
ML-100k (u1 split) entry point for AFIN.

Reuses everything from rating_predictor_afin.py (model class, train(),
Tee) unmodified via import — only the data source and grid-search entry
point differ, so architecture/training-loop code stays single-sourced.

Run this from the same directory as rating_predictor_afin.py (i.e. drop
it into your project root, e.g. /home/sina/Desktop/RecsysPaper/).

Before running: make sure you've generated 100k embeddings first with
train_attention_autoencoder_100k.py, and that the paths below point at
the resulting output_dir.

Note: model selected on best validation RMSE (early stopping); MAE is
reported on that same checkpoint, not separately optimised.
"""

import sys
import torch
import pandas as pd
from sklearn.model_selection import ParameterGrid
from tqdm import tqdm
import gc

from rating_predictor_afin import train, Tee   # reuse model + train loop as-is
from data_100k import load_dataset             # 100k loader
from settings import MOVIE_LENS_100k_DATASET_PATH

SPLIT = 1
OUT_DIR = f'100k_u{SPLIT}/afin'
import os
os.makedirs(OUT_DIR, exist_ok=True)

sys.stdout = Tee(f'{OUT_DIR}/afin_grid_search_log.txt')
print(f'Logging to {OUT_DIR}/afin_grid_search_log.txt')
print('Note: model selected on best validation RMSE (early stopping); '
      'MAE is reported on that same checkpoint, not separately optimised.')

# point these at whatever output_dir train_attention_autoencoder_100k.py used
users_embeddings_file  = '100k_u1_do5best/users_embeddings_attention_autoencoder_64.pt'
movies_embeddings_file = '100k_u1_do5best/movies_embeddings_attention_autoencoder_64.pt'

users_embeddings  = torch.load(users_embeddings_file,  weights_only=True).cpu()
movies_embeddings = torch.load(movies_embeddings_file, weights_only=True).cpu()

train_df, val_df, test_df, \
train_rating_matrix, val_rating_matrix, test_rating_matrix, \
users_features, movies_features = load_dataset(
    MOVIE_LENS_100k_DATASET_PATH, split=SPLIT, val_size=0.15
)

# 100k is ~10x smaller than 1M — start from a smaller/faster grid than
# your 1M search to sanity-check things before scaling up, then widen.
param_grid = {
    'interaction_dim': [128, 256],
    'hidden_dim':      [64, 128],
    'n_hidden':        [2, 3],
    'dropout':         [0.2, 0.3],
    'lr':              [3e-4, 5e-4],
    'weight_decay':    [1e-1],
}

FIXED = dict(epochs=200, batch_size=4096, patience=20)  # smaller batch: 100k has far fewer rows
best_val_rmse  = float('inf')
best_test_rmse = None
best_test_mae  = None
best_params    = {}
best_model     = None
all_results    = []
param_list   = list(ParameterGrid(param_grid))
progress_bar = tqdm(total=len(param_list))
for params in param_list:
    progress_bar.update(1)
    print(f'\nTrying: {params}')
    model = None  # guard so `finally` never references an undefined name,
                  # regardless of what train() returns or raises
    try:
        model, history, test_rmse, test_mae = train(
            train_df, val_df, test_df,
            users_embeddings, movies_embeddings,
            users_features, movies_features,
            **params,
            **FIXED,
        )
        run_val_rmse = min(history['val_rmse'])
        all_results.append({
            **params,
            'val_rmse': run_val_rmse,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
        })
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
            torch.save(model.state_dict(), f'{OUT_DIR}/afin_best.pt')
            print('  * best weights saved.')
    except Exception as e:
        print(f'  ! run failed: {e}')
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
progress_bar.close()
print('\n' + '='*60)
print('GRID SEARCH COMPLETE (ML-100k, u1)')
print(f'Best val RMSE  : {best_val_rmse:.4f}')
print(f'Best test RMSE : {best_test_rmse:.4f}')
print(f'Best test MAE  : {best_test_mae:.4f}')
print('Best params    :')
for k, v in best_params.items():
    print(f'  {k}: {v}')
results_df = pd.DataFrame(all_results).sort_values('val_rmse')
print('\nAll runs (sorted by val RMSE):')
print(results_df.to_string(index=False))
results_df.to_csv(f'{OUT_DIR}/afin_grid_search_results.csv', index=False)
print(f'\nResults saved to {OUT_DIR}/afin_grid_search_results.csv')