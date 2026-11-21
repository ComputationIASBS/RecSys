from data_ml1m import load_dataset
from settings import MOVIE_LENS_1M_DATASET_PATH
from models import AttentionAutoEncoder
import torch
from helper import masked_rmse_loss
from torch.optim import AdamW
import copy
import os
import sys
import json
import random
import numpy as np
import matplotlib.pyplot as plt


class Tee:
    """Mirrors stdout to both the console and a log file."""
    def __init__(self, filepath, mode='a'):
        self.terminal = sys.stdout
        self.log = open(filepath, mode)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()  # write immediately, so log isn't lost on crash

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


# setting parameters
DO = 0.5
do = int(DO*10)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
epochs = 1000

ED_LIST = [128]

SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# Fix #3: ensure output directory exists before any savefig/torch.save calls
output_dir = f"1mdo{do}best"
os.makedirs(output_dir, exist_ok=True)

# redirect stdout to console + log file for the whole sweep
log_path = f"{output_dir}/attae_sweep_log.txt"
tee = Tee(log_path, mode='a')
sys.stdout = tee

print(device)

# trackers for the final ED vs test RMSE plot
ed_vs_test_rmse_movies = []
ed_vs_test_rmse_users = []

for ED in ED_LIST:
    print(f"\n=== Training with ED={ED} ===\n")

    # seed before data loading/splitting, so the train/val split is identical
    # across every ED in the sweep — isolates ED as the only varying factor
    set_seed()

    # Movies

    # loading data
    train_df,\
    val_df,\
    test_df,\
    train_rating_matrix,\
    val_rating_matrix,\
    test_rating_matrix,\
    users_features,\
    movies_features = load_dataset(MOVIE_LENS_1M_DATASET_PATH,
                                   val_size=0.15)

    train_rating_matrix = train_rating_matrix.to(torch.float32).to(device)
    val_rating_matrix = val_rating_matrix.to(torch.float32).to(device)
    test_rating_matrix = test_rating_matrix.to(torch.float32).to(device)

    # seed again immediately before model construction
    set_seed()

    # training attention autoencoder
    model = AttentionAutoEncoder(users_features.size(0),
                                 embedding_dim=ED,
                                 dropout=DO,
                                 users_features=movies_features.to(torch.float32).to(device)).to(device)
    optimizer = AdamW(model.parameters(),
                      lr=1e-3,
                      weight_decay=1e-5)
    history: dict = {
        'train_loss':[],
        'val_loss': []
        }
    best_val_loss = float('inf')
    best_epoch = 0
    best_weights = None

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        optimizer.zero_grad()
        x_pred = model(train_rating_matrix.T)
        loss = masked_rmse_loss(train_rating_matrix.T, x_pred)
        loss.backward()
        optimizer.step()
        running_loss = loss.item()

        model.eval()
        x_pred = model(train_rating_matrix.T + val_rating_matrix.T)
        val_running_loss = masked_rmse_loss(val_rating_matrix.T, x_pred).item()

        if val_running_loss <= best_val_loss:
            best_val_loss = val_running_loss
            best_epoch = epoch+1
            best_weights = copy.deepcopy(model.state_dict())
            print('best weights updated...')
        history['train_loss'].append(running_loss)
        history['val_loss'].append(val_running_loss)

        print(f'[ED={ED}][{epoch+1}/{epochs}] loss:{running_loss:.4f}, val_loss: {val_running_loss:.4f}, best_loss: {best_val_loss:.4f}')

    print(f"\n[ED={ED}] Movies best epoch: {best_epoch}, best val RMSE: {best_val_loss:.4f}\n")

    # Plot train and validation loss
    plt.figure()
    plt.plot(list(range(len(history['train_loss']))),
             history['train_loss'],
             label='Train Loss')
    plt.plot(list(range(len(history['val_loss']))),
             history['val_loss'],
             label='Validation Loss')

    min_val_loss_idx = history['val_loss'].index(min(history['val_loss']))
    plt.scatter(min_val_loss_idx,
                history['val_loss'][min_val_loss_idx],
                color='red',
                label='Best Validation Loss')

    plt.annotate(
        f"Epoch: {min_val_loss_idx},\n RMSE Loss: {history['val_loss'][min_val_loss_idx]:.3f}",
        (min_val_loss_idx, history['val_loss'][min_val_loss_idx]),
        textcoords="offset points",
        xytext=(15, 25),
        ha='center',
        arrowprops=dict(arrowstyle="->", color='black')
    )

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title(f'Attention Auto Encoder Movies Embedings RMSE Loss (ED={ED})')
    plt.savefig(f"{output_dir}/attae movies rmse ed{ED}", dpi=500)
    plt.show()
    plt.close()

    # Fix #1: reload best checkpoint before extracting embeddings
    model.load_state_dict(best_weights)

    # extracting movies embeddings
    train_rating_matrix_combined = train_rating_matrix + val_rating_matrix

    # test-set evaluation (movies)
    model.eval()
    with torch.no_grad():
        x_pred = model(train_rating_matrix_combined.T)
        test_rmse_movies = masked_rmse_loss(test_rating_matrix.T, x_pred).item()
    print(f"[ED={ED}] Movies test RMSE: {test_rmse_movies:.4f}\n")
    ed_vs_test_rmse_movies.append((ED, test_rmse_movies))

    with torch.no_grad():
        movies_embeddings = model.encoder(train_rating_matrix_combined.T)

    torch.save(movies_embeddings, f"{output_dir}/movies_embeddings_attention_autoencoder_{ED}.pt")
    torch.save(model.encoder.state_dict(), f"{output_dir}/movies_encoder_state_{ED}.pt")
    # Users

    # seed again before the second model's construction
    set_seed()

    # training attention autoencoder
    model = AttentionAutoEncoder(movies_features.size(0), embedding_dim=ED, dropout=DO, users_features=users_features.to(torch.float32).to(device)).to(device)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    history: dict = {
        'train_loss':[],
        'val_loss': [],
        'best_val_loss': []
        }
    best_val_loss = float('inf')
    best_epoch = 0
    best_weights = None

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        optimizer.zero_grad()
        x_pred = model(train_rating_matrix)
        loss = masked_rmse_loss(train_rating_matrix, x_pred)
        loss.backward()
        optimizer.step()
        running_loss = loss.item()

        model.eval()
        x_pred = model(val_rating_matrix + train_rating_matrix)
        val_running_loss = masked_rmse_loss(val_rating_matrix, x_pred).item()

        if val_running_loss <= best_val_loss:
            best_val_loss = val_running_loss
            best_epoch = epoch+1
            history['best_val_loss'].append((best_epoch, best_val_loss))
            best_weights = copy.deepcopy(model.state_dict())
            print('best weights updated...')
        history['train_loss'].append(running_loss)
        history['val_loss'].append(val_running_loss)

        print(f'[ED={ED}][{epoch+1}/{epochs}] loss:{running_loss:.4f}, val_loss: {val_running_loss:.4f}, best_loss: {best_val_loss:.4f}')

    print(f"\n[ED={ED}] Users best epoch: {best_epoch}, best val RMSE: {best_val_loss:.4f}\n")

    # Plot train and validation loss
    plt.figure()
    plt.plot(list(range(len(history['train_loss']))), history['train_loss'], label='Train Loss')
    plt.plot(list(range(len(history['val_loss']))), history['val_loss'], label='Validation Loss')

    min_val_loss_idx = history['val_loss'].index(min(history['val_loss']))
    plt.scatter(min_val_loss_idx, history['val_loss'][min_val_loss_idx], color='red', label='Best Validation Loss')

    plt.annotate(
        f"Epoch: {min_val_loss_idx},\n RMSE Loss: {history['val_loss'][min_val_loss_idx]:.3f}",
        (min_val_loss_idx, history['val_loss'][min_val_loss_idx]),
        textcoords="offset points",
        xytext=(15, 25),
        ha='center',
        arrowprops=dict(arrowstyle="->", color='black')
    )

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title(f'Attention Auto Encoder Users Embedings RMSE Loss (ED={ED})')
    plt.savefig(f"{output_dir}/att users rmse ed{ED}", dpi=500)
    plt.show()
    plt.close()

    # Fix #1: reload best checkpoint before extracting embeddings
    model.load_state_dict(best_weights)

    # extracting users embeddings
    train_rating_matrix_combined = train_rating_matrix + val_rating_matrix

    # test-set evaluation (users)
    model.eval()
    with torch.no_grad():
        x_pred = model(train_rating_matrix_combined)
        test_rmse_users = masked_rmse_loss(test_rating_matrix, x_pred).item()
    print(f"[ED={ED}] Users test RMSE: {test_rmse_users:.4f}\n")
    ed_vs_test_rmse_users.append((ED, test_rmse_users))

    with torch.no_grad():
        users_embeddings = model.encoder(train_rating_matrix_combined)

    torch.save(users_embeddings, f"{output_dir}/users_embeddings_attention_autoencoder_{ED}.pt")
    torch.save(model.encoder.state_dict(), f"{output_dir}/users_encoder_state_{ED}.pt")
#ED vs Test RMSE summary (after full sweep)

ed_vs_test_rmse_movies.sort(key=lambda t: t[0])
ed_vs_test_rmse_users.sort(key=lambda t: t[0])

eds_m, rmses_m = zip(*ed_vs_test_rmse_movies)
eds_u, rmses_u = zip(*ed_vs_test_rmse_users)
# %%
plt.figure()

x_pos = list(range(len(eds_m)))  # equally spaced positions: 0, 1, 2, ...

plt.plot(x_pos, rmses_m, marker='o', label='Movies')
plt.plot(x_pos, rmses_u, marker='o', label='Users')

# annotate each point with its RMSE value
for x, y in zip(x_pos, rmses_m):
    plt.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                 xytext=(0, -30), ha='center', fontsize=8, color='tab:blue')

for x, y in zip(x_pos, rmses_u):
    plt.annotate(f"{y:.4f}", (x, y), textcoords="offset points",
                 xytext=(0, 20), ha='center', fontsize=8, color='tab:orange')

all_rmses = rmses_m + rmses_u
margin = 0.005  # adjust to taste
plt.ylim(min(all_rmses) - margin, max(all_rmses) + margin)
plt.xticks(x_pos, [str(ed) for ed in eds_m])  # label ticks with actual ED values

plt.xlabel('Latent Space Dimension')
plt.ylabel('Test RMSE')
plt.title('Test RMSE vs Latent Space Dimension')
plt.legend()

plt.grid(True, alpha=0.3)
plt.savefig(f"{output_dir}/test_rmse_vs_ed.png", dpi=500)
plt.show()
plt.close()
# %%
with open(f"{output_dir}/ed_vs_test_rmse.json", 'w') as f:
    json.dump({
        'movies': ed_vs_test_rmse_movies,
        'users': ed_vs_test_rmse_users
    }, f, indent=2)

print(f"\nSaved ED vs test RMSE summary to {output_dir}/ed_vs_test_rmse.json and {output_dir}/test_rmse_vs_ed.png\n")

# restore stdout and close the log file
sys.stdout = tee.terminal
tee.close()