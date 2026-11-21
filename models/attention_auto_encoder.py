import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionAutoEncoder(nn.Module):
    def __init__(self, input_dim, embedding_dim=64, dropout=0.5, users_features=None):
        super(AttentionAutoEncoder, self).__init__()
        self.input_dim = input_dim
        self.dropout = dropout
        self.users_features = users_features
        self.embedding_dim = embedding_dim

        # Fix #6: attention now keys off [side_features ; collaborative_embedding],
        # not side features alone, so the similarity graph is collaborative-aware
        # rather than fixed purely by demographics/genre. (CA-AE-D: detached)
        attn_input_dim = users_features.size(1) + embedding_dim
        self.fc1_attention = nn.Linear(attn_input_dim, embedding_dim * 2, bias=True)
        self.fc2_attention = nn.Linear(attn_input_dim, embedding_dim * 2, bias=True)

        self.layer_norm = nn.LayerNorm(embedding_dim)
        self.alpha = nn.Parameter(torch.Tensor([0.5]))

        self.encoder = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(input_dim, embedding_dim * 2),
            nn.LeakyReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LeakyReLU()
            )

        # Fix #3: removed final LeakyReLU. Ratings are a continuous regression
        # target (~1-5, masked to observed entries in the loss); clamping the
        # output through a leaky-ReLU serves no principled purpose and only
        # adds an unnecessary gradient discontinuity at the output layer.
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.LeakyReLU(),
            nn.Linear(embedding_dim * 2, input_dim)
            )

    def forward(self, x):
        encoded = self.encoder(x)

        # Fix #6: build attention input from side features + collaborative embedding.
        # encoded is detached here (CA-AE-D) so the attention graph is informed by
        # the collaborative signal without letting attention gradients directly
        # reshape the encoder's own embedding space.
        attn_input = torch.cat([self.users_features, encoded.detach()], dim=1)

        users_features_1 = self.fc1_attention(attn_input)
        users_features_2 = self.fc2_attention(attn_input)

        # Fix #2: epsilon-safe normalization instead of raw division by norm,
        # avoids NaNs when a row's projection is (near-)zero.
        users_features_1 = F.normalize(users_features_1, dim=1, eps=1e-8)
        users_features_2 = F.normalize(users_features_2, dim=1, eps=1e-8)

        # Fix #1: scale by sqrt(d_k) before softmax, standard scaled dot-product
        # attention, prevents softmax saturation/collapse to near-one-hot as
        # embedding_dim grows.
        d_k = users_features_1.size(1)
        sim_matrix = (users_features_1 @ users_features_2.T) / (d_k ** 0.5)
        sim_matrix = torch.softmax(sim_matrix, dim=1)

        encoded_hat = sim_matrix @ encoded

        encoded = self.alpha * encoded_hat + (1 - self.alpha) * encoded
        encoded = self.layer_norm(encoded)
        decoded = self.decoder(encoded)

        return decoded
