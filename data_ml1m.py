#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split


def load_stats(dataset_path):
    users_df = pd.read_table(os.path.join(dataset_path, 'users.dat'), sep='::',
                              engine='python', header=None,
                              names=['user_id','gender','age','occupation','zip_code'],
                              encoding='latin-1')
    movies_df = pd.read_table(os.path.join(dataset_path, 'movies.dat'), sep='::',
                               engine='python', header=None,
                               names=['movie_id','title','genres'],
                               encoding='latin-1')
    return {'users': users_df['user_id'].max(), 'items': movies_df['movie_id'].max()}


def load_users_dataset(dataset_path):
    users_df = pd.read_table(os.path.join(dataset_path, 'users.dat'), sep='::',
                              engine='python', header=None,
                              names=['user_id','gender','age','occupation','zip_code'],
                              encoding='latin-1').set_index('user_id').drop('zip_code', axis=1)
    return users_df


def vectorize_users_dataset(users_df):
    # ML-1M ages are already bucketed: 1,18,25,35,45,50,56
    age_buckets = [1,18,25,35,45,50,56]
    age_map = {a:i for i,a in enumerate(age_buckets)}
    age_categorical = users_df['age'].map(age_map).to_numpy()
    age_categorical = torch.from_numpy(age_categorical)
    age_categorical = nn.functional.one_hot(age_categorical, num_classes=len(age_buckets))

    gender_categorical = users_df['gender'].apply(lambda x: 0 if x=='M' else 1).to_numpy()
    gender_categorical = torch.from_numpy(gender_categorical).reshape(-1,1)

    # occupation is already 0-20 numeric code in ML-1M
    occupation_categorical = torch.from_numpy(users_df['occupation'].to_numpy())
    occupation_categorical = nn.functional.one_hot(occupation_categorical, num_classes=21)

    users_features_tensor = torch.concat(
        (gender_categorical, age_categorical, occupation_categorical), dim=1)
    return users_features_tensor


GENRE_LIST = ['Action','Adventure','Animation',"Children's",'Comedy','Crime',
              'Documentary','Drama','Fantasy','Film-Noir','Horror','Musical',
              'Mystery','Romance','Sci-Fi','Thriller','War','Western']

def load_movies_features(dataset_path):
    movies_df = pd.read_table(os.path.join(dataset_path, 'movies.dat'), sep='::',
                               engine='python', header=None,
                               names=['movie_id','title','genres'],
                               encoding='latin-1').set_index('movie_id')
    # extract year from "Title (YYYY)"
    movies_df['release date'] = movies_df['title'].apply(
        lambda x: int(x.strip()[-5:-1]))
    return movies_df


def vectorize_movie_dataset_1m(movies_df):
    year_categories = [1900, 1920, 1940, 1960, 1980, 2000, 2020]
    date_categorical = pd.cut(movies_df['release date'], bins=year_categories,
                               labels=list(range(0, len(year_categories)-1)))
    # Fill NaN bins from gap rows (non-contiguous movie IDs) with 0
    date_categorical = date_categorical.fillna(0).to_numpy().astype(np.int64)
    date_categorical = torch.from_numpy(date_categorical)
    movies_year_tensor = nn.functional.one_hot(date_categorical, num_classes=len(year_categories)-1)

    genre_matrix = np.zeros((len(movies_df), len(GENRE_LIST)), dtype=np.int64)
    for i, genres in enumerate(movies_df['genres']):
        if isinstance(genres, str):  # skip gap rows filled with NaN
            for g in genres.split('|'):
                if g in GENRE_LIST:
                    genre_matrix[i, GENRE_LIST.index(g)] = 1
    movies_genre_tensor = torch.from_numpy(genre_matrix)

    return torch.concat((movies_year_tensor, movies_genre_tensor), dim=1)


def load_dataset(dataset_path, val_size=0.1, test_size=0.1):
    stats = load_stats(dataset_path)

    users_df = load_users_dataset(dataset_path)
    users_features = vectorize_users_dataset(users_df)

    movies_df = load_movies_features(dataset_path)
    
    # Reindex to cover all IDs 1..max, filling gaps with zeros
    # so movies_features[i] aligns with rating matrix column i
    full_index = pd.RangeIndex(1, stats['items'] + 1)
    movies_df = movies_df.reindex(full_index)
    movies_df['release date'] = movies_df['release date'].fillna(movies_df['release date'].mode()[0])
    movies_df['genres'] = movies_df['genres'].fillna('')
    
    movies_features = vectorize_movie_dataset_1m(movies_df)

    ratings_df = pd.read_table(os.path.join(dataset_path, 'ratings.dat'), sep='::',
                                engine='python', header=None,
                                names=['user_id','movie_id','rating','timestamp']).drop('timestamp', axis=1)

    # 0-index ids
    ratings_df['user_id'] -= 1
    ratings_df['movie_id'] -= 1

    train_df, test_df = train_test_split(ratings_df, test_size=test_size, shuffle=True, random_state=42)
    train_df, val_df = train_test_split(train_df, test_size=val_size, shuffle=True, random_state=42)

    n_users = stats['users']
    n_items = stats['items']

    train_rating_matrix = np.zeros((n_users, n_items))
    train_rating_matrix[train_df['user_id'].values, train_df['movie_id'].values] = train_df['rating'].values

    val_rating_matrix = np.zeros((n_users, n_items))
    val_rating_matrix[val_df['user_id'].values, val_df['movie_id'].values] = val_df['rating'].values

    test_rating_matrix = np.zeros((n_users, n_items))
    test_rating_matrix[test_df['user_id'].values, test_df['movie_id'].values] = test_df['rating'].values

    train_rating_matrix, val_rating_matrix, test_rating_matrix = (
        torch.from_numpy(train_rating_matrix),
        torch.from_numpy(val_rating_matrix),
        torch.from_numpy(test_rating_matrix)
    )

    return train_df, val_df, test_df, train_rating_matrix, val_rating_matrix, test_rating_matrix, users_features, movies_features