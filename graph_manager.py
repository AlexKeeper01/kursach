import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from torch_geometric.data import HeteroData


ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")

user_ids = ratings["userId"].unique()
movie_ids = ratings["movieId"].unique()

user2idx = {u: i for i, u in enumerate(user_ids)}
movie2idx = {m: i for i, m in enumerate(movie_ids)}

num_users = len(user2idx)
num_movies = len(movie2idx)

movies = movies.copy()
movies["genres"] = movies["genres"].apply(lambda x: x.split("|"))

mlb = MultiLabelBinarizer()
genre_matrix = mlb.fit_transform(movies["genres"])

movie_features = np.zeros((num_movies, genre_matrix.shape[1]))

for i, row in movies.iterrows():
    m_id = row["movieId"]
    if m_id in movie2idx:
        movie_features[movie2idx[m_id]] = genre_matrix[i]

data = HeteroData()

data["user"].x = torch.randn(num_users, 64)
data["movie"].x = torch.tensor(movie_features, dtype=torch.float)

edge_index = []

for _, row in ratings.iterrows():
    u = user2idx[row["userId"]]
    m = movie2idx.get(row["movieId"])

    if m is not None:
        edge_index.append([u, m])

edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()

data["user", "rates", "movie"].edge_index = edge_index
data["movie", "rev_rates", "user"].edge_index = edge_index.flip(0)

torch.save({
    "data": data,
    "user2idx": user2idx,
    "movie2idx": movie2idx,
    "movies": movies
}, "data/movielens_graph.pt")

print(data)
print("Users:", num_users)
print("Movies:", num_movies)