import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import random
import re
from torch_geometric.nn import SAGEConv, to_hetero
from sklearn.metrics import roc_auc_score, average_precision_score


loaded = torch.load("data/movielens_graph.pt", weights_only=False)

data = loaded["data"]
user2idx = loaded["user2idx"]
movie2idx = loaded["movie2idx"]
movie_idx2id = {v: k for k, v in movie2idx.items()}
movies = loaded["movies"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = data.to(device)

EPOCH = 10

edge_index = data["user", "rates", "movie"].edge_index

num_edges = edge_index.size(1)
perm = torch.randperm(num_edges)
train_size = int(0.8 * num_edges)
train_edges = edge_index[:, perm[:train_size]]
test_edges = edge_index[:, perm[train_size:]]

class GNN(torch.nn.Module):
    def __init__(self, hidden_channels):
        super().__init__()
        self.conv1 = SAGEConv((-1, -1), hidden_channels)
        self.conv2 = SAGEConv((-1, -1), hidden_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


model = GNN(64)
model = to_hetero(model, data.metadata(), aggr="mean").to(device)

def predict(user_emb, movie_emb, edge_label_index):
    src = user_emb[edge_label_index[0]]
    dst = movie_emb[edge_label_index[1]]
    return (src * dst).sum(dim=-1)

optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

def train():
    model.train()
    optimizer.zero_grad()
    out = model(data.x_dict, data.edge_index_dict)

    user_emb = out["user"]
    movie_emb = out["movie"]

    pos_edge = train_edges
    pos_pred = predict(user_emb, movie_emb, pos_edge)

    num_users = data["user"].num_nodes
    num_movies = data["movie"].num_nodes

    neg_u = torch.randint(0, num_users, (pos_edge.size(1),), device=device)
    neg_m = torch.randint(0, num_movies, (pos_edge.size(1),), device=device)

    neg_edge = torch.stack([neg_u, neg_m], dim=0)
    neg_pred = predict(user_emb, movie_emb, neg_edge)

    loss = F.binary_cross_entropy_with_logits(
        torch.cat([pos_pred, neg_pred]),
        torch.cat([torch.ones_like(pos_pred), torch.zeros_like(neg_pred)])
    )

    loss.backward()
    optimizer.step()

    return loss.item()

@torch.no_grad()
def test():
    model.eval()
    out = model(data.x_dict, data.edge_index_dict)

    user_emb = out["user"]
    movie_emb = out["movie"]

    pos_edge = test_edges
    pos_pred = predict(user_emb, movie_emb, pos_edge)

    num_users = data["user"].num_nodes
    num_movies = data["movie"].num_nodes

    neg_u = torch.randint(0, num_users, (pos_edge.size(1),), device=device)
    neg_m = torch.randint(0, num_movies, (pos_edge.size(1),), device=device)

    neg_edge = torch.stack([neg_u, neg_m], dim=0)
    neg_pred = predict(user_emb, movie_emb, neg_edge)

    y_true = torch.cat([
        torch.ones(pos_pred.size(0)),
        torch.zeros(neg_pred.size(0))
    ]).cpu()

    y_score = torch.cat([pos_pred, neg_pred]).cpu()
    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    return auc, ap

train_losses = []
auc_list = []
ap_list = []

for epoch in range(1, EPOCH + 1):
    loss = train()
    auc, ap = test()
    train_losses.append(loss)
    auc_list.append(auc)
    ap_list.append(ap)
    print(f"Эпоха {epoch:02d} | Loss: {loss:.4f} | Area Under Curve: {auc:.4f} | Average Precision: {ap:.4f}")

epochs = range(1, EPOCH + 1)
plt.figure()
plt.plot(epochs, train_losses, label="Loss")
plt.plot(epochs, auc_list, label="Area Under Curve")
plt.plot(epochs, ap_list, label="Average Precision")
plt.xlabel("Эпоха")
plt.ylabel("Значение")
plt.title("Визуализация динамики обучения")
plt.legend()
plt.grid()
plt.show()

@torch.no_grad()
def recommend_for_user(user_id, k=10):
    model.eval()
    out = model(data.x_dict, data.edge_index_dict)
    user_emb = out["user"]
    movie_emb = out["movie"]
    scores = torch.matmul(movie_emb, user_emb[user_id])
    top_movies = torch.topk(scores, k).indices.cpu().numpy()
    return top_movies

def clean_title(title):
    match = re.search(r"\(\d{4}\)", title)
    year = match.group(0) if match else ""
    title_no_year = title.replace(year, "").strip()

    if ", The" in title_no_year:
        title_no_year = title_no_year.replace(", The", "")
        title_no_year = "The " + title_no_year

    elif ", A" in title_no_year:
        title_no_year = title_no_year.replace(", A", "")
        title_no_year = "A " + title_no_year

    elif ", An" in title_no_year:
        title_no_year = title_no_year.replace(", An", "")
        title_no_year = "An " + title_no_year

    return f"{title_no_year} {year}".strip()

def show_recommendations(user_id, k=5):
    recs = recommend_for_user(user_id, k)
    titles = []
    for m in recs:
        movie_id = movie_idx2id[m]
        title = movies[movies["movieId"] == movie_id]["title"].values[0]
        titles.append(clean_title(title))
    return titles

print("\n=== ТЕСТОВЫЕ РЕКОМЕНДАЦИИ ===")
for uid in [random.randint(0, 610), random.randint(0, 610), random.randint(0, 610)]:
    recs = show_recommendations(uid, k=5)
    print(f"Пользователь ID-{uid}: рекомендованные фильмы ->")
    for t in recs:
        print(" -", t)