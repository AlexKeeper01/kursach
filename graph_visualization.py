from pyvis.network import Network
import torch

def visualize_interactive_graph(data, max_users=50, max_movies=100):
    net = Network(height="750px", width="100%", bgcolor="#ffffff", font_color="black")
    edge_index = data["user", "rates", "movie"].edge_index.cpu().numpy()

    users = set()
    movies = set()

    edges_to_draw = []

    for u, m in zip(edge_index[0], edge_index[1]):
        u = int(u)
        m = int(m)
        if len(users) < max_users:
            users.add(u)
        if len(movies) < max_movies:
            movies.add(m)
        if u in users and m in movies:
            edges_to_draw.append((u, m))

    for u in users:
        net.add_node(f"u{u}", label=f"User {u}", color="blue")

    for m in movies:
        net.add_node(f"m{m}", label=f"Movie {m}", color="green")

    for u, m in edges_to_draw:
        net.add_edge(f"u{u}", f"m{m}")

    net.force_atlas_2based()
    net.write_html("movielens_graph.html", open_browser=True)


loaded = torch.load("data/movielens_graph.pt", weights_only=False)
visualize_interactive_graph(loaded["data"])