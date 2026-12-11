import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# ===================== Graph utils =====================

def make_random_digraph(num_nodes=20, edge_prob=0.1, seed=0):
    rng = np.random.default_rng(seed)
    while True:
        G = nx.DiGraph()
        G.add_nodes_from(range(num_nodes))
        for i in range(num_nodes):
            for j in range(num_nodes):
                if rng.random() < edge_prob:
                    G.add_edge(i, j)

        # ensure all nodes are reachable from root=0
        reachable = nx.descendants(G, 0) | {0}
        if len(reachable) == num_nodes:
            return G

def compute_shortest_paths(G):
    return dict(nx.all_pairs_shortest_path_length(G))

def shortest_revisitation_lengths(G, shortest_paths):
    revisitation = {}
    for u in G.nodes:
        if G.has_edge(u, u):  # self-loop
            revisitation[u] = 1
        else:
            best = np.inf
            for v in G.successors(u):
                if u in shortest_paths[v]:
                    best = min(best, 1 + shortest_paths[v][u])
            revisitation[u] = best
    return revisitation

def sample_trajectory(G, max_len=100, seed=None):
    rng = np.random.default_rng(seed)
    traj = [0]  # always start at node 0
    for _ in range(max_len - 1):
        cur = traj[-1]
        neighbors = list(G.successors(cur))
        if not neighbors:
            break
        nxt = rng.choice(neighbors)
        traj.append(nxt)
    return traj

# ===================== Dataset =====================

class TripleDataset(torch.utils.data.Dataset):
    def __init__(self, trajectories, shortest_paths, revisitation_lengths,
                 num_samples=10000, rng=None):
        self.rng = np.random.default_rng(rng)
        self.samples = []
        for traj in trajectories:
            L = len(traj)
            if L < 3:
                continue
            for _ in range(num_samples // len(trajectories)):
                i = self.rng.integers(0, L - 2)
                j = self.rng.integers(i + 1, L - 1)
                k = self.rng.integers(j + 1, L)
                s1, s2, s3 = traj[i], traj[j], traj[k]
                s1t = traj[i+1]
                d1 = j - i
                d2 = k - j

                if s1 == s3:
                    ground_truth = revisitation_lengths[s1]
                else:
                    ground_truth = shortest_paths[s1].get(s3, np.inf)

                self.samples.append((s1, s1t, s2, s3, d1, d2, ground_truth))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s1, s1t, s2, s3, d1, d2, ground_truth = self.samples[idx]
        return {
            "s1": torch.tensor(s1, dtype=torch.long),
            "s1t": torch.tensor(s1t, dtype=torch.long),
            "s2": torch.tensor(s2, dtype=torch.long),
            "s3": torch.tensor(s3, dtype=torch.long),
            "d1": torch.tensor(d1, dtype=torch.long),
            "d2": torch.tensor(d2, dtype=torch.long),
            "ground_truth": torch.tensor(ground_truth, dtype=torch.float),
        }

# ===================== Model =====================

class DistanceModel(nn.Module):
    def __init__(self, num_nodes, emb_dim=32, hidden_dim=64):
        super().__init__()
        self.emb = nn.Embedding(num_nodes, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(2 * emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus()
        )

    def forward(self, s):
        return self.emb(s)

    def dist(self, e1, e2):
        pair = torch.cat([e1, e2], dim=-1)
        return self.mlp(pair).squeeze(-1)

# ===================== Loss =====================

def balloon_loss(model, batch, eps=0.2):
    e1 = model(batch["s1"])
    e1t = model(batch["s1t"])
    e2 = model(batch["s2"])
    e3 = model(batch["s3"])

    d1 = batch["d1"].float()
    d2 = batch["d2"].float()
    gt = batch["ground_truth"]

    d13 = model.dist(e1, e3)
    d12 = model.dist(e1, e2)
    d23 = model.dist(e2, e3)

    cons = torch.min(d1, d12) + torch.min(d2, d23)  + eps
    cons = torch.min(cons, d1 + d2) #if we have no distance estimate in here, the constraint is exact
    target = torch.min(d13 + eps, cons).detach()
    loss = (d13 - target) ** 2

    # anchor: one-step transitions should have distance ~1
    d1t = model.dist(e1, e1t)
    loss += (d1t - 1) ** 2

    triangle =  torch.relu(d13 - (d12 + d23))
    # print(triangle) <- does have some non-zero values
    # triangle: d13 <= d12 + d23
    loss += triangle ** 2

    return loss.mean(), d13, gt

# ===================== Training =====================

def eval_and_plot(model, loader, device="cuda", epoch=0):
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            e1 = model(batch["s1"])
            e3 = model(batch["s3"])
            d13 = model.dist(e1, e3)
            preds.append(d13.cpu())
            gts.append(batch["ground_truth"].cpu())
    preds = torch.cat(preds).numpy()
    gts = torch.cat(gts).numpy()

    # Histogram: predicted vs ground truth distributions
    plt.figure(figsize=(8,4))
    bins = np.linspace(0, np.nanmax(gts[gts < np.inf]) + 1, 30)
    plt.hist(gts[np.isfinite(gts)], bins=bins, alpha=0.5, label="Ground Truth")
    plt.hist(preds, bins=bins, alpha=0.5, label="Predicted")
    plt.xlabel("Distance")
    plt.ylabel("Frequency")
    #make y axis log scale
    plt.yscale("log")
    plt.title(f"Epoch {epoch} — Distance Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"hist.png")
    plt.close()

    # Histogram: absolute error distribution
    mask = np.isfinite(gts)
    errors = np.abs(preds[mask] - gts[mask])
    plt.figure(figsize=(8,4))
    bins = np.linspace(0, np.max(errors)+1, 30)
    plt.hist(errors, bins=bins, alpha=0.7, color="red")
    plt.xlabel("Absolute Error |pred - gt|")
    plt.ylabel("Frequency")
    #make y axis log scale
    plt.yscale("log")
    plt.title(f"Epoch {epoch} — Error Distribution")
    plt.tight_layout()
    plt.savefig(f"err_hist.png")
    plt.close()

    model.train()


def train(model, loader, num_epochs=10, lr=1e-3, device="cuda"):
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        total_loss, total_mae, count = 0.0, 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad()
            loss, d13_pred, gt = balloon_loss(model, batch, eps = (1.0 - epoch / num_epochs) * 0.5 + 0.001)
            loss.backward()
            opt.step()

            total_loss += loss.item() * batch["s1"].size(0)
            err = torch.abs(d13_pred - gt).mean().item()
            total_mae += err * batch["s1"].size(0)
            count += batch["s1"].size(0)

        print(f"Epoch {epoch:02d} | Loss {total_loss/count:.4f} | MAE {total_mae/count:.4f}")
        eval_and_plot(model, loader, device=device, epoch=epoch)

# ===================== Run Example =====================

if __name__ == "__main__":
    G = make_random_digraph(num_nodes=30, edge_prob=0.05, seed=42)
    shortest_paths = compute_shortest_paths(G)
    revisitation_lengths = shortest_revisitation_lengths(G, shortest_paths)

    trajectories = [sample_trajectory(G, max_len=100, seed=i) for i in range(200)]
    dataset = TripleDataset(trajectories, shortest_paths, revisitation_lengths, num_samples=5000)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = DistanceModel(num_nodes=30, emb_dim=16, hidden_dim=128)
    train(model, loader, num_epochs=100, lr=1e-3, device="cuda" if torch.cuda.is_available() else "cpu")
