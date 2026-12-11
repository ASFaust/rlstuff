import torch
import torch.nn as nn
import torch.nn.functional as F

class Embedder(nn.Module):
    def __init__(self, in_shape, embedding_dim):
        super().__init__()
        c, h, w = in_shape
        assert c == 4, "Expected input with 4 channels (stacked frames)"

        # convolutional layers
        self.conv1 = nn.Conv2d(c, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)

        # compute flattened size after convs
        with torch.no_grad():
            dummy = torch.zeros(1, *in_shape)
            y = self.conv1(dummy)
            y = self.conv2(y)
            y = self.conv3(y)
            n_flat = y.view(1, -1).size(1)

        # fully connected + attention
        self.fc1 = nn.Linear(n_flat, 512)
        self.fc2 = nn.Linear(512, 256)
        self.att2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, embedding_dim)
        self.silu = nn.SiLU()
        self.sigmoid = nn.Sigmoid()
        self.norm = nn.BatchNorm1d(embedding_dim, affine=False)

    def forward(self, state):
        x = (state.float() / 255.0).to(next(self.parameters()).device)

        # conv stack
        x = self.silu(self.conv1(x))
        x = self.silu(self.conv2(x))
        x = self.silu(self.conv3(x))
        x = x.view(x.size(0), -1)

        # fc + attention
        x = self.silu(self.fc1(x))
        x = self.silu(self.fc2(x))
        att = self.sigmoid(self.att2(x))
        x = x * att
        out = self.fc3(x)
        out = self.norm(out)
        return out


class TransitionModel(nn.Module):
    """
    Given an embedding and an action, predict the next embedding
    """
    def __init__(self, n_actions, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.n_actions = n_actions

        self.fc1 = nn.Linear(embedding_dim + n_actions, 512)
        self.fc2 = nn.Linear(512, 256)
        self.att2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, embedding_dim)
        self.silu = nn.SiLU()
        self.sigmoid = nn.Sigmoid()
        self.norm = nn.BatchNorm1d(embedding_dim, affine=False)

    def forward(self, emb, action):
        action = action.squeeze(-1)
        action_onehot = F.one_hot(action, num_classes=self.n_actions).float()
        x = torch.cat([emb, action_onehot], dim=1)

        x = self.silu(self.fc1(x))
        x = self.silu(self.fc2(x))
        att = self.sigmoid(self.att2(x))
        x = x * att
        x = self.fc3(x)
        return self.norm(x)


class DistanceFunction(nn.Module):
    """
    Given two embeddings, predict a scalar distance
    """
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.fc1 = nn.Linear(2 * embedding_dim, 512)
        self.fc2 = nn.Linear(512, 256)
        self.att2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 2)
        self.silu = nn.SiLU()
        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus()

    def forward(self, emb1, emb2):
        x = torch.cat([emb1, emb2], dim=1)

        x = self.silu(self.fc1(x))
        x = self.silu(self.fc2(x))
        att = self.sigmoid(self.att2(x))
        x = x * att
        x = self.fc3(x)

        min_dist, max_dist = self.softplus(x.squeeze(-1)).split(1, dim=-1)
        return min_dist.squeeze(-1), max_dist.squeeze(-1)


class RewardModel(nn.Module):
    """
    Given two embeddings, predict sum of rewards between them (min and max)
    """
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.fc1 = nn.Linear(embedding_dim * 2, 256)
        self.fc2 = nn.Linear(256, 128)
        self.att2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 2)
        self.silu = nn.SiLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, emb1, emb2):
        x = torch.cat([emb1, emb2], dim=1)

        x = self.silu(self.fc1(x))
        x = self.silu(self.fc2(x))
        att = self.sigmoid(self.att2(x))
        x = x * att
        x = self.fc3(x)

        min_r, max_r = x.squeeze(-1).split(1, dim=-1)
        return min_r.squeeze(-1), max_r.squeeze(-1)

class ValueModel(nn.Module):
    """
    Given an embedding and a distance, predict the mean rewards encountered within that distance
    """
    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.fc1 = nn.Linear(embedding_dim + 1, 256)
        self.fc2 = nn.Linear(256, 128)
        self.att2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 2)
        self.silu = nn.SiLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, emb, dist):
        x = torch.cat([emb, dist.unsqueeze(-1)], dim=1)

        x = self.silu(self.fc1(x))
        x = self.silu(self.fc2(x))
        att = self.sigmoid(self.att2(x))
        x = x * att
        x = self.fc3(x)

        return x