"""GAIL discriminator from the notebook, ported to PyTorch."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import dense


class Discriminator(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.n_actions = env.action_space.n
        in_dim = env.observation_space.shape[0] + self.n_actions
        self.l1 = dense(in_dim, 20)
        self.l2 = dense(20, 20)
        self.l3 = dense(20, 20)
        self.prob = dense(20, 1)
        # tf.train.AdamOptimizer() defaults: lr 1e-3, eps 1e-8
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3, eps=1e-8)

    def forward(self, sa):
        h = F.leaky_relu(self.l1(sa), 0.2)  # tf.nn.leaky_relu default alpha is 0.2
        h = F.leaky_relu(self.l2(h), 0.2)
        h = F.leaky_relu(self.l3(h), 0.2)
        return torch.sigmoid(self.prob(h))

    def _state_action(self, states, actions):
        s = torch.as_tensor(np.asarray(states), dtype=torch.float32)
        a = torch.as_tensor(np.asarray(actions), dtype=torch.int64)
        one_hot_a = F.one_hot(a, self.n_actions).float()
        # Faithful to the notebook: the one-hot action is *replaced* by Gaussian
        # noise (mean 0.2, std 0.1, /1.2), so the discriminator never sees the action.
        one_hot_a = (torch.randn_like(one_hot_a) * 0.1 + 0.2) / 1.2
        return torch.cat([s, one_hot_a], dim=1)

    def train_dis(self, expert_s, expert_a, agent_s, agent_a):
        prob1 = self(self._state_action(expert_s, expert_a))
        prob2 = self(self._state_action(agent_s, agent_a))
        expert_loss = torch.log(prob1.clamp(0.01, 1)).mean()
        agent_loss = torch.log((1 - prob2).clamp(0.01, 1)).mean()
        loss = -(expert_loss + agent_loss)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def get_rewards(self, agent_s, agent_a):
        prob2 = self(self._state_action(agent_s, agent_a))
        return torch.log(prob2.clamp(1e-10, 1)).numpy()
