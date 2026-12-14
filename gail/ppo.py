"""Actor-critic network and the hand-written PPO from the notebook, ported to PyTorch.

The math follows the TF1 graph line by line, including its quirks (see
PORTING.md); behavioural fixes are kept out of this file's port commit.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

from .common import dense


class A2C(nn.Module):
    """Separate critic (16-32-1) and actor (16-32-16-n, softmax) MLPs with tanh."""

    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.critic = nn.Sequential(dense(obs_dim, 16), nn.Tanh(), dense(16, 32), nn.Tanh(), dense(32, 1))
        self.actor = nn.Sequential(dense(obs_dim, 16), nn.Tanh(), dense(16, 32), nn.Tanh(),
                                   dense(32, 16), nn.Tanh(), dense(16, n_actions), nn.Softmax(dim=-1))

    def act_probs(self, x):
        return self.actor(x)

    def value(self, x):
        return self.critic(x)  # shape [N, 1], like the TF graph


class PPO:
    def __init__(self, env, eps=0.2, gamma=0.95, clip1=1, clip2=0.01, learning_rate=5e-5):
        self.eps = eps
        self.gamma = gamma
        self.clip1 = clip1  # value-loss coefficient
        self.clip2 = clip2  # entropy coefficient
        self.act_clip_max = 1
        self.act_clip_min = 1e-10

        obs_dim = env.observation_space.shape[0]
        n_actions = env.action_space.n
        self.pi = A2C(obs_dim, n_actions)
        self.old_pi = A2C(obs_dim, n_actions)
        self.old_pi.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.pi.parameters(), lr=learning_rate, eps=1e-5)

    @torch.no_grad()
    def get_action(self, inputs):
        probs = self.pi.act_probs(torch.as_tensor(inputs, dtype=torch.float32))
        return torch.multinomial(probs, 1).reshape(-1).numpy()

    @torch.no_grad()
    def get_value(self, inputs):
        return self.pi.value(torch.as_tensor(inputs, dtype=torch.float32)).numpy()

    @torch.no_grad()
    def act_and_value(self, inputs):
        """get_action + get_value in one call (same result, fewer tensor conversions)."""
        x = torch.as_tensor(inputs, dtype=torch.float32)
        action = torch.multinomial(self.pi.act_probs(x), 1).reshape(-1)
        return int(action.item()), float(self.pi.value(x).item())

    def update_old_policy(self):
        self.old_pi.load_state_dict(self.pi.state_dict())

    def loss(self, inputs, actions, rewards, v_next, advantages):
        x = torch.as_tensor(inputs, dtype=torch.float32)
        actions = torch.as_tensor(actions, dtype=torch.int64)
        rewards = torch.as_tensor(rewards, dtype=torch.float32)
        v_next = torch.as_tensor(v_next, dtype=torch.float32)
        adv = torch.as_tensor(advantages, dtype=torch.float32)

        pi_probs = self.pi.act_probs(x)
        with torch.no_grad():
            old_probs = self.old_pi.act_probs(x)
        act_probs = pi_probs.gather(1, actions[:, None]).squeeze(1)
        act_old_probs = old_probs.gather(1, actions[:, None]).squeeze(1)

        log_p = torch.log(act_probs.clamp(self.act_clip_min, self.act_clip_max))
        log_old_p = torch.log(act_old_probs.clamp(self.act_clip_min, self.act_clip_max))
        ratio = torch.exp(log_p - log_old_p)
        clipped_ratio = ratio.clamp(1 - self.eps, 1 + self.eps)
        clipped_loss = torch.minimum(ratio * adv, clipped_ratio * adv).mean()

        entropy = -(pi_probs * torch.log(pi_probs.clamp(self.act_clip_min, self.act_clip_max))).sum(1).mean()

        # Faithful to the TF graph: value has shape [N, 1] and the target [N], so
        # tf.squared_difference broadcast them to an [N, N] matrix before reduce_sum.
        value = self.pi.value(x)
        target = rewards + self.gamma * v_next
        loss_value = ((target[None, :] - value) ** 2).sum()

        return -(clipped_loss - self.clip1 * loss_value + self.clip2 * entropy)

    def train_policy(self, inputs, actions, rewards, v_next, advantages):
        loss = self.loss(inputs, actions, rewards, v_next, advantages)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def get_gaes(self, rewards, v_preds, v_preds_next):
        deltas = [r_t + self.gamma * v_next - v for r_t, v_next, v in zip(rewards, v_preds_next, v_preds)]
        gaes = copy.deepcopy(deltas)
        for t in reversed(range(len(gaes) - 1)):
            gaes[t] = gaes[t] + self.gamma * gaes[t + 1]
        return gaes

    def save(self, path):
        torch.save(self.pi.state_dict(), path)

    def load(self, path):
        self.pi.load_state_dict(torch.load(path))
        self.update_old_policy()
