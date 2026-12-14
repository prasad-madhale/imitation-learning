"""Shared helpers ported from the notebook (preprocess, z_score, epoch_train, env)."""
import random
import warnings

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

ENV_ID = "CartPole-v0"  # Gymnasium still ships v0: 200-step cap, solved at 195
SUCCESS_THRESHOLD = 195


def make_env(env_id: str = ENV_ID, **kwargs):
    with warnings.catch_warnings():  # silence "CartPole-v0 is out of date"
        warnings.simplefilter("ignore")
        return gym.make(env_id, **kwargs)


def seed_everything(seed):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def dense(in_f, out_f):
    """nn.Linear initialised like tf.layers.dense (glorot uniform kernel, zero bias)."""
    layer = nn.Linear(in_f, out_f)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def preprocess(state):
    # notebook: np.stack([input]) -> batch of one
    return np.stack([np.asarray(state, dtype=np.float32)])


def z_score(x):
    return (x - x.mean()) / x.std()


def epoch_train(num_epochs, ppo, obs, actions, adv, rewards, v_preds_next, batch_size=32):
    """One minibatch of 32 random transitions per 'epoch', as in the notebook."""
    transitions = [obs, actions, adv, rewards, v_preds_next]
    for _ in range(num_epochs):
        index = np.random.randint(0, obs.shape[0], size=batch_size)
        samples = [np.take(t, index, axis=0) for t in transitions]
        ppo.train_policy(inputs=samples[0], actions=samples[1], advantages=samples[2],
                         rewards=samples[3], v_next=samples[4])
