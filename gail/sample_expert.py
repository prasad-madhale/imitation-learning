"""Step 2: roll out the expert and write (state, action) pairs to CSV."""
import argparse
import os

import numpy as np

from .common import make_env, preprocess, seed_everything
from .ppo import PPO


def save_to_csv(file_path, data):
    # Faithful to the notebook: append mode, so re-running adds to existing files.
    with open(file_path, "ab") as f_handle:
        np.savetxt(f_handle, data, fmt="%s")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=20)
    p.add_argument("--model", default="trained_model/ppo.pt")
    p.add_argument("--out-dir", default="trajectories")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    seed_everything(args.seed)
    env = make_env()
    ppo = PPO(env)
    ppo.load(args.model)
    print("Model restored!")
    os.makedirs(args.out_dir, exist_ok=True)
    state, _ = env.reset(seed=args.seed)

    for _ in range(args.num_samples):
        obs, actions = [], []
        while True:
            state = preprocess(state)
            action = int(ppo.get_action(state).item())
            next_state, reward, terminated, truncated, _ = env.step(action)
            obs.append(state)
            actions.append(action)
            if terminated or truncated:
                state, _ = env.reset()
                break
            state = next_state
        obs = np.reshape(obs, [-1] + list(env.observation_space.shape))
        save_to_csv(os.path.join(args.out_dir, "expert_obs.csv"), obs)
        save_to_csv(os.path.join(args.out_dir, "expert_actions.csv"), np.array(actions))
    env.close()


if __name__ == "__main__":
    main()
