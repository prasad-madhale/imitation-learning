"""Step 3: test a saved policy; solved = >=195 for 100 consecutive episodes."""
import argparse
import os

import numpy as np

from .common import SUCCESS_THRESHOLD, make_env, preprocess, seed_everything
from .logger import ScalarLogger
from .ppo import PPO


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="trained_model/ppo.pt")
    p.add_argument("--episodes", type=int, default=1001)
    p.add_argument("--logdir", default="log/ppo")
    p.add_argument("--tag", default="test_episode_rewards")
    p.add_argument("--render", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    seed_everything(args.seed)
    env = make_env(render_mode="human") if args.render else make_env()
    ppo = PPO(env)
    ppo.load(args.model)
    print("Model restored!")
    logger = ScalarLogger(args.logdir, os.path.join(args.logdir, f"{args.tag}.csv"))
    state, _ = env.reset(seed=args.seed)
    succ_runs = 0
    returns = []

    for itr in range(args.episodes):
        rewards = []
        if itr % 50 == 0:
            print(f"Episode: {itr}", flush=True)
        while True:
            action = int(ppo.get_action(preprocess(state)).item())
            state, reward, terminated, truncated, _ = env.step(action)
            rewards.append(reward)
            if terminated or truncated:
                state, _ = env.reset()
                break
        logger.log(args.tag, sum(rewards), itr)
        returns.append(sum(rewards))
        if sum(rewards) >= SUCCESS_THRESHOLD:
            succ_runs += 1
            if succ_runs > 100:
                print(f"Solved at Episode: {itr}")
                break
        else:
            succ_runs = 0

    print(f"Mean return over {len(returns)} episodes: {np.mean(returns):.1f} (last 100: {np.mean(returns[-100:]):.1f})")
    logger.close()
    env.close()


if __name__ == "__main__":
    main()
