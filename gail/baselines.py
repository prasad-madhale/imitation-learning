"""Step 5: library baselines for comparison.

stable_baselines (TF1) PPO1/TRPO -> stable-baselines3 PPO and sb3-contrib TRPO.
"""
import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

from .common import make_env


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo", "trpo"], default="ppo")
    p.add_argument("--timesteps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--logdir", default=None)
    args = p.parse_args(argv)

    env = Monitor(make_env())
    if args.algo == "ppo":
        model = PPO("MlpPolicy", env, verbose=1, seed=args.seed, tensorboard_log=args.logdir or "log/ppo/")
    else:
        from sb3_contrib import TRPO
        model = TRPO("MlpPolicy", env, verbose=1, seed=args.seed, tensorboard_log=args.logdir or "log/trpo/")
    model.learn(total_timesteps=args.timesteps)
    mean, std = evaluate_policy(model, env, n_eval_episodes=100)
    print(f"{args.algo.upper()} after {args.timesteps} steps: {mean:.1f} +/- {std:.1f} over 100 episodes")


if __name__ == "__main__":
    main()
