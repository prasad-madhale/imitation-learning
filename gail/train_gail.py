"""Step 4: GAIL (PPO generator + discriminator, reward log D(s, a))."""
import argparse
import os

import numpy as np

from .common import SUCCESS_THRESHOLD, epoch_train, make_env, preprocess, seed_everything
from .discriminator import Discriminator
from .logger import ScalarLogger
from .ppo import PPO


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=15000)
    p.add_argument("--dis-epochs", type=int, default=3)
    p.add_argument("--traj-dir", default="trajectories")
    p.add_argument("--logdir", default="log/gail")
    p.add_argument("--model", default=None,
                   help="optional path to save the GAIL policy (the notebook never saved it)")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    seed_everything(args.seed)
    env = make_env()
    ppo = PPO(env)
    gan = Discriminator(env)
    logger = ScalarLogger(args.logdir, os.path.join(args.logdir, "gail.csv"))

    expert_state = np.genfromtxt(os.path.join(args.traj_dir, "expert_obs.csv"))
    expert_act = np.genfromtxt(os.path.join(args.traj_dir, "expert_actions.csv"), dtype=np.int64)
    print(f"Loaded {len(expert_act)} expert transitions")

    state, _ = env.reset(seed=args.seed)
    succ_runs = 0

    for i in range(args.iterations + 1):
        obs, actions, values, rewards = [], [], [], []
        length = 0
        if i % 1000 == 0:
            print(f"Episode number: {i}", flush=True)

        while True:
            length += 1
            state = preprocess(state)
            action, value = ppo.act_and_value(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            obs.append(state)
            actions.append(action)
            values.append(value)
            rewards.append(reward)

            if done:
                next_value = float(ppo.get_value(preprocess(next_state)).item())
                v_preds_next = values[1:] + [next_value]
                state, _ = env.reset()
                break
            state = next_state

        logger.log("gail_episode_rewards", sum(rewards), i)
        logger.log("gail_episode_length", length, i)

        if sum(rewards) >= SUCCESS_THRESHOLD:
            succ_runs += 1
            if succ_runs > 100:
                # notebook printed an undefined `itr` here (NameError); the port has to use `i`
                print(f"Solved at Episode: {i}")
                print("GAIL training completed early!")
                break
        else:
            succ_runs = 0

        obs = np.reshape(obs, (-1,) + env.observation_space.shape)
        v_preds_next = np.array(v_preds_next, dtype=np.float32)
        actions = np.array(actions)

        for _ in range(args.dis_epochs):
            gan.train_dis(expert_state, expert_act, obs, actions)

        gan_rewards = gan.get_rewards(obs, actions).reshape(-1)
        adv = ppo.get_gaes(gan_rewards, values, v_preds_next)  # not normalised, as in the notebook
        ppo.update_old_policy()
        epoch_train(args.dis_epochs, ppo, obs, actions, np.array(adv, dtype=np.float32),
                    gan_rewards, v_preds_next)

    print("GAIL training complete!")
    if args.model:
        ppo.save(args.model)
        print(f"GAIL policy saved at {args.model}")
    logger.close()
    env.close()


if __name__ == "__main__":
    main()
