"""Step 1: train the PPO expert on CartPole-v0 (notebook cell 'PPO runner')."""
import argparse
import os

import numpy as np

from .common import SUCCESS_THRESHOLD, epoch_train, make_env, preprocess, seed_everything, z_score
from .logger import ScalarLogger
from .ppo import PPO


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--model", default="trained_model/ppo.pt")
    p.add_argument("--logdir", default="log/ppo")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)

    seed_everything(args.seed)
    env = make_env()
    ppo = PPO(env)
    logger = ScalarLogger(args.logdir, os.path.join(args.logdir, "my_ppo.csv"))
    os.makedirs(os.path.dirname(args.model) or ".", exist_ok=True)
    state, _ = env.reset(seed=args.seed)
    succ_run = 0

    for i in range(args.iterations + 1):
        obs, actions, rewards, values = [], [], [], []
        length = 0
        if i % 1000 == 0:
            print(f"Episode number: {i}", flush=True)

        while True:
            length += 1
            state = preprocess(state)
            action, value = ppo.act_and_value(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated  # old gym's single `done`

            obs.append(state)
            actions.append(action)
            rewards.append(reward)
            values.append(value)

            if done:
                next_value = float(ppo.get_value(preprocess(next_state)).item())
                v_preds_next = values[1:] + [next_value]
                state, _ = env.reset()
                break
            state = next_state

        logger.log("my_ppo_episode_rewards", sum(rewards), i)
        logger.log("my_ppo_episode_length", length, i)

        if sum(rewards) >= SUCCESS_THRESHOLD:
            succ_run += 1
            if succ_run >= 100:
                ppo.save(args.model)
                print(f"Threshold reached so we end training early at episode {i}. Model saved at {args.model}")
                break
        else:
            succ_run = 0

        adv = ppo.get_gaes(rewards, values, v_preds_next)
        obs = np.reshape(obs, (-1,) + env.observation_space.shape)
        ppo.update_old_policy()
        epoch_train(args.epochs, ppo, obs, np.array(actions), z_score(np.array(adv)),
                    np.array(rewards, dtype=np.float32), np.array(v_preds_next, dtype=np.float32))

    ppo.save(args.model)
    print(f"Model saved at {args.model}")
    logger.close()
    env.close()


if __name__ == "__main__":
    main()
