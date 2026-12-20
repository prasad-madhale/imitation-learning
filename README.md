# Imitation Learning with GAIL

An agent learns a task by copying recorded expert behaviour, without ever seeing the task's reward. This project implements [Generative Adversarial Imitation Learning (GAIL)](https://arxiv.org/pdf/1606.03476.pdf) with PPO in PyTorch, and applies it to two problems:

| Notebook | Task | Result |
|---|---|---|
| [GAIL_Pusher.ipynb](./GAIL_Pusher.ipynb) | A 7-joint robot arm pushes a puck to a target | On par with the expert from 10 demonstrations |
| [GAIL.ipynb](./GAIL.ipynb) | Balance a pole on a cart (CartPole) | Reaches the expert score of 200 |

![Expert, GAIL and behavior cloning agents pushing the puck](./plots/pusher_agents.gif)

## How it works
1. **Get expert demonstrations:** recorded states and actions, from a trained agent or a public dataset.
2. **Train a discriminator** to tell the expert's actions from the agent's.
3. **Train the agent with PPO**, rewarding it when the discriminator mistakes it for the expert.
4. **Repeat steps 2 and 3** until the agent behaves like the expert.

The [project report](<./Report/PPO(Prasad Madhale).pdf>) explains why we chose this method.

## Run it
You need Python 3.10 or later.

```bash
pip install -r requirements.txt
```

Open a notebook in Jupyter and run its cells in order.

- **Robot arm:** the first run downloads the expert dataset (about 200 MB). Keep MuJoCo at 3.2.x, as set in `requirements.txt`, because the expert's recorded actions miss the target from 3.3 onwards.
- **CartPole:** the notebook also trains the expert and compares with the PPO and TRPO baselines. Sampling trajectories appends to the files in `trajectories/`, so clear them first if you want a fresh set.

To see the training plots, run `tensorboard --logdir=log/`.

## Results on the Pusher robot arm

| | Return (higher is better) | Final puck distance | Puck within 7 cm of target |
|---|---|---|---|
| Expert | -25.0 | 5.1 cm | 100% |
| **GAIL, 10 demonstrations** | **-24.0** | **5.4 cm** | **95%** |
| Behavior cloning, 10 demonstrations | -33.4 | 22.3 cm | 16% |
| Constant reward, no imitation signal | -81.6 | 24.9 cm | 0% |

These are averages over 5 seeds, tested from 100 expert starting positions held out of training. The demonstrations come from the [Minari expert dataset](https://minari.farama.org/datasets/mujoco/pusher/expert-v0).

![GAIL training curves and number of demonstrations on Pusher](./plots/pusher_results.png)

- **The imitation signal does the work.** Episodes have a fixed length, so staying alive earns nothing, and the constant-reward control never moves the puck.
- **Few demonstrations are enough.** GAIL matches the expert's return with 5 or more, but not with 1 (-30.7). Behavior cloning falls short even with 50 (-30.8).
- **It needs practice.** Each run takes 3 million simulator steps, about 7 minutes on an M1 MacBook.

## Results on CartPole

GAIL solved the task on 15 of 15 seeds, within 350 to 1,500 episodes. The final policies averaged 197.9 to 200 out of 200.

A high score here does not prove imitation, because CartPole only asks the agent to stay alive. A control with a constant reward also solved it on 10 of 10 seeds. The robot arm is the stronger test.

![Expert and GAIL agents playing CartPole](./plots/port_agents_cartpole.gif)

The clip was recorded before the latest fixes to GAIL. It shows the expert, a GAIL agent that solved the task, and one that drifted off the track. The original 2018 plots are at the end of [GAIL.ipynb](./GAIL.ipynb).

## References
1. [Generative Adversarial Imitation Learning](https://arxiv.org/pdf/1606.03476.pdf) (paper)
2. [OpenAI Baselines GAIL](https://github.com/openai/baselines/tree/master/baselines/gail)
3. [GAIL with discrete actions in TensorFlow](https://github.com/uidilr/gail_ppo_tf)
4. [Simple GAIL implementation in TensorFlow](https://github.com/AndyHsiao26/GAIL-Tensorflow)
