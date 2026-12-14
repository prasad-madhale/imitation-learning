# Imitation Learning via Reinforcement Learning (ILRL)

This project uses policy gradient methods such as PPO or TRPO along with Generative Adversarial Networks to achieve Imitation Learning on discrete gym environments.

*Methodology used here is explained in **Generative Adversarial Imitation Learning (GAIL)** [[paper]](https://arxiv.org/pdf/1606.03476.pdf)*

### Gist of it:

**Given an Expert Policy as input the GAIL algorithm uses Policy Gradient method like PPO (in this case) to achieve Imitation Learning and in most cases the learned policy gets better than the input Expert Policy.**


**For more information why we choose this methodology over other algorithms read the report:** [GAIL to solve Discrete environments](https://github.com/prasadchelsea33/imitation-learning/blob/master/Report/PPO(Prasad%20Madhale).pdf)

## Overview of steps:
1. **Run PPO algorithm** - run the PPO algorithm on an environment
    1. *Create Actor-Critic* architecture which represents the two policy networks
    2. *Code the PPO algorithm*
    3. *Train an agent using the PPO algorithm*
2. **Sample trajectories** - Sample some trajectories which represents the Expert Policy which we later use to train our agent for Imitation learning
    1. *Restore the agent policy network weights*
    2. *Sample some state and action using the expert policy*
    3. *Save the sampled states and actions into csv files*
3. **Test Expert Policy** - Test the learned expert policy to see if it satisfies the criteria for solving the environment (render the runs if you want)  
4. **Train agent using GAIL for imitation learning** - given the expert trajectories as input we use Generative Adversarial Imitation Learning to train the agent
    1. *Create a Discriminator* that differentiates between the Expert Policy and Generated Policy (same as in a conventional Generative Adversarial Network)
    2. *Train the agent* to learn by imitating the given expert policy (uses GAIL algorithm)
5. **Run Baseline implementations of PPO and TRPO to compare performance with our implementations**
6. **Observe reward plots on Tensorboard** - the tensorboard contains the following plots :-
    1. Our PPO implementation's Rewards and Lengths
    2. Expert Policy Testing plot
    3. GAIL reward and lengths plot (final agent)
    4. Baseline reward, length and loss plots for comparison
    
**Note** - We can use any algorithm to obtain expert policy for GAIL agent training. Also, we can use other policy gradient methods like TRPO in place of PPO in the GAIL algorithm to obtain our imitating agent. However, the performance may vary depending on the algorithm choosen.

## Dependencies:
Python 3.10+ with:
1. PyTorch
2. Gymnasium (the maintained successor of OpenAI gym)
3. numpy
4. stable-baselines3 and sb3-contrib (only for the baseline comparison)
5. tensorboard (for the plots)

```bash
pip install -r requirements.txt
```

The notebook was originally written for TensorFlow 1.x, gym and stable-baselines. It has been ported to PyTorch and Gymnasium with the same algorithm and hyperparameters. The environment is still `CartPole-v0` (200-step episodes, solved at an average of 195), so the results below stay comparable.

## Instructions to run:
1. Run Jupyter notebook or Jupyter lab
2. Open [GAIL.ipynb](./GAIL.ipynb) file
3. Follow the instructions in the notebook to run the project
4. Follow the instructions in the notebook to generate and observe the plots on *Tensorboard*

The expert policy is saved to `trained_model/ppo.pt` and the GAIL policy to `trained_model/gail.pt`. Sampling expert trajectories appends to the CSV files in `trajectories/`, so clear them first if you want a fresh set.

## Results on CartPole-v0 environment:

### After the PyTorch + Gymnasium port (2026)
The port keeps the original algorithm and hyperparameters, so these runs show how the original code behaves on today's libraries, across several random seeds.

![Training curves of the ported code](./plots/port_training_curves.png)

Each line is a 100-episode moving average of episode return. The dashed line is the solved threshold of 195, and the maximum return is 200.
- **Left, expert PPO:** each color is one random seed. All 5 seeds climb to about 190 by episode 1,000. Seeds 2 and 3 then solve the task, while seeds 0, 1 and 4 collapse to 60 to 150. The original single run (below) reached 200, so training is less stable than one run suggested.
- **Right, GAIL:** each color is one run. Blue and orange use the expert trajectories committed in `trajectories/`, and both plateau around 175, like the original GAIL plot. Aqua and yellow use 20 fresh episodes from the ported seed-2 expert: one solves the task at 200, and the other gets stuck near 70.

![Expert and GAIL agents playing CartPole](./plots/port_agents_cartpole.gif)

This clip shows one episode played side by side by three agents: the ported expert (seed 2), the GAIL agent that solved the task, and a GAIL agent that plateaued (trained on the committed trajectories). The first two last all 200 steps. The plateaued agent keeps the pole upright but drifts sideways until the cart leaves the track at step 160. That matches a known quirk of the discriminator: it never sees the actions, so it can't penalise a slow drift.

### Original results (TensorFlow 1.x, 2018)

#### Our PPO implementation Rewards
![Our PPO implementation Rewards](./plots/my_ppo.png)

#### GAIL learned agent Rewards
![GAIL rewards](./plots/gail_rewards.png)

#### Baseline PPO rewards
![Baselines PPO rewards](./plots/baseline_ppo.png)

#### Baselines TRPO Rewards
![Baselines TRPO rewards](./plots/baseline_trpo.png)

## References:
1. Generative Adversarial Imitation Learning [[paper]](https://arxiv.org/pdf/1606.03476.pdf)
2. [OpenAI baselines GAIL](https://github.com/openai/baselines/tree/master/baselines/gail)
3. [Tensorflow implementation of Generative Adversarial Imitation Learning(GAIL) with discrete action](https://github.com/uidilr/gail_ppo_tf)
4. [Simple GAIL implementation using Tensorflow](https://github.com/AndyHsiao26/GAIL-Tensorflow)
