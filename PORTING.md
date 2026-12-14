# Port notes: TF1 notebook -> PyTorch + Gymnasium

The original `GAIL.ipynb` (TensorFlow 1.x, gym < 0.26, stable_baselines, Python 3.6) is kept
unchanged for reference. The `gail/` package is a line-by-line port that runs on
Python 3.10+ with current libraries. Tested with Python 3.13, PyTorch 2.15, Gymnasium 1.4,
stable-baselines3 2.9 and NumPy 2.5.

## What maps to what

| Notebook (TF1) | Port |
| --- | --- |
| `A2C` (tf.layers.dense, glorot init) | `gail/ppo.py::A2C` (nn.Linear with xavier-uniform weights, zero bias) |
| `PPO` (placeholders, Session, old_pi assign ops) | `gail/ppo.py::PPO` (old_pi copied with `load_state_dict`) |
| `tf.multinomial(tf.log(p))` | `torch.multinomial(p)` |
| `Discriminator` | `gail/discriminator.py` |
| PPO runner cell | `python -m gail.train_expert` |
| expert-trajectory cell | `python -m gail.sample_expert` |
| test / demo cell | `python -m gail.test_policy` |
| GAIL cell | `python -m gail.train_gail` |
| stable_baselines `PPO1` / `TRPO` | `python -m gail.baselines --algo ppo|trpo` (SB3 `PPO`, sb3-contrib `TRPO`) |
| `tf.summary.FileWriter` | `torch.utils.tensorboard.SummaryWriter` (plus a CSV copy of every scalar) |
| `tf.train.Saver` checkpoint | `torch.save(state_dict)` to `trained_model/ppo.pt` |
| `np.asscalar(x)` | `x.item()` |
| `obs = env.reset()` / 4-tuple `env.step` | `obs, info = env.reset()` / 5-tuple; `done = terminated or truncated` |

The environment is still `CartPole-v0` (200-step cap, solved at an average of 195), which
Gymnasium still registers. Gymnasium's default `CartPole-v1` caps at 500, so results would not
be comparable with the original plots.

The old TF checkpoint in `trained_model/ppo.ckpt.*` cannot be loaded by the port, but the
expert CSVs in `trajectories/` are plain text and are used as-is by `train_gail`.

## Quirks kept on purpose (faithful port, to fix in the next step)

These are carried over exactly so the port reproduces the original's behaviour:

1. **Discriminator ignores actions.** The one-hot action is replaced by Gaussian noise
   (`tf.random_normal(...)/1.2`), so D only sees states.
2. **Value loss broadcast.** `tf.squared_difference(target[N], value[N,1])` broadcasts to an
   N x N matrix before `reduce_sum`, so each value is regressed onto every target in the batch.
3. **Bootstrapping past terminal.** `v_preds_next` uses V(s_T) at the end of an episode, even
   when the pole fell (and the TD target does the same).
4. **No GAE lambda** (effectively lambda = 1) and gamma = 0.95.
5. **GAIL advantages are not normalised** (the expert PPO's are).
6. **Tiny updates.** Each episode gets `epochs` minibatches of 32 random samples
   (6 for the expert, 3 for GAIL), and the discriminator trains on a single agent episode.
7. **Expert CSVs open in append mode**, so re-running sampling adds to existing files.
   The committed CSVs hold 10,961 transitions (~55 episodes), not the intended 20.

## Changes forced by the port

- The GAIL early-stop branch printed an undefined `itr` (NameError); it now prints `i`.
- The GAIL policy was never saved; `train_gail --model PATH` can now save it (off by default).
- Optional `--seed` flags were added for reproducibility; leaving them out matches the
  original's unseeded runs.
- SB3 has no `PPO1`; SB3 `PPO` is the closest replacement. TRPO moved to `sb3-contrib`.
