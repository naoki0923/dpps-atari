# DPPS: Deep Policy-Based Profit Sharing for Atari 2600

Code for the paper "Non-Bootstrapping Deep Reinforcement Learning via Policy-Based Profit Sharing."

`dpps_atari.py` trains a softmax policy on an Atari 2600 game without bootstrapping. When a positive reward is observed, every action in the interval leading to it is credited with a geometrically decreasing weight, and the policy network is regressed onto the mirror-descent target policy (Section V and Algorithm 1 of the paper).

The script is derived from the DQN implementation for Atari in [CleanRL](https://github.com/vwxyzjn/cleanrl) (`cleanrl/dqn_atari.py`). It is functionally identical to the version used for the experiments in the paper; see "Relation to the experiments" below.

## Requirements

- Python 3.10
- A CUDA GPU is recommended. The experiments used an NVIDIA GeForce RTX 4080.
- The package versions used for the experiments are listed in `requirements.txt`.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Installing `gymnasium[atari,accept-rom-license]` downloads the Atari ROMs through AutoROM. By installing it you accept the ROM license.

## Reproducing the experiments

Each run in the paper used 10 million environment steps (after a frame skip of 4) and one of the seeds 100 to 104:

```bash
for game in Pong Gravitar Breakout Enduro; do
  for seed in 100 101 102 103 104; do
    python dpps_atari.py --env-id ${game}NoFrameskip-v4 --total-timesteps 10000000 --seed ${seed}
  done
done
```

Add `--track --wandb-project-name <project>` to log to Weights & Biases. Without it, logs are written to `runs/` for TensorBoard:

```bash
tensorboard --logdir runs
```

The evaluation score reported in the paper is `eval/episodic_return`: every 100,000 steps, 10 episodes are played with greedy action selection, rewards are not clipped, an episode lasts until all lives are lost, and the average original game score is recorded. In our setup, one run of 10 million steps took about 7 to 13 hours on an RTX 4080; the Pong, Breakout, and Gravitar runs were executed three at a time on the same GPU.

## Options

All hyperparameters are command-line arguments, and their defaults are the values in Table 1 of the paper. Run `python dpps_atari.py --help` for the full list. The main ones are:

| Argument | Default | Meaning |
|---|---|---|
| `--learning-rate` | 1e-4 | Adam learning rate |
| `--buffer-size` | 10000 | capacity of the prioritized buffer and of the visited-state buffer |
| `--batch-size` | 32 | minibatch size drawn from each buffer |
| `--learning-starts` | 1000 | step at which training starts |
| `--train-frequency` | 4 | steps between updates |
| `--gamma` | 0.99 | common ratio of the credit assignment |
| `--tau`, `--target-network-frequency` | 0.001, 4 | soft update of the target network |
| `--prioritized-replay-alpha`, `--prioritized-replay-beta` | 0.6, 0.4 | prioritized replay |
| `--eta` | 1.0 | step size of the mirror-descent target |
| `--label-smoothing` | 1e-3 | weight of the uniform distribution in the target |
| `--entropy-coef` | 1e-3 | coefficient of the entropy term |
| `--save-model` | off | save the policy network to `runs/<run name>/` |
| `--save-eval-video` | off | save the best evaluation episode to `videos/` |

## Relation to the experiments

The runs in the paper were executed with an earlier copy of this script that was saved by Weights & Biases. This release differs from it only in the following points, none of which changes the computation:

- unused imports, unused options (epsilon-greedy schedule, rollout settings, model upload) and unused variables were removed;
- the entropy coefficient, the label-smoothing weight and the mirror-descent step size, which were hard-coded, became arguments with the same default values;
- the prioritized-replay arguments are now passed to the buffer. In the experimental copy they were not passed, and the buffer used its own defaults (alpha 0.6, beta 0.4), which are the values in Table 1 and the defaults here;
- recording the evaluation video became optional (`--save-eval-video`). In the experimental copy, a video was recorded at every evaluation and uploaded to Weights & Biases only at step 10,000,000; here, with `--save-eval-video --track`, it is uploaded at every evaluation;
- the default number of training steps was changed from 10,001,000 to 10,000,000, the value given on the command line in all runs of the paper;
- the evaluation of a saved model with CleanRL's epsilon-greedy DQN evaluator was removed, because it does not apply to a softmax policy;
- variables, classes and comments were renamed or rewritten.

We checked that this script and the experimental copy produce bit-identical network parameters after 3,000 steps of training on Breakout with the same seed on a CPU (this check used gymnasium 0.29.1 and ale-py 0.9.1, which include the Atari ROMs, for both scripts). Results on a GPU are not bit-reproducible across hardware and library versions, and the evaluation episodes are not seeded, so individual learning curves will differ from those in the paper while their statistics should agree.

## License

MIT License. The code derived from CleanRL keeps its copyright notice; see `LICENSE`.

## Citation

If you use this code, please cite the paper and CleanRL:

```
S. Huang, R. F. J. Dossa, C. Ye, J. Braga, D. Chakraborty, K. Mehta, and J. G. M. Araújo,
"CleanRL: High-quality single-file implementations of deep reinforcement learning algorithms,"
J. Mach. Learn. Res., vol. 23, no. 274, pp. 1-18, 2022.
```
