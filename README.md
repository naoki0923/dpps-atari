# DPPS: Deep Policy-Based Profit Sharing for Atari 2600

Code for the paper "Non-Bootstrapping Deep Reinforcement Learning via Policy-Based Profit Sharing."

`dpps_atari.py` trains a softmax policy on an Atari 2600 game without bootstrapping. When a positive reward is observed, every action in the interval leading to it is credited with a geometrically decreasing weight, and the policy network is regressed onto the mirror-descent target policy (Section V and Algorithm 1 of the paper).

The script is derived from the DQN implementation for Atari in [CleanRL](https://github.com/vwxyzjn/cleanrl) (`cleanrl/dqn_atari.py`). It is the code used for the experiments in the paper, cleaned up for release without changing the computation; see "Relation to the experiments" below.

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

Add `--track --wandb-project-name <project>` to log to Weights & Biases. In either case, logs are written to `runs/` for TensorBoard:

```bash
tensorboard --logdir runs
```

The evaluation score reported in the paper is `eval/episodic_return`: every 100,000 steps, 10 episodes are played with greedy action selection, rewards are not clipped, an episode lasts until all lives are lost, and the average original game score is recorded. In our setup, one run of 10 million steps took about 7 to 13 hours on an RTX 4080; the Pong, Breakout, and Gravitar runs were executed three at a time on the same GPU.

## Options

The hyperparameters in Table 1 of the paper are command-line arguments whose defaults are the values in the table; the input frame size (84 x 84 x 4) and the optimizer (Adam) are fixed in the code. Run `python dpps_atari.py --help` for the full list. The main ones are:

| Argument | Default | Meaning |
|---|---|---|
| `--learning-rate` | 1e-4 | Adam learning rate |
| `--buffer-size` | 10000 | capacity of the prioritized buffer and of the visited-state buffer |
| `--batch-size` | 32 | minibatch size drawn from each buffer |
| `--learning-starts` | 1000 | training starts after this step |
| `--train-frequency` | 4 | steps between updates |
| `--gamma` | 0.99 | discount factor of the credit assignment |
| `--tau`, `--target-network-frequency` | 0.001, 4 | soft update of the target network |
| `--prioritized-replay-alpha`, `--prioritized-replay-beta` | 0.6, 0.4 | prioritized replay |
| `--eta` | 1.0 | step size of the mirror-descent target |
| `--label-smoothing` | 1e-3 | weight of the uniform distribution in the target |
| `--entropy-coef` | 1e-3 | coefficient of the entropy term |
| `--save-model` | off | save the policy network to `runs/<run name>/` |
| `--eval-interval`, `--eval-episodes` | 100000, 10 | evaluation schedule |
| `--save-eval-video` | off | save the best episode of the latest evaluation to `videos/` (overwritten at each evaluation) |

## Relation to the experiments

This script is the code used for the experiments in the paper, cleaned up for release without changing the computation. We checked that, with the same seed, it produces bit-identical network parameters to the experimental version after 3,000 steps of training on Breakout, running both scripts on a CPU in the same environment.

Because GPU computations are not deterministic and the evaluation episodes are not seeded, rerunning the experiments gives learning curves that vary from run to run; the results in the paper are means and standard deviations over five runs.

## License

MIT License. The code derived from CleanRL keeps its copyright notice; see `LICENSE`.
