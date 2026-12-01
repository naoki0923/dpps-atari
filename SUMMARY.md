# Summary

This package contains the implementation of deep policy-based profit sharing (DPPS), a deep reinforcement learning method that does not use bootstrapping, used in the paper "Non-Bootstrapping Deep Reinforcement Learning via Policy-Based Profit Sharing."

- `dpps_atari.py`: a single-file implementation of DPPS for Atari 2600 games, derived from the CleanRL DQN implementation. Default arguments are the hyperparameters in Table 1 of the paper.
- `requirements.txt`: the package versions used for the experiments.
- `README.md`: installation, the commands that reproduce the experiments (four games, five seeds, 10 million steps each), the meaning of the arguments, and how this release relates to the code used for the experiments.
- `LICENSE`: MIT License, including the copyright notice of CleanRL.

The baselines (DQN, Rainbow, and PPO) were run with CleanRL's `dqn_atari.py`, `rainbow_atari.py`, and `ppo_atari.py`, to which the same periodic greedy evaluation as in `dpps_atari.py` was added. Their hyperparameters were CleanRL's defaults, except that PPO used a single environment (`--num-envs 1`). They are not included here.
