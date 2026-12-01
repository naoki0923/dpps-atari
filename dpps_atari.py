# Deep policy-based profit sharing (DPPS) for Atari 2600 games.
#
# This script is derived from the CleanRL implementation of DQN for Atari
# (https://github.com/vwxyzjn/cleanrl, cleanrl/dqn_atari.py; MIT License, see LICENSE).
# The environment wrappers, network architecture and logging follow that script.
# The learning rule follows Section V of the paper and Algorithm 1:
#   - credit is assigned to every action in the interval that ends with a positive reward,
#   - the policy is regressed onto the mirror-descent target policy by a KL loss,
#   - intervals are stored in a prioritized replay buffer, and
#   - an entropy term is computed on states drawn from a FIFO buffer of recently visited states.
#
# It is functionally identical to the version used for the experiments in the paper;
# only unused options were removed, comments were rewritten, and the hard-coded
# constants were exposed as command-line arguments with the same default values.
import copy
import os
import random
import time
from collections import namedtuple
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import tyro
from gymnasium import spaces
from stable_baselines3.common.atari_wrappers import (
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)
from stable_baselines3.common.buffers import ReplayBuffer
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "dpps"
    """the wandb's project name"""
    wandb_entity: str = None
    """the entity (team) of wandb's project"""
    save_model: bool = False
    """whether to save the policy network into the `runs/{run_name}` folder"""
    save_eval_video: bool = False
    """whether to save a video of the best evaluation episode into the `videos` folder"""

    # Algorithm specific arguments (defaults are the values in Table 1 of the paper)
    env_id: str = "BreakoutNoFrameskip-v4"
    """the id of the environment"""
    total_timesteps: int = 10000000
    """total timesteps of the experiments"""
    learning_rate: float = 1.0e-4
    """the learning rate of the optimizer"""
    num_envs: int = 1
    """the number of parallel game environments (only 1 is supported)"""
    buffer_size: int = 10000
    """the capacity of the prioritized buffer and of the visited-state buffer"""
    gamma: float = 0.99
    """the common ratio of the geometric credit assignment"""
    tau: float = 0.001
    """the soft update rate of the target network"""
    target_network_frequency: int = 4
    """the timesteps between soft updates of the target network"""
    batch_size: int = 32
    """the minibatch size sampled from each buffer"""
    learning_starts: int = 1000
    """timestep to start learning"""
    train_frequency: int = 4
    """the frequency of training"""
    prioritized_replay_alpha: float = 0.6
    """alpha parameter for prioritized replay buffer"""
    prioritized_replay_beta: float = 0.4
    """beta parameter for prioritized replay buffer"""
    prioritized_replay_eps: float = 1e-6
    """epsilon parameter for prioritized replay buffer"""
    eta: float = 1.0
    """the step size of the mirror-descent target"""
    label_smoothing: float = 1e-3
    """the weight of the uniform distribution mixed into the target policy"""
    entropy_coef: float = 1e-3
    """the coefficient of the entropy term on visited states"""
    eval_interval: int = 100000
    """the interval (in environment steps) between greedy evaluations"""
    eval_episodes: int = 10
    """the number of episodes in each evaluation"""


def make_env(env_id, seed, idx, evaluation, run_name):
    """Standard Atari preprocessing of CleanRL. Rewards are not clipped in evaluation."""

    def thunk():
        if evaluation:
            env = gym.make(env_id, render_mode="rgb_array")
            env.metadata["render_fps"] = 30
        else:
            env = gym.make(env_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)

        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        env = EpisodicLifeEnv(env)
        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)
        if not evaluation:
            env = ClipRewardEnv(env)
        env = gym.wrappers.ResizeObservation(env, (84, 84))
        env = gym.wrappers.GrayScaleObservation(env)
        env = gym.wrappers.FrameStack(env, 4)

        env.action_space.seed(seed)
        return env

    return thunk


class PolicyNetwork(nn.Module):
    """Nature-DQN convolutional network whose outputs are the logits of a softmax policy."""

    def __init__(self, env):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(4, 32, 8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, env.single_action_space.n),
        )

    def forward(self, x):
        return self.network(x / 255.0)


def evaluate_policy(policy, eval_env, device, step, num_episodes, run_name, save_video, track):
    """Greedy evaluation. An episode lasts until all lives are lost; the original game score is recorded."""
    total_rewards = []
    use_lives = hasattr(eval_env.unwrapped, "ale") and hasattr(eval_env.unwrapped.ale, "lives")
    frames = []
    best_frames = None
    best_ep_reward = -99999

    was_training = policy.training
    policy.eval()

    try:
        for _ in range(num_episodes):
            obs, _ = eval_env.reset()
            ep_reward = 0
            while True:
                if save_video:
                    frames.append(eval_env.render())
                with torch.no_grad():
                    obs_tensor = torch.tensor(np.array(obs)).float().unsqueeze(0).to(device)
                    logits = policy(obs_tensor)
                    action = torch.argmax(logits, dim=1).item()

                obs, reward, terminated, truncated, info = eval_env.step(action)
                ep_reward += reward

                if use_lives:
                    lives = eval_env.unwrapped.ale.lives()
                    if terminated:
                        if lives > 0:
                            obs, _ = eval_env.reset()
                            continue
                        else:
                            break
                else:
                    if terminated:
                        break
                if truncated:
                    break

            if save_video and (best_frames is None or ep_reward >= best_ep_reward):
                best_frames = copy.deepcopy(frames)
                best_ep_reward = ep_reward
            frames.clear()

            print(f"Step: {step}, episode: {len(total_rewards)+1}, episode_reward: {ep_reward}")
            total_rewards.append(ep_reward)
    finally:
        if was_training:
            policy.train()

    if save_video:
        import imageio

        os.makedirs("videos", exist_ok=True)
        video_path = os.path.join("videos", f"{run_name}.mp4")
        imageio.mimsave(video_path, best_frames, fps=15, format="mp4")
        if track:
            import wandb

            wandb.log({"evaluation_video": wandb.Video(video_path, fps=30, format="mp4")}, step=step)

    return np.mean(total_rewards)


ReplayBufferSamples = namedtuple("ReplayBufferSamples", ["observations", "actions", "dones", "rewards", "gammas"])

PrioritizedReplayBufferSamples = namedtuple(
    "PrioritizedReplayBufferSamples",
    ["observations", "actions", "dones", "rewards", "gammas", "indices", "weights"],
)


class IntervalReplayBuffer(ReplayBuffer):
    """FIFO buffer that stores (state, action, reward, discount factor) without next observations."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if hasattr(self, "next_observations"):
            del self.next_observations  # next observations are not needed by DPPS
        self.gammas = np.zeros((self.buffer_size, 1), dtype=np.float32)

    def add(
        self,
        obs: np.ndarray,
        action: torch.Tensor,
        reward: np.ndarray,
        done: np.ndarray,
        gamma: np.ndarray,
        infos: list[dict[str, Any]],
    ) -> None:
        if isinstance(self.observation_space, spaces.Discrete):
            obs = obs.reshape((self.n_envs, *self.obs_shape))
        action = action.reshape((self.n_envs, self.action_dim))

        self.observations[self.pos] = np.array(obs)
        self.actions[self.pos] = action.cpu().numpy()
        self.rewards[self.pos] = np.array(reward)
        self.dones[self.pos] = np.array(done)
        self.gammas[self.pos] = np.array(gamma)

        self.pos += 1
        if self.pos == self.buffer_size:
            self.full = True
            self.pos = 0

    def sample(self, batch_size, env=None):
        max_sample = self.buffer_size if self.full else self.pos
        if max_sample < batch_size:
            return None
        indices = np.random.randint(0, max_sample, size=batch_size)

        return ReplayBufferSamples(
            observations=self.observations[indices],
            actions=self.actions[indices],
            dones=self.dones[indices],
            rewards=self.rewards[indices],
            gammas=self.gammas[indices],
        )


class PrioritizedIntervalReplayBuffer(IntervalReplayBuffer):
    """Proportional prioritized replay over the samples of successful reward intervals."""

    def __init__(self, *args, alpha=0.6, beta=0.4, eps=1e-6, **kwargs):
        super().__init__(*args, **kwargs)

        self.alpha = alpha  # strength of prioritization
        self.beta = beta  # importance-sampling correction
        self.eps = eps

        self.priorities = np.zeros((self.buffer_size,), dtype=np.float32)
        self.max_priority = 1.0

    def add(self, *args, **kwargs):
        super().add(*args, **kwargs)

        idx = (self.pos - 1) % self.buffer_size
        self.priorities[idx] = self.max_priority  # new samples receive the maximum priority

    def sample(self, batch_size, env=None):
        max_sample = self.buffer_size if self.full else self.pos
        if max_sample < batch_size:
            return None

        probs = self.priorities[:max_sample] ** self.alpha
        probs /= probs.sum()

        indices = np.random.choice(max_sample, batch_size, p=probs)

        weights = (max_sample * probs[indices]) ** (-self.beta)
        weights /= weights.max()

        return PrioritizedReplayBufferSamples(
            observations=self.observations[indices],
            actions=self.actions[indices],
            dones=self.dones[indices],
            rewards=self.rewards[indices],
            gammas=self.gammas[indices],
            weights=weights,
            indices=indices,
        )

    def update_priorities(self, indices, priorities):
        priorities = np.abs(priorities) + self.eps
        self.priorities[indices] = priorities
        self.max_priority = max(self.max_priority, priorities.max())


def mirror_descent_target(data, policy, target_policy, num_actions, eta, label_smoothing, device):
    """Mirror-descent target policy (Section V-B).

    The credit g = gamma^k * ln(1 + tanh r) is placed on the selected action (tanh r is the reward
    stored in the buffer), centered by its expectation under the target network's policy (the old
    policy), and standardized over the action axis.
    The target is pi_old * exp(eta * signal), normalized and mixed with the uniform distribution.
    """
    obs_tensor = torch.as_tensor(data.observations, device=device).squeeze()
    logits = policy(obs_tensor)
    current_p = Categorical(logits=logits)
    probs = current_p.probs
    with torch.no_grad():
        old_probs = Categorical(logits=target_policy(obs_tensor)).probs
        actions_tensor = torch.as_tensor(data.actions.squeeze(), device=device).long()
        one_hot_actions = F.one_hot(actions_tensor, num_classes=num_actions)
        rews = torch.as_tensor(data.rewards, device=device)
        weighted = one_hot_actions * rews
        gammas = torch.as_tensor(data.gammas, device=device)
        score = gammas * torch.log1p(weighted + 1e-8)
        avg_score = (old_probs * score).sum(dim=1, keepdim=True)
        relative = score - avg_score
        relative = relative / (relative.std(dim=1, keepdim=True) + 1e-8)
        relative = relative - relative.max(dim=1, keepdim=True)[0]
        r_rel = torch.exp(eta * relative)
        p_weighted = old_probs * r_rel
        targets = p_weighted / p_weighted.sum(dim=1, keepdim=True)
        uniform = torch.full_like(targets, 1.0 / targets.shape[1])
        targets = (1 - label_smoothing) * targets + label_smoothing * uniform
        targets_p = Categorical(probs=targets)

    return current_p, targets_p, probs, r_rel, actions_tensor


if __name__ == "__main__":
    args = tyro.cli(Args)
    assert args.num_envs == 1, "vectorized envs are not supported"
    run_name = f"2026_DPPS__{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
            group=args.env_id.split("-")[0],
        )
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    envs = gym.vector.SyncVectorEnv(
        [make_env(args.env_id, args.seed + i, i, False, run_name) for i in range(args.num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"
    num_actions = envs.single_action_space.n

    eval_env = make_env(args.env_id, args.seed + 100, 0, True, run_name)()

    policy = PolicyNetwork(envs).to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.learning_rate)
    target_policy = PolicyNetwork(envs).to(device)
    target_policy.load_state_dict(policy.state_dict())
    target_policy.eval()
    next_eval_step = args.eval_interval

    # states and actions of the current reward interval
    history = {"obs": [], "actions": []}
    interval_length = 0

    # prioritized buffer of successful reward intervals
    rb = PrioritizedIntervalReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        optimize_memory_usage=True,
        handle_timeout_termination=False,
        alpha=args.prioritized_replay_alpha,
        beta=args.prioritized_replay_beta,
        eps=args.prioritized_replay_eps,
    )

    # FIFO buffer of recently visited states for the entropy term
    rb_visited = IntervalReplayBuffer(
        args.buffer_size,
        envs.single_observation_space,
        envs.single_action_space,
        device,
        optimize_memory_usage=True,
        handle_timeout_termination=False,
    )

    start_time = time.time()

    obs, _ = envs.reset(seed=args.seed)
    history["obs"].append(obs[0])
    for global_step in range(args.total_timesteps + 1):
        # sample an action from the softmax policy
        logits = policy(torch.Tensor(obs).to(device))
        actions = Categorical(logits=logits).sample()
        history["actions"].append(actions)

        next_obs, rewards, terminations, truncations, infos = envs.step(actions)
        interval_length += 1

        rb_visited.add(obs[0], actions, 0.0, terminations, None, infos)

        # credit assignment per reward interval: when a positive reward is observed, every
        # action in the interval is stored with the discount factor gamma^k (k steps before the reward)
        for i in range(envs.num_envs):
            if rewards[i] > 0:
                reward = np.tanh(rewards[i])
                for t in range(interval_length):
                    gamma = args.gamma ** (interval_length - 1 - t)
                    rb.add(history["obs"][t], history["actions"][t], reward, terminations, gamma, infos)
                interval_length = 0
                history["obs"].clear()
                history["actions"].clear()
            elif rewards[i] < 0 or terminations[i] or truncations[i]:
                # intervals that end without a positive reward are discarded
                interval_length = 0
                history["obs"].clear()
                history["actions"].clear()

        if "final_info" in infos:
            for info in infos["final_info"]:
                if info and "episode" in info:
                    print(f"global_step={global_step}, episodic_return={info['episode']['r']}")
                    writer.add_scalar("charts/episodic_return", info["episode"]["r"], global_step)
                    writer.add_scalar("charts/episodic_length", info["episode"]["l"], global_step)

        obs = next_obs
        history["obs"].append(obs[0])

        # training
        if global_step > args.learning_starts:
            if global_step % args.train_frequency == 0:
                data = rb.sample(args.batch_size)
                data_visited = rb_visited.sample(args.batch_size)
                if data is not None and data_visited is not None:
                    # KL regression onto the mirror-descent target, weighted by importance sampling
                    weights = torch.as_tensor(data.weights, device=device)
                    current_p, targets_p, probs, r_rel, actions_tensor = mirror_descent_target(
                        data, policy, target_policy, num_actions, args.eta, args.label_smoothing, device
                    )
                    kl_per_sample = torch.distributions.kl.kl_divergence(targets_p, current_p)
                    kl_loss = (weights * kl_per_sample).mean()

                    # entropy term on visited states
                    obs_visited = torch.as_tensor(data_visited.observations, device=device).squeeze()
                    entropy = Categorical(logits=policy(obs_visited)).entropy()
                    entropy_loss = (-args.entropy_coef * entropy).mean()

                    loss = kl_loss + entropy_loss

                    # update priorities
                    priorities = r_rel.gather(1, actions_tensor.unsqueeze(1)).squeeze()
                    priorities *= 1 + kl_per_sample.detach().abs()
                    priorities = torch.clamp(priorities, 1e-6, 10)
                    rb.update_priorities(data.indices, priorities.detach().cpu().numpy() + 1e-6)

                    if global_step % 1000 == 0:
                        print(f"current_p[0]: {np.round(probs[0].detach().cpu().numpy(), 3)}")

                    if global_step % 100 == 0:
                        writer.add_scalar("losses/positive_loss", loss.item(), global_step)
                        print("SPS:", int(global_step / (time.time() - start_time)))
                        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

            # soft update of the target network
            if global_step % args.target_network_frequency == 0:
                for target_param, param in zip(target_policy.parameters(), policy.parameters()):
                    target_param.data.copy_(args.tau * param.data + (1.0 - args.tau) * target_param.data)
                target_policy.eval()

        if global_step >= next_eval_step:
            eval_return = evaluate_policy(
                policy,
                eval_env,
                device,
                next_eval_step,
                args.eval_episodes,
                run_name,
                args.save_eval_video,
                args.track,
            )
            print(f"Evaluation at step {next_eval_step}: avg return = {eval_return}")
            writer.add_scalar("eval/episodic_return", eval_return, next_eval_step)
            next_eval_step += args.eval_interval

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.pt"
        torch.save(policy.state_dict(), model_path)
        print(f"model saved to {model_path}")

    envs.close()
    writer.close()
