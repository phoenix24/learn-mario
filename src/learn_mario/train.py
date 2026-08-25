"""Small, readable PPO trainer for Super Mario Bros.

This is intentionally separate from ``train_smb.py``. It keeps only the
pieces needed to understand the basic experiment:

    Retro environment -> RAM features -> small action set -> reward -> PPO

Run from the project directory after importing the ROM and installing the
dependencies:

    python -m learn_mario.train --steps 100000
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import stable_retro
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv


GAME = "SuperMarioBros-Nes-v0"
STATE = "Level1-1.state"

# Original stable-retro DISCRETE action ids:
# noop, left/right, run, jump, and useful combinations.
ACTIONS = [0, 6, 3, 9, 15, 12, 18, 24, 21, 27, 33, 30]

# A small RAM observation: camera/player position, enemies, lives, and coins.
RAM_ADDRESSES = [
    0x071C,  # camera x, low byte
    0x071A,  # camera x, high byte
    0x03AD,  # player x on screen
    0x03AE,  # enemy x positions
    0x03B8,  # player y
    0x03B0,
    0x03B2,
    0x075A,  # lives
    0x075E,  # coins
]


def world_x(ram: np.ndarray) -> int:
    """Approximate Mario's world position from emulator RAM."""
    camera = (int(ram[0x071A]) << 8) | int(ram[0x071C])
    return camera + int(ram[0x03AD])


def make_env() -> gym.Env:
    """Create one environment with normalized RAM observations."""
    env = stable_retro.make(
        GAME,
        state=STATE,
        render_mode="rgb_array",
        use_restricted_actions=stable_retro.Actions.DISCRETE,
    )

    observation_space = spaces.Box(
        low=0.0, high=1.0, shape=(len(RAM_ADDRESSES),), dtype=np.float32
    )

    def read_ram(_observation):
        ram = np.asarray(env.unwrapped.get_ram())
        return np.array([ram[address] for address in RAM_ADDRESSES], dtype=np.float32) / 255.0

    env = gym.wrappers.TransformObservation(env, read_ram, observation_space)
    env = ActionReducer(env)
    env = OneLife(env)
    env = ProgressReward(env)
    env = FrameRepeat(env, repeat=4)
    return env


class ActionReducer(gym.ActionWrapper):
    """Expose a small action space instead of all 36 button combinations."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.action_space = spaces.Discrete(len(ACTIONS))

    def action(self, action):
        return ACTIONS[int(action)]


class OneLife(gym.Wrapper):
    """End an episode as soon as Mario loses a life."""

    def reset(self, **kwargs):
        self.previous_lives = None
        return super().reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        lives = int(self.env.unwrapped.get_ram()[0x075A])
        if self.previous_lives is not None and lives < self.previous_lives:
            terminated = True
        self.previous_lives = lives
        return observation, reward, terminated, truncated, info


class ProgressReward(gym.Wrapper):
    """Reward forward movement, penalize death, and reward reaching the flag."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.previous_x = 0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.previous_x = world_x(np.asarray(self.env.unwrapped.get_ram()))
        return observation, info

    def step(self, action):
        observation, _, terminated, truncated, info = self.env.step(action)
        ram = np.asarray(self.env.unwrapped.get_ram())
        current_x = world_x(ram)
        reward = float(np.clip(current_x - self.previous_x, -4, 16))
        self.previous_x = current_x

        if terminated:
            reward -= 15.0
        if current_x >= 3200:
            reward += 1000.0
            terminated = True
            info["level_cleared"] = True

        info["world_x"] = current_x
        return observation, reward, terminated, truncated, info


class FrameRepeat(gym.Wrapper):
    """Hold an action for several emulator frames and add the rewards."""

    def __init__(self, env: gym.Env, repeat: int):
        super().__init__(env)
        self.repeat = repeat

    def step(self, action):
        total_reward = 0.0
        for _ in range(self.repeat):
            observation, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return observation, total_reward, terminated, truncated, info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--out", type=Path, default=Path("output/models/minimal_ppo"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    env = DummyVecEnv([lambda: Monitor(make_env())])

    model = PPO(
        "MlpPolicy",
        env,
        policy_kwargs={"net_arch": [128, 128]},
        n_steps=1024,
        batch_size=256,
        learning_rate=2.5e-4,
        verbose=1,
    )
    model.learn(total_timesteps=args.steps)
    model.save(args.out)
    env.close()
    print(f"saved {args.out}.zip")


if __name__ == "__main__":
    main()
