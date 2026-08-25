"""Watch a model trained by ``train.py``."""

from __future__ import annotations

import argparse

import gymnasium as gym
import numpy as np
import stable_retro
from gymnasium import spaces
from stable_baselines3 import PPO

from learn_mario.train import ActionReducer, FrameRepeat, GAME, OneLife, RAM_ADDRESSES, STATE


def terminal_reason(terminated: bool, truncated: bool, ram: np.ndarray) -> str:
    """Explain why the emulator ended the episode."""
    world_x = (int(ram[0x071A]) << 8) | int(ram[0x071C])
    world_x += int(ram[0x03AD])
    lives = int(ram[0x075A])

    if truncated:
        return "time limit"
    if world_x >= 3200:
        return f"level clear (world_x={world_x})"
    if lives < 100:
        return f"life lost or game over (world_x={world_x}, lives={lives})"
    if terminated:
        return f"emulator terminal state (world_x={world_x}, lives_byte={lives})"
    return f"episode ended (world_x={world_x}, lives_byte={lives})"


def make_env() -> gym.Env:
    """Build the same 9-feature observation pipeline used during training."""
    env = stable_retro.make(
        GAME,
        state=STATE,
        render_mode="human",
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
    return FrameRepeat(env, repeat=4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="output/models/minimal_ppo.zip")
    parser.add_argument("--steps", type=int, default=0, help="0 means run until Ctrl+C")
    parser.add_argument("--episodes", type=int, default=1, help="episodes to play; 0 means keep looping")
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()

    model = PPO.load(args.checkpoint, device="cpu")
    env = make_env()
    observation, _ = env.reset()
    steps = 0
    episodes = 0

    print(f"Watching {args.checkpoint}. Press Ctrl+C to stop.")
    try:
        while not args.steps or steps < args.steps:
            model_observation = np.expand_dims(observation, axis=0)
            action, _ = model.predict(model_observation, deterministic=not args.stochastic)
            observation, _, terminated, truncated, _ = env.step(int(action[0]))
            steps += 1
            if terminated or truncated:
                episodes += 1
                ram = np.asarray(env.unwrapped.get_ram())
                reason = terminal_reason(terminated, truncated, ram)
                print(f"Episode {episodes} finished: {reason}")
                if args.episodes and episodes >= args.episodes:
                    break
                observation, _ = env.reset()
    except KeyboardInterrupt:
        print("\nStopped.")
    else:
        try:
            input("\nRun finished. Press Enter to close the game window...")
        except EOFError:
            pass
    finally:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
