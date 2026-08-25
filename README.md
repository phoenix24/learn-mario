## Learn Mario

Small PPO experiment for training an agent to play Super Mario Bros. 1-1
through Stable-Retro.

Install dependencies and run training with:

```bash
uv sync
uv run python -m learn_mario.train --steps 100000
```

The checkpoint is saved to `output/models/minimal_ppo.zip`.

Watch one episode with:

```bash
uv run python -m learn_mario.watch --checkpoint output/models/minimal_ppo.zip
```

The trainer uses RAM observations, a reduced action set, a simple progress
reward, and PPO. A legally obtained ROM must be imported into Stable-Retro
before training.
