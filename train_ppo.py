"""Optional PPO training run. Requires gymnasium and stable-baselines3."""

import argparse

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from tetris_env import TetrisPlacementEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--name", default="tetris_ppo")
    args = parser.parse_args()

    env = make_vec_env(TetrisPlacementEnv, n_envs=args.envs)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log="./tensorboard_logs/",
    )
    model.learn(total_timesteps=args.steps)
    model.save(args.name)
    env.close()
    print(f"Saved model: {args.name}.zip")


if __name__ == "__main__":
    main()
