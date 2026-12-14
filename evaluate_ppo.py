"""Evaluate a saved PPO policy on fresh local episodes."""

import argparse

from stable_baselines3 import PPO
from tetris_env import TetrisPlacementEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="tetris_ppo")
    parser.add_argument("--games", type=int, default=10)
    args = parser.parse_args()

    model = PPO.load(args.model)
    env = TetrisPlacementEnv(max_pieces=1000)
    results = []
    for episode in range(args.games):
        obs, _ = env.reset(seed=episode + 1000)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        results.append((info["score"], info["lines"], info["pieces"]))
        print(f"game {episode + 1}: score={info['score']}, lines={info['lines']}, pieces={info['pieces']}")

    print(f"average score: {sum(x[0] for x in results) / len(results):.1f}")
    print(f"average lines: {sum(x[1] for x in results) / len(results):.1f}")
    print(f"average pieces: {sum(x[2] for x in results) / len(results):.1f}")


if __name__ == "__main__":
    main()
