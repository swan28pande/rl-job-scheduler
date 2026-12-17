"""Train a PPO dispatching policy on JobShop-v0 and log to MLflow."""
import argparse

import gymnasium as gym
import mlflow
import numpy as np
import torch

import jobshop  # noqa: F401  (registers JobShop-v0)
from jobshop.env import RULE_NAMES
from jobshop.ppo import PPO


def evaluate(env, policy_fn, episodes=20, seed=10_000):
    spans = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        while not done:
            obs, _, done, _, info = env.step(policy_fn(obs))
        spans.append(info["makespan"])
    return float(np.mean(spans))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--machines", type=int, default=4)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--steps", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    env = gym.make("JobShop-v0", n_jobs=args.jobs, n_machines=args.machines)
    env.reset(seed=args.seed)
    agent = PPO(env.observation_space.shape[0], env.action_space.n, lr=args.lr)

    mlflow.set_experiment("rl-job-scheduler")
    with mlflow.start_run():
        mlflow.log_params(vars(args))
        for i, rule in enumerate(RULE_NAMES):
            mlflow.log_metric(f"baseline_{rule}", evaluate(env, lambda _o, a=i: a))

        for it in range(args.iterations):
            buf, last_v, spans = agent.collect(env, args.steps)
            stats = agent.update(buf, last_v)
            stats["train_makespan"] = float(np.mean(spans)) if spans else float("nan")
            mlflow.log_metrics(stats, step=it)
            if it % 10 == 0 or it == args.iterations - 1:
                ev = evaluate(env, lambda o: agent.act(o, greedy=True)[0])
                mlflow.log_metric("eval_makespan", ev, step=it)
                print(f"iter {it:3d}  train {stats['train_makespan']:.1f}  eval {ev:.1f}")

        torch.save(agent.net.state_dict(), "policy.pt")
        mlflow.log_artifact("policy.pt")


if __name__ == "__main__":
    main()
