# RL Job-Shop Scheduler

An RL agent that learns **dispatching policies** for job-shop scheduling. The shop runs as a
**SimPy** discrete-event simulation behind a custom **Gymnasium** environment; the agent is trained
with **PPO** in **PyTorch**, and runs are tracked with **MLflow**.

## How it works

- `jobshop/sim.py`: SimPy job shop. Each job visits a sequence of machines with set durations.
- `jobshop/env.py`: `JobShop-v0`. Whenever a machine goes idle with jobs queued, the agent picks a
  dispatching rule (SPT, LPT, MWKR, LWKR, MOR, FIFO) to choose the next job. The reward is the
  negative elapsed simulation time, so the episode return is the negative makespan.
- `jobshop/ppo.py`: minimal PPO with GAE and a clipped objective.
- `train.py`: training loop. Logs baseline rules, losses and eval makespan to MLflow.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
MLFLOW_TRACKING_URI=sqlite:///mlflow.db python train.py --jobs 6 --machines 4 --iterations 50
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://127.0.0.1:5000
```

Compare `eval_makespan` against the `baseline_*` metrics to see whether the learned policy beats
fixed dispatching rules.
