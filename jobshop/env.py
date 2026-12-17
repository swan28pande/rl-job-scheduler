"""Gymnasium env: at each decision point, pick a dispatching rule for the idle machine."""
import gymnasium as gym
import numpy as np

from .sim import JobShopSim, random_instance

# Dispatching rules: key(sim, job) -> lower is chosen first
RULES = {
    "SPT": lambda s, j: s.op_time(j),          # shortest processing time
    "LPT": lambda s, j: -s.op_time(j),         # longest processing time
    "MWKR": lambda s, j: -s.remaining_work(j), # most work remaining
    "LWKR": lambda s, j: s.remaining_work(j),  # least work remaining
    "MOR": lambda s, j: -s.remaining_ops(j),   # most operations remaining
    "FIFO": lambda s, j: 0,                     # queue order
}
RULE_NAMES = list(RULES)


class JobShopEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, n_jobs=6, n_machines=4, max_dur=10):
        self.n_jobs, self.n_machines, self.max_dur = n_jobs, n_machines, max_dur
        self.action_space = gym.spaces.Discrete(len(RULES))
        # per machine: queue length, busy; global: frac done, decision machine one-hot
        self.observation_space = gym.spaces.Box(0.0, 1.0, (3 * n_machines + 1,), np.float32)

    def _obs(self):
        s, m = self.sim, self.sim.decision_machine()
        q = np.array([len(x) for x in s.queues], np.float32) / self.n_jobs
        busy = np.array(s.busy, np.float32)
        onehot = np.zeros(self.n_machines, np.float32)
        if m is not None:
            onehot[m] = 1.0
        return np.concatenate([q, busy, onehot, [s.done / self.n_jobs]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        jobs = random_instance(self.n_jobs, self.n_machines, self.np_random, self.max_dur)
        self.sim = JobShopSim(jobs, self.n_machines)
        self.sim.advance()
        return self._obs(), {}

    def step(self, action):
        s = self.sim
        m = s.decision_machine()
        key = RULES[RULE_NAMES[action]]
        j = min(s.queues[m], key=lambda j: key(s, j))
        t0 = s.env.now
        s.dispatch(m, j)
        s.advance()
        reward = -(s.env.now - t0) / self.max_dur  # sum of rewards = -makespan (scaled)
        info = {"makespan": s.env.now} if s.finished else {}
        return self._obs(), reward, s.finished, False, info
