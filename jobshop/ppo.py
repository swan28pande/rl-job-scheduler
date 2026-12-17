"""Minimal PPO (discrete actions) in PyTorch."""
import numpy as np
import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, n_actions))
        self.v = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                               nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def dist(self, obs):
        return torch.distributions.Categorical(logits=self.pi(obs))

    def value(self, obs):
        return self.v(obs).squeeze(-1)


class PPO:
    def __init__(self, obs_dim, n_actions, lr=3e-4, gamma=0.99, lam=0.95,
                 clip=0.2, epochs=4, batch_size=64, ent_coef=0.01):
        self.net = ActorCritic(obs_dim, n_actions)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.batch_size, self.ent_coef = epochs, batch_size, ent_coef

    @torch.no_grad()
    def act(self, obs, greedy=False):
        o = torch.as_tensor(obs, dtype=torch.float32)
        d = self.net.dist(o)
        a = d.probs.argmax() if greedy else d.sample()
        return int(a), float(d.log_prob(a)), float(self.net.value(o))

    def collect(self, env, n_steps):
        buf = {k: [] for k in ("obs", "act", "logp", "rew", "val", "done")}
        makespans = []
        obs, _ = env.reset()
        for _ in range(n_steps):
            a, logp, v = self.act(obs)
            nobs, r, term, trunc, info = env.step(a)
            for k, x in zip(buf, (obs, a, logp, r, v, term or trunc)):
                buf[k].append(x)
            obs = nobs
            if term or trunc:
                makespans.append(info.get("makespan"))
                obs, _ = env.reset()
        _, _, last_v = self.act(obs)
        return {k: np.array(v) for k, v in buf.items()}, last_v, makespans

    def gae(self, rew, val, done, last_v):
        adv = np.zeros_like(rew, dtype=np.float32)
        gae, next_v = 0.0, last_v
        for t in reversed(range(len(rew))):
            nonterm = 1.0 - done[t]
            delta = rew[t] + self.gamma * next_v * nonterm - val[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t], next_v = gae, val[t]
        return adv, adv + val

    def update(self, buf, last_v):
        adv, ret = self.gae(buf["rew"], buf["val"], buf["done"], last_v)
        obs = torch.as_tensor(buf["obs"], dtype=torch.float32)
        act = torch.as_tensor(buf["act"])
        old_logp = torch.as_tensor(buf["logp"], dtype=torch.float32)
        adv = torch.as_tensor(adv)
        ret = torch.as_tensor(ret, dtype=torch.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = {}
        for _ in range(self.epochs):
            for idx in torch.randperm(len(obs)).split(self.batch_size):
                d = self.net.dist(obs[idx])
                ratio = (d.log_prob(act[idx]) - old_logp[idx]).exp()
                pg = -torch.min(ratio * adv[idx],
                                ratio.clamp(1 - self.clip, 1 + self.clip) * adv[idx]).mean()
                vf = (self.net.value(obs[idx]) - ret[idx]).pow(2).mean()
                ent = d.entropy().mean()
                loss = pg + 0.5 * vf - self.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                stats = {"policy_loss": pg.item(), "value_loss": vf.item(), "entropy": ent.item()}
        return stats
