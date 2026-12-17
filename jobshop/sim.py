"""SimPy discrete-event job shop. Each job is a sequence of (machine, duration) ops."""
import numpy as np
import simpy


def random_instance(n_jobs, n_machines, rng, max_dur=10):
    """Each job visits every machine once in random order."""
    return [
        [(int(m), int(rng.integers(1, max_dur + 1))) for m in rng.permutation(n_machines)]
        for _ in range(n_jobs)
    ]


class JobShopSim:
    def __init__(self, jobs, n_machines):
        self.jobs = jobs
        self.n_machines = n_machines
        self.env = simpy.Environment()
        self.machines = [simpy.Resource(self.env, capacity=1) for _ in range(n_machines)]
        self.next_op = [0] * len(jobs)
        self.queues = [[] for _ in range(n_machines)]  # job ids waiting per machine
        self.busy = [False] * n_machines
        self.done = 0
        for j in range(len(jobs)):
            self._enqueue(j)

    def _enqueue(self, j):
        if self.next_op[j] < len(self.jobs[j]):
            m, _ = self.jobs[j][self.next_op[j]]
            self.queues[m].append(j)
        else:
            self.done += 1

    def _process(self, j, m, dur):
        with self.machines[m].request() as req:
            yield req
            yield self.env.timeout(dur)
        self.busy[m] = False
        self.next_op[j] += 1
        self._enqueue(j)

    def decision_machine(self):
        """First idle machine with a non-empty queue, or None."""
        for m in range(self.n_machines):
            if not self.busy[m] and self.queues[m]:
                return m
        return None

    def dispatch(self, m, j):
        self.queues[m].remove(j)
        self.busy[m] = True
        _, dur = self.jobs[j][self.next_op[j]]
        self.env.process(self._process(j, m, dur))

    def advance(self):
        """Run the simulation until a dispatch decision is needed or all jobs finish."""
        while self.decision_machine() is None and self.done < len(self.jobs):
            self.env.step()

    @property
    def finished(self):
        return self.done == len(self.jobs)

    def remaining_work(self, j):
        return sum(d for _, d in self.jobs[j][self.next_op[j]:])

    def remaining_ops(self, j):
        return len(self.jobs[j]) - self.next_op[j]

    def op_time(self, j):
        return self.jobs[j][self.next_op[j]][1]
