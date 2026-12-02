"""Tabular Q-learning agent for one four-way junction (no external dependencies).

Usage:  python rl_agent.py            # train, evaluate, save q_table.json
        python rl_agent.py eval       # evaluate an existing q_table.json
"""
import json, os, random, sys

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "q_table.json")
ARR = [1.6, 1.6, .5, .5]      # N, S, E, W demand multipliers (NS is the busy axis)
MIN_GREEN, MAX_GREEN, CLEAR = 6, 45, 2


class Junction:
    """Queues for N,S,E,W. Phase 0 = north-south green, 1 = east-west green."""
    def __init__(s, rate=14, seed=None):
        s.rng, s.rate = random.Random(seed), rate
        s.q, s.ph, s.t, s.sw, s.served = [0] * 4, 0, 0.0, 0.0, 0

    def step(s, switch, dt=.5):
        for i in range(4):
            if s.rng.random() < s.rate * ARR[i] / 60 * dt:
                s.q[i] += 1
        s.t += dt
        if s.sw > 0:
            s.sw -= dt
        else:
            for i in ((2, 3) if s.ph else (0, 1)):
                if s.q[i] and s.rng.random() < .5 * dt:
                    s.q[i] -= 1; s.served += 1
            if switch:
                s.ph ^= 1; s.t = 0.0; s.sw = CLEAR
        return sum(s.q)


def bucket(n):
    return sum(n > c for c in (0, 3, 8, 15, 30, 60, 100))


def state_key(ns, ew, ph, t):
    return "%d,%d,%d,%d" % (bucket(ns), bucket(ew), ph, min(int(t // 8), 3))


def choose(q, ns, ew, ph, t):
    """Greedy action (0 keep, 1 switch) from a loaded Q-table; None if state unseen."""
    v = q.get(state_key(ns, ew, ph, t))
    return None if v is None else int(v[1] > v[0])


def rule_policy(j):
    g, r = ((j.q[2] + j.q[3], j.q[0] + j.q[1]) if j.ph else (j.q[0] + j.q[1], j.q[2] + j.q[3]))
    return (g == 0 and r > 0) or r > g * 1.5 + 2


def fixed_policy(j):
    return j.t >= 25


def make_rl_policy(q):
    def p(j):
        a = choose(q, j.q[0] + j.q[1], j.q[2] + j.q[3], j.ph, j.t)
        return bool(a) if a is not None else rule_policy(j)   # fallback for unseen states
    return p


def allowed(j, want):
    """Safety layer shared by every controller: min green, clearance gap, max green."""
    if j.sw > 0 or j.t < MIN_GREEN:
        return False
    return want or j.t >= MAX_GREEN


def evaluate(policy, rate, seed, steps=3600):
    j, tot = Junction(rate, seed), 0
    sw = False
    for n in range(steps):
        if n % 4 == 0:
            sw = allowed(j, policy(j))
        tot += j.step(sw); sw = False
    return tot / steps, j.served


def train(episodes=2500, alpha=.1, gamma=.95, seed=1):
    rng, Q = random.Random(seed), {}
    for ep in range(episodes):
        eps = max(.05, 1 - ep / (episodes * .7))
        j = Junction(rng.randint(5, 14), seed=rng.random())
        for _ in range(225):                       # 225 decisions x 4 steps x 0.5 s = 15 min
            s = state_key(j.q[0] + j.q[1], j.q[2] + j.q[3], j.ph, j.t)
            q = Q.setdefault(s, [0.0, 0.0])
            a = rng.randint(0, 1) if rng.random() < eps else int(q[1] > q[0])
            sw, acc = allowed(j, a == 1), 0
            for _ in range(4):
                acc += j.step(sw); sw = False
            r = -acc / 4 / 10
            s2 = state_key(j.q[0] + j.q[1], j.q[2] + j.q[3], j.ph, j.t)
            q2 = Q.setdefault(s2, [0.0, 0.0])
            q[a] += alpha * (r + gamma * max(q2) - q[a])
    return Q


def report(Q, seeds=20):
    pols = {"Fixed 25 s": fixed_policy, "Queue rule": rule_policy, "Q-learning": make_rl_policy(Q)}
    print("%-12s %-8s %-12s %s" % ("Controller", "Rate/min", "Avg queue", "Served"))
    for rate in (6, 9, 12):
        for name, p in pols.items():
            r = [evaluate(p, rate, 1000 + s) for s in range(seeds)]
            print("%-12s %-8d %-12.2f %.0f" % (name, rate, sum(x[0] for x in r) / seeds, sum(x[1] for x in r) / seeds))


if __name__ == "__main__":
    if "eval" in sys.argv and os.path.exists(PATH):
        Q = json.load(open(PATH))
    else:
        Q = train()
        json.dump(Q, open(PATH, "w"))
        print("trained %d states, saved to %s" % (len(Q), PATH))
    report(Q)
