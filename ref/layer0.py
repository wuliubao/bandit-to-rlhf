"""第0层 多臂老虎机的 Python 参考实现。
随机数与 nnviz.js 的 NV.rng / NV.gauss 完全一致，用来核对页面上的数，并挑选三个小实验的种子。"""
import math, sys, json

M = 0xffffffff
def imul(a, b): return (a * b) & M

def rng(seed):
    s = [int(seed) & M]
    def f():
        s[0] = (s[0] + 0x6D2B79F5) & M
        t = s[0]
        t = imul(t ^ (t >> 15), 1 | t)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & M) ^ t
        return ((t ^ (t >> 14)) & M) / 4294967296
    return f

def gauss(r):
    u = 0
    while not u: u = r()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * r())

K, H = 5, 10

def machines(seed):
    r = rng(seed)
    return [round(gauss(r), 2) for _ in range(K)]

class Bandit:
    def __init__(s, mu, eps=.1, alpha='avg', q0=0., swap=False, seedE=1, seedA=2):
        s.mu0 = list(mu); s.eps, s.alpha, s.q0, s.swap = eps, alpha, q0, swap
        s.seedE, s.seedA = seedE, seedA; s.reset()
    def reset(s):
        s.mu = list(s.mu0); s.rE = rng(s.seedE); s.rA = rng(s.seedA)
        s.Q = [s.q0] * K; s.N = [0] * K; s.hist = [[] for _ in range(K)]
        s.t = 0; s.total = 0.; s.regret = 0.; s.nBest = 0; s.recent = []; s.ma = []
    def best(s): return max(range(K), key=lambda k: (s.mu[k], -k))
    def greedy(s):
        m = max(s.Q); return [k for k in range(K) if s.Q[k] == m]
    def pull(s):
        if s.swap and s.t == 300:
            b = s.best(); w = min(range(K), key=lambda k: (s.mu[k], k))
            s.mu[b], s.mu[w] = s.mu[w], s.mu[b]
        if s.rA() < s.eps: a = int(s.rA() * K)
        else:
            g = s.greedy(); a = g[int(s.rA() * len(g))] if len(g) > 1 else g[0]
        r = s.mu[a] + gauss(s.rE)
        s.N[a] += 1
        al = 1 / s.N[a] if s.alpha == 'avg' else 0.1
        d = r - s.Q[a]; s.Q[a] += al * d
        s.hist[a] = (s.hist[a] + [r])[-H:]
        b = s.best(); s.t += 1; s.total += r; s.regret += s.mu[b] - s.mu[a]
        s.nBest += a == b
        s.recent = (s.recent + [r])[-50:]; s.ma.append(sum(s.recent) / len(s.recent))
        s.last = dict(a=a, r=r, d=d, al=al)
        return a, r
    def pi(s):
        g = s.greedy(); return [s.eps / K + (1 - s.eps) * (k in g) / len(g) for k in range(K)]

if __name__ == '__main__':
    # 1. 增量更新（α = 1/n）和样本平均完全一样
    b = Bandit(machines(20261217), eps=.1)
    allr = [[] for _ in range(K)]
    for _ in range(500):
        a, r = b.pull(); allr[a].append(r)
    err = max(abs(b.Q[k] - sum(allr[k]) / len(allr[k])) for k in range(K) if allr[k])
    print('增量更新 vs 样本平均 最大差', err)
    print('mu', b.mu, 'Q', [round(q, 4) for q in b.Q], 'N', b.N)
    print('t', b.t, 'avg', round(b.total / b.t, 4), 'regret', round(b.regret, 3), 'best%', round(b.nBest / b.t, 3))
    print('pi', [round(p, 3) for p in b.pi()])
