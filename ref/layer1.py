"""第1层 ε-贪心、UCB、汤普森采样的 Python 参考实现。
随机数和 nnviz.js 的 NV.rng / NV.gauss 完全一样；页面里的 JS 逐行照着写，结果可以逐位对比。

同一串随机数：每台机器一条自己的噪声流，第 n 次拉第 a 台拿到的噪声，三种方法都一样。
智能体自己的随机数（ε 的硬币、汤普森的抽样）另用一条流。
"""
import math
from layer0 import rng, gauss, machines

K = 5

class Run:
    def __init__(s, mu, method='ts', eps=.1, c=2., seedE=1, seedA=2):
        s.mu = list(mu); s.method, s.eps, s.c = method, eps, c
        s.rArm = [rng(seedE * 97 + a * 13 + 1) for a in range(K)]
        s.rA = rng(seedA)
        s.Q = [0.] * K; s.N = [0] * K; s.S = [0.] * K
        s.t = 0; s.total = 0.; s.regret = 0.; s.nBest = 0; s.reg = []; s.last = None
        s.best = max(range(K), key=lambda k: (s.mu[k], -k))

    def bonus(s, k):            # UCB 的不确定性奖励
        return math.inf if s.N[k] == 0 else s.c * math.sqrt(math.log(s.t) / s.N[k])

    def choose(s):
        info = {}
        if s.method == 'eps':
            if s.rA() < s.eps:
                a = int(s.rA() * K); info['explore'] = True
            else:
                m = max(s.Q); g = [k for k in range(K) if s.Q[k] == m]
                a = g[int(s.rA() * len(g))] if len(g) > 1 else g[0]
        elif s.method == 'ucb':
            untried = [k for k in range(K) if s.N[k] == 0]
            if untried:
                a = untried[0]
            else:
                U = [s.Q[k] + s.bonus(k) for k in range(K)]
                a = max(range(K), key=lambda k: (U[k], -k))
        else:                    # 汤普森：先验 N(0,1)，噪声方差 1 → 后验 N(S/(N+1), 1/(N+1))
            th = [s.S[k] / (s.N[k] + 1) + gauss(s.rA) / math.sqrt(s.N[k] + 1) for k in range(K)]
            a = max(range(K), key=lambda k: (th[k], -k)); info['theta'] = th
        return a, info

    def pull(s):
        a, info = s.choose()
        r = s.mu[a] + gauss(s.rArm[a])
        s.N[a] += 1; s.S[a] += r; qOld = s.Q[a]; s.Q[a] += (r - s.Q[a]) / s.N[a]
        s.t += 1; s.total += r; s.regret += s.mu[s.best] - s.mu[a]; s.nBest += a == s.best
        s.reg.append(s.regret)
        s.last = dict(a=a, r=r, qOld=qOld, **info)
        return a, r

def compare(mu, eps=.1, c=2., runs=200, T=1000):
    """三种方法各跑 runs 次，返回每一步的平均后悔值"""
    out = {}
    for m in ('eps', 'ucb', 'ts'):
        acc = [0.] * T
        for i in range(1, runs + 1):
            R = Run(mu, m, eps, c, seedE=i, seedA=i + 5000)
            for t in range(T):
                R.pull(); acc[t] += R.regret
        out[m] = [v / runs for v in acc]
    return out

if __name__ == '__main__':
    mu = machines(20261217)
    print('默认机器 μ =', mu)
    for m in ('eps', 'ucb', 'ts'):
        R = Run(mu, m, seedE=1, seedA=2)
        for _ in range(1000): R.pull()
        print(f'{m:4s} 单次 1000 次：后悔值 {R.regret:7.3f}  拉中最好 {R.nBest/10:5.1f}%  N={R.N}  Q={[round(q,4) for q in R.Q]}')
    cmp = compare(mu)
    print('200 次平均（t=100, 500, 1000）：', {m: [round(v[i], 2) for i in (99, 499, 999)] for m, v in cmp.items()})
