"""支线 离线强化学习：只有一堆旧记录，不许再试（NumPy，反向传播手写）。

环境：悬空的石廊，路宽 2，每步朝 8 个方向之一走 0.5，再随机滑一点（左右、前后各不超过 0.15）。
    走到东塔 +10 分，结束；走到北亭 0 分，结束；掉下去 0 分，结束。别的都是 0 分，γ = 0.95。
旧记录：两拨人各走 50 趟。一拨从西门去北亭，一拨从南码头去东塔，都离边远远的，没有人掉下去过，也没有人从西门去过东塔。
网络看到 6 个数（自己在哪，再加两组 sin、cos，近处才分得清），6 → 64 → 64 → 8，每个方向一个数。
    照抄 G：交叉熵，猜那拨人会往哪走
    离线 DQN：y = r + γ max Q′(s′, a′)，和第7层一样，只是池子不再变
    BCQ：只在照抄的网络觉得“有人会走”的方向里挑最大的，G(a|s) / max G ≥ τ
    CQL：损失里多加一项 α (log Σ exp Q(s, a) − Q(s, 记录里的 a))，没人走的往下压，有人走的往上抬
池子不变，目标网络每 100 次才换一次，所以每 100 次把所有的 y 一起算好。学 4,000 次，每次 64 步，学习率从 0.003 直线降到 0。
随机数：记录 seed + 500，照抄 seed + 700，学 Q 的 seed，考试 77。

    python offline.py        # 种子 1 到 3，各种学法（一两分钟）；后面的数字是跑几个种子"""
import math
import numpy as np
from layer0 import rng, gauss
from ddpg import Net, Adam

ROAD = [(0, 3.5, 12, 5.5), (5, 0, 7, 9), (0, 3.5, 2, 7.5), (10, 3.5, 12, 7.5)]     # 四块石廊：x0, y0, x1, y1
WEST, SOUTH, PAV, TOWER, MID = (1, 6.8), (6, .7), (6, 8.3), (11, 6.8), (6, 4.5)
STEP, SLIP, NEAR, GAMMA, ITS, B, SYNC = .5, .15, .6, .95, 4000, 64, 100
MOVE = [(STEP * math.cos(a * math.pi / 4), STEP * math.sin(a * math.pi / 4)) for a in range(8)]
WAYS = dict(w=[WEST, (1, 4.5), MID, PAV], s=[SOUTH, MID, (11, 4.5), TOWER], x=[WEST, (1, 4.5), (11, 4.5), TOWER])   # x：真的从西门走到东塔的高手


# ---------- 石廊 ----------
def on(x, y):
    return any(a <= x <= c and b <= y <= d for a, b, c, d in ROAD)


def go(s, a, r):
    """走一步：到了哪、得几分、完了没有、怎么完的"""
    x, y = s[0] + MOVE[a][0] + (r() * 2 - 1) * SLIP, s[1] + MOVE[a][1] + (r() * 2 - 1) * SLIP
    if not on(x, y):
        return (x, y), 0, True, '掉下去'
    for c, g, name in ((TOWER, 10, '东塔'), (PAV, 0, '北亭')):
        if math.hypot(x - c[0], y - c[1]) < NEAR:
            return (x, y), g, True, name
    return (x, y), 0, False, ''


def see(s):
    u, v = s[0] - 6, s[1] - 4.5
    return [u / 6, v / 4.5, math.sin(math.pi * u / 2), math.cos(math.pi * u / 2), math.sin(math.pi * v / 2), math.cos(math.pi * v / 2)]


# ---------- 旧记录 ----------
def safe(s, a, m=.35):
    x, y = s[0] + MOVE[a][0], s[1] + MOVE[a][1]
    return on(x - m, y - m) and on(x + m, y - m) and on(x - m, y + m) and on(x + m, y + m)


def jitter(c, r):
    return c[0] + r() - .5, c[1] + r() - .5


def walk(kind, r, bold=0):
    """一个人走一趟：朝下一个路口走，方向晃一晃，落脚的地方离边至少 0.35；r 是乱走，最多 50 步。
    bold：每一步有这么大的概率不管三七二十一随便迈，会掉下去（页面上没有用，只拿来对照）"""
    D = []
    if kind == 'r':
        while True:
            s = r() * 12, r() * 9
            if on(s[0] - .35, s[1] - .35) and on(s[0] + .35, s[1] + .35) and on(s[0] - .35, s[1] + .35) and on(s[0] + .35, s[1] - .35):
                break
    else:
        way, k = WAYS[kind], 1
        s = jitter(way[0], r)
    for _ in range(50 if kind == 'r' else 120):
        if kind == 'r':
            while True:
                a = int(r() * 8)
                if safe(s, a):
                    break
        else:
            while k < len(way) - 1 and math.hypot(s[0] - way[k][0], s[1] - way[k][1]) < .7:
                k += 1
            h, q = math.atan2(way[k][1] - s[1], way[k][0] - s[0]), 0
            while True:
                a = math.floor((h + (.6 + .12 * q) * gauss(r)) / (math.pi / 4) + .5) % 8
                if safe(s, a):
                    break
                q += 1
        if bold and r() < bold:
            a = int(r() * 8)
        s2, g, done, end = go(s, a, r)
        D.append((s, a, g, s2, done, end))
        s = s2
        if done:
            break
    return D


def records(n, seed, kinds='ws', bold=0):
    r = rng(seed + 500)
    return [walk(kinds[i % len(kinds)], r, bold) for i in range(n)]


# ---------- 四种学法 ----------
def soft(z):
    e = np.exp(z - z.max(1)[:, None])
    return e / e.sum(1)[:, None]


class Pool:
    def __init__(self, trips):
        D = [d for t in trips for d in t]
        self.n = len(D)
        self.X, self.X2 = np.array([see(d[0]) for d in D]), np.array([see(d[3]) for d in D])
        self.A, self.R = np.array([d[1] for d in D]), np.array([d[2] for d in D], float)
        self.go_on = 1. - np.array([d[4] for d in D])


def copy_them(P, seed, its=2000):
    """照抄：看到这个位置，那拨人会往哪走"""
    r = rng(seed + 700)
    G = Net([6, 64, 64, 8], False, r)
    op = Adam(G, .003)
    for k in range(its):
        op.lr = .003 * (1 - k / its)
        i = [int(r() * P.n) for _ in range(B)]
        g = soft(G(P.X[i]))
        g[np.arange(B), P.A[i]] -= 1
        op.step(G.back(g / B)[0])
    return G


def allow(G, X, tau):
    """BCQ：照抄的网络觉得有人会走的方向，才许挑"""
    p = soft(G(X))
    return p >= tau * p.max(1)[:, None]


def learn(P, seed, G=None, tau=0, alpha=0, its=ITS, watch=None):
    """G 和 tau 给了就是 BCQ，alpha 给了就是 CQL，都不给就是离线 DQN"""
    r = rng(seed)
    Q = Net([6, 64, 64, 8], False, r)
    op, ok, j = Adam(Q, .003), allow(G, P.X2, tau) if tau else np.ones((P.n, 8), bool), np.arange(B)
    for k in range(its):
        if k % SYNC == 0:
            y = P.R + GAMMA * P.go_on * np.where(ok, Q(P.X2), -np.inf).max(1)
            if watch:
                watch(k, Q)
        op.lr = .003 * (1 - k / its)
        i = [int(r() * P.n) for _ in range(B)]
        q, a = Q(P.X[i]), P.A[i]
        g = np.zeros((B, 8))
        g[j, a] = q[j, a] - y[i]
        if alpha:
            g += alpha * soft(q)
            g[j, a] -= alpha
        op.step(Q.back(g / B)[0])
    return Q


def pick(Q, G=None, tau=0):
    def pi(s):
        X = np.array([see(s)])
        q = Q(X)[0]
        return int((np.where(allow(G, X, tau)[0], q, -np.inf) if tau else q).argmax())
    return pi


def exam(pi, start, n=50):
    """从同一个门口出发走 n 趟：各有几趟走到东塔、北亭、掉下去、120 步还没完；平均得几分（打过折的）"""
    r, c, G = rng(77), dict(东塔=0, 北亭=0, 掉下去=0, 没走完=0), 0
    for _ in range(n):
        s = jitter(start, r)
        for t in range(120):
            s, g, done, end = go(s, pi(s), r)
            if done:
                G += g * GAMMA ** t / n
                break
        c[end if done else '没走完'] += 1
    return c, G


# ---------- 尺子：知道规则的话，每个方向真的值几分（第3层的价值迭代，格子 0.1，滑动取 3 × 3 个点） ----------
def truth(sweeps=80):
    nx, ny, h = 121, 91, .1
    X, Y = np.meshgrid(np.arange(nx) * h, np.arange(ny) * h)
    ON = np.vectorize(on)(np.round(X, 9), np.round(Y, 9))
    V, plan = np.zeros((ny, nx)), []
    for a in range(8):
        for u in (-.1, 0, .1):
            for v in (-.1, 0, .1):
                x, y = X + MOVE[a][0] + u, Y + MOVE[a][1] + v
                ok = np.vectorize(on)(x, y)
                T, F = np.hypot(x - TOWER[0], y - TOWER[1]) < NEAR, np.hypot(x - PAV[0], y - PAV[1]) < NEAR
                i, j = np.clip(np.floor(x / h).astype(int), 0, nx - 2), np.clip(np.floor(y / h).astype(int), 0, ny - 2)
                plan.append((a, i, j, x / h - i, y / h - j, ok & T, ok & ~T & ~F))
    for _ in range(sweeps):
        Q = np.zeros((8, ny, nx))
        for a, i, j, p, q, T, K in plan:
            W = (1 - q) * ((1 - p) * V[j, i] + p * V[j, i + 1]) + q * ((1 - p) * V[j + 1, i] + p * V[j + 1, i + 1])
            Q[a] += (10 * T + GAMMA * K * W) / 9
        V = np.where(ON, Q.max(0), 0)
    return Q


def true_q(Q, s):
    return Q[:, round(s[1] * 10), round(s[0] * 10)]


if __name__ == '__main__':
    import sys
    S = range(1, (int(sys.argv[1]) if len(sys.argv) > 1 else 3) + 1)
    TQ = truth()
    print(f'知道规则、走得最好：从西门出发值 {true_q(TQ, WEST).max():.1f} 分，从南码头出发值 {true_q(TQ, SOUTH).max():.1f} 分')
    for s in S:
        T = records(100, s)
        P, G = Pool(T), None
        G = copy_them(P, s)
        print(f'种子 {s}：{P.n} 步记录，' + '，'.join(f'{e} {sum(t[-1][5] == e for t in T)} 趟' for e in ('北亭', '东塔', '掉下去')))
        for name, Q, g, tau in (('照抄', G, None, 0), ('离线 DQN', learn(P, s), None, 0), ('BCQ，τ = 0.3', learn(P, s, G, .3), G, .3), ('CQL，α = 0.3', learn(P, s, alpha=.3), None, 0)):
            pi = pick(Q, g, tau)
            row = [exam(pi, w) for w in (WEST, SOUTH)]
            v = '' if name == '照抄' else f'；自己猜西门值 {Q(np.array([see(WEST)])).max():.1f} 分'
            print(f'  {name}：' + '；'.join(f'从{n}出发 ' + '，'.join(f'{k} {v}' for k, v in c.items() if v) for n, (c, _) in zip(('西门', '南码头'), row)) + v, flush=True)
