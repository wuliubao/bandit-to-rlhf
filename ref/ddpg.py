"""支线 DDPG：动作是连续的数，挑不出最大的，就让 Actor 直接说，再沿着 Critic 的坡往上推（NumPy，反向传播手写）。

环境：桌上一条两关节的机械臂，大臂长 1，小臂长 0.8，每一步给两个关节各出一个 −1 到 1 的力，去够一个目标，一局 50 步。
    ω ← 0.8ω + 0.1a，θ ← θ + ω（有惯性，要提前刹车；没有算重力，也没有算两节手臂互相拽），奖励 = −(手离目标多远)
    看到 6 个数：cos 和 sin 小臂弯了多少、两个关节的 2ω、目标减手的位置（按大臂的方向量）
Actor μ(s)：6 → 64 → 64 → 2，最后套 tanh。Critic Q(s, a)：8 → 64 → 64 → 1。每走一步学一次，从池里抽 32 条：
    y = r + γ Q′(s′, μ′(s′))，Critic 往 y 挪；Actor 沿 ∂Q/∂a · ∂μ/∂θ 往上推；影子网络每步往新网络挪 τ
50 步到了只是换一局，不是真的结束，所以目标里照样加上 γQ′。
随机数：初始化、开局、噪声一条（seed），从池里抽数据一条（seed + 1000）。

    python ddpg.py        # 默认设置 3 个种子各 1 万步，再加 γ = 0.99 用和不用目标网络的两种（一分钟以内，需要 NumPy）；后面的数字是跑几个种子"""
import math
import numpy as np
from layer0 import rng, gauss

LA, LB, T_MAX, DS, DA, H = 1., .8, 50, 6, 2, 64
clip = lambda v: np.clip(v, -1, 1)


# ---------- 机械臂：s = [大臂角度, 小臂弯了多少, 两个角速度, 目标 x, 目标 y] ----------
def tip(s):
    return np.array([LA * math.cos(s[0]) + LB * math.cos(s[0] + s[1]), LA * math.sin(s[0]) + LB * math.sin(s[0] + s[1])])


def new_arm(rnd):
    R, p = .4 + 1.2 * math.sqrt(rnd()), 2 * math.pi * rnd()
    a, b = 2 * math.pi * rnd() - math.pi, 2 * math.pi * rnd() - math.pi
    return np.array([a, b, 0., 0., R * math.cos(p), R * math.sin(p)])


def look(s):
    (dx, dy), c, z = s[4:] - tip(s), math.cos(s[0]), math.sin(s[0])
    return np.array([math.cos(s[1]), math.sin(s[1]), 2 * s[2], 2 * s[3], c * dx + z * dy, c * dy - z * dx])


def move(s, a):
    w = .8 * s[2:4] + .1 * clip(np.asarray(a, float))
    n = np.concatenate([s[:2] + w, w, s[4:]])
    d = n[4:] - tip(n)
    return n, -math.hypot(d[0], d[1])


def by_hand(s):
    """手写的控制器，当标准答案：算出两个关节该转到哪，挑近的那种弯法，再按速度提前刹车"""
    wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
    d, p, best = math.hypot(s[4], s[5]), math.atan2(s[5], s[4]), None
    c = max(-1., min(1., (d * d - LA * LA - LB * LB) / (2 * LA * LB)))
    for k in (1, -1):
        b = k * math.acos(c)
        e = wrap(p - math.atan2(LB * math.sin(b), LA + LB * math.cos(b)) - s[0]), wrap(b - s[1])
        if best is None or max(map(abs, e)) < max(map(abs, best)):
            best = e
    return clip(6 * np.array(best) - 8 * s[2:4])


# ---------- 小网络 ----------
class Net:
    def __init__(self, sizes, tanh, rnd):
        self.tanh, self.P = tanh, []
        for l, (n, m) in enumerate(zip(sizes, sizes[1:])):
            s = .1 / math.sqrt(n) if l == len(sizes) - 2 else math.sqrt(2 / n)
            self.P += [np.array([gauss(rnd) * s for _ in range(n * m)]).reshape(m, n), np.zeros(m)]

    def copy(self):
        c = Net.__new__(Net)
        c.tanh, c.P = self.tanh, [p.copy() for p in self.P]
        return c

    def __call__(self, X):
        self.h = [X]
        for l in range(0, len(self.P), 2):
            X = X @ self.P[l].T + self.P[l + 1]
            X = np.maximum(X, 0) if l < len(self.P) - 2 else np.tanh(X) if self.tanh else X
            self.h.append(X)
        return X

    def back(self, g):
        """g 是损失对输出的导数，返回（每层的梯度，对输入的导数）"""
        G, K = [], len(self.P) // 2
        for l in reversed(range(K)):
            o = self.h[l + 1]
            d = g * (o > 0) if l < K - 1 else g * (1 - o * o) if self.tanh else g
            G = [d.T @ self.h[l], d.sum(0)] + G
            g = d @ self.P[2 * l]
        return G, g


class Adam:
    def __init__(self, net, lr):
        self.net, self.lr, self.t = net, lr, 0
        self.m, self.v = [np.zeros_like(p) for p in net.P], [np.zeros_like(p) for p in net.P]

    def step(self, G):
        self.t += 1
        for p, g, m, v in zip(self.net.P, G, self.m, self.v):
            m[...] = .9 * m + .1 * g
            v[...] = .999 * v + .001 * g * g
            p -= self.lr * m / (1 - .9 ** self.t) / (np.sqrt(v / (1 - .999 ** self.t)) + 1e-8)


def follow(shadow, net, tau):
    for p, q in zip(shadow.P, net.P):
        p += tau * (q - p)


# ---------- DDPG ----------
class DDPG:
    def __init__(self, gamma=.9, tau=.01, sigma=.2, B=32, lr_a=.001, lr_c=.002, warm=500, seed=1):
        self.gamma, self.tau, self.sigma, self.B, self.warm = gamma, tau, sigma, B, warm
        self.rnd, self.rb = rng(seed), rng(seed + 1000)
        self.mu, self.Q = Net([DS, H, H, DA], True, self.rnd), Net([DS + DA, H, H, 1], False, self.rnd)
        self.mu_, self.Q_ = self.mu.copy(), self.Q.copy()               # 影子（目标网络）
        self.opt_a, self.opt_c = Adam(self.mu, lr_a), Adam(self.Q, lr_c)
        self.pool, self.n, self.rets = [], 0, []
        self.s, self.t, self.G = new_arm(self.rnd), 0, 0.

    def act(self, x):
        if self.n < self.warm:                                          # 开头 10 局先乱动，攒点数据
            return np.array([2 * self.rnd() - 1, 2 * self.rnd() - 1])
        m = self.mu(x[None])[0]
        return clip(m + self.sigma * np.array([gauss(self.rnd), gauss(self.rnd)]))

    def learn(self):
        k = [int(self.rb() * len(self.pool)) for _ in range(self.B)]
        X, U, R, X2 = (np.array(c) for c in zip(*(self.pool[i] for i in k)))
        y = R + self.gamma * self.Q_(np.hstack([X2, self.mu_(X2)]))[:, 0]   # 目标：max 换成影子 Actor 会出的力
        q = self.Q(np.hstack([X, U]))[:, 0]
        self.opt_c.step(self.Q.back((2 * (q - y) / self.B)[:, None])[0])
        a = self.mu(X)                                                  # 往坡上推：Critic 对动作的导数接着往 Actor 里传
        self.Q(np.hstack([X, a]))
        dq_da = self.Q.back(np.full((self.B, 1), -1 / self.B))[1][:, DS:]
        self.opt_a.step(self.mu.back(dq_da)[0])
        follow(self.Q_, self.Q, self.tau)
        follow(self.mu_, self.mu, self.tau)

    def step(self):
        x = look(self.s)
        a = self.act(x)
        s2, r = move(self.s, a)
        self.pool.append((x, a, r, look(s2)))
        self.n, self.t, self.G, self.s = self.n + 1, self.t + 1, self.G + r, s2
        if self.n > self.warm:
            self.learn()
        if self.t == T_MAX:
            self.rets.append(self.G)
            self.s, self.t, self.G = new_arm(self.rnd), 0, 0.


def exam(pi):
    """20 局固定的题，不加噪声：平均每局得几分，最后 10 步平均离目标不到 0.1 的有几成"""
    rnd, G, ok = rng(999), 0, 0
    for s in [new_arm(rnd) for _ in range(20)]:
        rs = []
        for _ in range(T_MAX):
            s, r = move(s, pi(s))
            rs.append(r)
        G, ok = G + sum(rs) / 20, ok + (-sum(rs[-10:]) / 10 < .1) / 20
    return G, ok


def guess_and_real(L):
    """考试开局时，Critic 猜能得几分，和真的走一遍得几分（都按 γ 打折）"""
    rnd, g, z = rng(999), 0, 0
    for s in [new_arm(rnd) for _ in range(20)]:
        a = L.mu(look(s)[None])[0]
        g += L.Q(np.hstack([look(s), a])[None])[0, 0] / 20
        for t in range(math.ceil(math.log(.002) / math.log(L.gamma))):
            s, r = move(s, a if t == 0 else L.mu(look(s)[None])[0])
            z += L.gamma ** t * r / 20
    return g, z


if __name__ == '__main__':
    import sys
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    print('一动不动 %.1f 分，手写的控制器 %.1f 分' % (exam(lambda s: [0, 0])[0], exam(by_hand)[0]))
    for name, o, n in (('默认（γ = 0.9，τ = 0.01）', {}, 10000), ('γ = 0.99', dict(gamma=.99), 5000), ('γ = 0.99，不用目标网络（τ = 1）', dict(gamma=.99, tau=1), 5000)):
        for seed in range(1, S + 1):
            L = DDPG(seed=seed, **o)
            out = []
            for k in range(1, n + 1):
                L.step()
                if k in (1000, 2000, 5000, 10000):
                    e = exam(lambda s: L.mu(look(s)[None])[0])
                    out.append(f'{k} 步 {e[0]:.1f} 分，停稳 {e[1]:.0%}')
            g, z = guess_and_real(L)
            print(f'{name}，种子 {seed}：' + '；'.join(out) + f'；Critic 猜 {g:.1f}，真走一遍 {z:.1f}', flush=True)
