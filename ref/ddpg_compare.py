"""支线 DDPG 的对照：同一条机械臂、同样大小的网络、同样的考试，换几种学法比谁省步数。

    DQN 3 档 / 5 档   每个关节的力切成 3 档或 5 档，两个关节一共 9 个或 25 个动作，每个动作一个 Q（目标用 Double，回放和软更新都和 DDPG 一样）
    PPO               动作从正态分布里抽，均值由网络出，标准差是两个单独学的数；每 500 步学一次，反复 10 遍
    TD3               DDPG 加三处修补：两个 Critic 取小的那个，Actor 隔一步学一次，目标里的动作加一点噪声

几种学法的设定都是先用几个种子试几组、挑表现好的定下来的。

    python ddpg_compare.py        # 每种 3 个种子（几分钟）；后面的数字是跑几个种子"""
import math
import numpy as np
from layer0 import rng, gauss
from ddpg import *


def batch(L, k):
    return (np.array(c) for c in zip(*(L.pool[i] for i in k)))


class DQN:
    def __init__(self, K=3, gamma=.9, tau=.01, eps=.1, B=32, lr=.002, warm=500, seed=1):
        self.K, self.gamma, self.tau, self.eps, self.B, self.warm = K, gamma, tau, eps, B, warm
        self.rnd, self.rb = rng(seed), rng(seed + 1000)
        self.Q = Net([DS, H, H, K * K], False, self.rnd)
        self.Q_, self.opt = self.Q.copy(), Adam(self.Q, lr)
        self.pool, self.n, self.t, self.s = [], 0, 0, new_arm(self.rnd)

    def force(self, k):
        return np.array([2 * (k % self.K) / (self.K - 1) - 1, 2 * (k // self.K) / (self.K - 1) - 1])

    def pi(self, s):
        return self.force(int(self.Q(look(s)[None])[0].argmax()))

    def step(self):
        x = look(self.s)
        k = int(self.rnd() * self.K ** 2) if self.n < self.warm or self.rnd() < self.eps else int(self.Q(x[None])[0].argmax())
        s2, r = move(self.s, self.force(k))
        self.pool.append((x, k, r, look(s2)))
        self.n, self.t, self.s = self.n + 1, self.t + 1, s2
        if self.n > self.warm:
            X, A, R, X2 = batch(self, [int(self.rb() * len(self.pool)) for _ in range(self.B)])
            i = np.arange(self.B)
            y = R + self.gamma * self.Q_(X2)[i, self.Q(X2).argmax(1)]
            q = self.Q(X)
            g = np.zeros_like(q)
            g[i, A] = 2 * (q[i, A] - y) / self.B
            self.opt.step(self.Q.back(g)[0])
            follow(self.Q_, self.Q, self.tau)
        if self.t == T_MAX:
            self.s, self.t = new_arm(self.rnd), 0


class PPO:
    def __init__(self, gamma=.9, lam=.95, T=500, epochs=10, mb=50, eps=.2, std=1., lr=.001, seed=1):
        self.gamma, self.lam, self.T, self.epochs, self.mb, self.eps, self.lr = gamma, lam, T, epochs, mb, eps, lr
        self.rnd = rng(seed)
        self.mu, self.V = Net([DS, H, H, DA], True, self.rnd), Net([DS, H, H, 1], False, self.rnd)
        self.oa, self.ov = Adam(self.mu, lr), Adam(self.V, lr)
        self.ls = np.full(DA, math.log(std))
        self.os = Adam(type('P', (), {'P': [self.ls]})(), lr)
        self.buf, self.n, self.t, self.s = [], 0, 0, new_arm(self.rnd)

    def pi(self, s):
        return self.mu(look(s)[None])[0]

    def logp(self, m, u):
        return (-.5 * ((u - m) / np.exp(self.ls)) ** 2 - self.ls).sum(-1)

    def step(self):
        x = look(self.s)
        m = self.mu(x[None])[0]
        u = m + np.exp(self.ls) * np.array([gauss(self.rnd), gauss(self.rnd)])
        self.s, r = move(self.s, u)
        self.n, self.t = self.n + 1, self.t + 1
        end = self.t == T_MAX
        self.buf.append((x, u, r, look(self.s), end, self.logp(m, u)))
        if end:
            self.s, self.t = new_arm(self.rnd), 0
        if len(self.buf) == self.T:
            self.learn()

    def learn(self):
        X, U, R, X2, E, L0 = (np.array(c) for c in zip(*self.buf))
        self.buf = []
        v, v2 = self.V(X)[:, 0], self.V(X2)[:, 0]
        A, g = np.zeros(self.T), 0.
        for k in reversed(range(self.T)):
            g = R[k] + self.gamma * v2[k] - v[k] + (0 if E[k] else self.gamma * self.lam * g)
            A[k] = g
        ret, I = A + v, list(range(self.T))
        for _ in range(self.epochs):
            for i in range(self.T - 1, 0, -1):
                j = int(self.rnd() * (i + 1))
                I[i], I[j] = I[j], I[i]
            for q in range(0, self.T, self.mb):
                k = np.array(I[q:q + self.mb])
                a = (A[k] - A[k].mean()) / (A[k].std() + 1e-8)
                m = self.mu(X[k])
                sd = np.exp(self.ls)
                z = (U[k] - m) / sd
                rt = np.exp(self.logp(m, U[k]) - L0[k])
                on = ~(((a > 0) & (rt > 1 + self.eps)) | ((a < 0) & (rt < 1 - self.eps)))
                w = (a * rt * on / len(k))[:, None]
                self.oa.step(self.mu.back(-w * z / sd)[0])
                self.os.step([-(w * (z * z - 1)).sum(0)])
                self.ov.step(self.V.back((2 * (self.V(X[k])[:, 0] - ret[k]) / len(k))[:, None])[0])


class TD3(DDPG):
    def __init__(self, smooth=.2, **o):
        super().__init__(**o)
        self.smooth = smooth
        self.R2 = Net([DS + DA, H, H, 1], False, self.rnd)
        self.R2_, self.opt_r = self.R2.copy(), Adam(self.R2, .002)

    def learn(self):
        X, U, R, X2 = batch(self, [int(self.rb() * len(self.pool)) for _ in range(self.B)])
        e = np.array([gauss(self.rb) for _ in range(self.B * DA)]).reshape(self.B, DA)
        Z = np.hstack([X2, clip(self.mu_(X2) + np.clip(self.smooth * e, -.5, .5))])
        y = R + self.gamma * np.minimum(self.Q_(Z), self.R2_(Z))[:, 0]
        for q, o in ((self.Q, self.opt_c), (self.R2, self.opt_r)):
            o.step(q.back((2 * (q(np.hstack([X, U]))[:, 0] - y) / self.B)[:, None])[0])
        if self.n % 2 == 0:
            self.Q(np.hstack([X, self.mu(X)]))
            self.opt_a.step(self.mu.back(self.Q.back(np.full((self.B, 1), -1 / self.B))[1][:, DS:])[0])
            for s, q in ((self.Q_, self.Q), (self.R2_, self.R2), (self.mu_, self.mu)):
                follow(s, q, self.tau)


KIND = {
    'ddpg': ('DDPG', DDPG, {}), 'dqn3': ('DQN，每个关节 3 档', DQN, dict(K=3)), 'dqn5': ('DQN，每个关节 5 档', DQN, dict(K=5)), 'ppo': ('PPO', PPO, {}), 'td3': ('TD3', TD3, {}),
    'tau1': ('DDPG，不用目标网络', DDPG, dict(tau=1)), 'g99': ('DDPG，γ = 0.99', DDPG, dict(gamma=.99)), 'g99t1': ('DDPG，γ = 0.99，不用目标网络', DDPG, dict(gamma=.99, tau=1)),
    's0': ('DDPG，不加噪声', DDPG, dict(sigma=0)), 's6': ('DDPG，噪声 0.6', DDPG, dict(sigma=.6))}


def run(kind, seed, steps=10000, every=500):
    """学 steps 步，每 every 步考一次。返回 [(分, 停稳几成), …]，DDPG 一家再加上 Critic 猜的分和真的分"""
    _, C, o = KIND[kind]
    L, out = C(seed=seed, **o), []
    for k in range(1, steps + 1):
        L.step()
        if k % every == 0:
            out.append(exam(L.pi if hasattr(L, 'pi') else lambda s: L.mu(look(s)[None])[0]))
    return out, guess_and_real(L) if isinstance(L, DDPG) else None


if __name__ == '__main__':
    import sys
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for k in KIND:
        R = [run(k, s) for s in range(1, S + 1)]
        G = np.array([[e[0] for e in o] for o, _ in R])
        f = sorted(next((i * 500 + 500 for i, v in enumerate(g) if v > -10), math.inf) for g in G)
        print(f'{KIND[k][0]}：1 千步 {G[:, 1].mean():.1f}，5 千步 {G[:, 9].mean():.1f}，1 万步 {G[:, 19].mean():.1f}；第一次考过 −10 分，中位数 {f[len(f) // 2]} 步', flush=True)
