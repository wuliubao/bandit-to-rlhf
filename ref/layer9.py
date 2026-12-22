"""第9层 基线、优势和 Actor-Critic 的 Python 参考实现。
还是第6、8层那条滑的悬崖石板路和 32 个特征 φ(s)。两套参数：
- Actor：第8层的 W（4 × 32），softmax(W φ(s)) 出四个方向的概率；
- Critic：多一行 w（32 个数），V(s) = w · φ(s)，估从这里走下去平均能拿多少回报。
每走 n 步学一次（默认 32；n = 1 就是走一步学一步；n = 0 是一局走完再学）：
  δ_t = r_t + V(s_{t+1}) − V(s_t)            走进终点那一步没有 V(s′)
  A_t = δ_t + λ A_{t+1}                      GAE，γ = 1；一局结束的地方断开
Actor 按 A_t (e_a − π) φᵀ 的平均走一步 Adam（学习率 lr）；Critic 按 A_t φ 的平均走一步 w += lc · 平均（和第6层一样的半梯度）。
一局最多 500 步，走满了不算到终点，最后一步照样用 V(s′) 接上。W 和 w 都从 0 开始。
spread 是最后一步的小实验：固定一套还没学准的走法和 V，从起点往 ↑ 走那一步的优势，用不同的 λ 估很多次，看平均偏多少、散得多开。
随机数（和页面里的 NV.rng、NV.gauss 一样）：抽动作一条（种子 seed），地面打滑一条（seed + 1000）。"""
import math
from layer0 import rng
from layer6 import env_step, feats, START, NF
from layer8 import softmax, draw


class ActorCritic:
    def __init__(s, lr=.1, lc=.5, n=32, lam=.9, noise=.2, seed=3, tmax=500):
        s.lr, s.lc, s.n, s.lam, s.noise, s.tmax = lr, lc, n, lam, noise, tmax
        s.rA, s.rE = rng(seed), rng(seed + 1000)
        s.W = [[0.0] * NF for _ in range(4)]       # Actor
        s.w = [0.0] * NF                           # Critic
        s.M = [[0.0] * NF for _ in range(4)]
        s.V2 = [[0.0] * NF for _ in range(4)]
        s.p1 = s.p2 = 1.0
        s.buf = []
        s.returns, s.falls, s.lens = [], [], []
        s.updates = 0

    def pi(s, f):
        z = []
        for a in range(4):
            v = 0.0
            for i in range(NF):
                v += s.W[a][i] * f[i]
            z.append(v)
        return softmax(z)

    def v(s, f):
        x = 0.0
        for i in range(NF):
            x += s.w[i] * f[i]
        return x

    def episode(s):
        st, G, falls, f = START, 0.0, 0, feats(START, .6)
        for t in range(s.tmax):
            p = s.pi(f)
            a = draw(p, s.rA())
            st, r, done, fell, land = env_step(st, a, s.rE, s.noise)
            f2 = feats(st, .6)
            s.buf.append((f, p, a, r, f2, done, not done and t == s.tmax - 1))
            G += r
            falls += fell
            f = f2
            if s.n and len(s.buf) >= s.n:
                s.learn()
            if done:
                break
        if not s.n:
            s.learn()
        s.returns.append(G)
        s.falls.append(falls)
        s.lens.append(t + 1)

    def learn(s):
        B, s.buf = s.buf, []
        n = len(B)
        d = []
        for f, p, a, r, f2, done, cut in B:
            d.append(r + (0.0 if done else s.v(f2)) - s.v(f))
        A, g = [0.0] * n, 0.0
        for t in range(n - 1, -1, -1):             # 从后往前：A_t = δ_t + λ A_{t+1}
            g = d[t] + (0.0 if B[t][5] or B[t][6] else s.lam * g)
            A[t] = g
        gW, gw = [[0.0] * NF for _ in range(4)], [0.0] * NF
        for t in range(n):
            f, p, a = B[t][:3]
            for k in range(4):
                c = A[t] * ((1.0 if k == a else 0.0) - p[k]) / n
                for i in range(NF):
                    gW[k][i] += c * f[i]
            c = A[t] / n
            for i in range(NF):
                gw[i] += c * f[i]
        s.updates += 1
        s.p1 *= .9
        s.p2 *= .999
        c1, c2 = 1 - s.p1, 1 - s.p2
        for k in range(4):
            for i in range(NF):
                s.M[k][i] = .9 * s.M[k][i] + .1 * gW[k][i]
                s.V2[k][i] = .999 * s.V2[k][i] + .001 * gW[k][i] * gW[k][i]
                s.W[k][i] += s.lr * (s.M[k][i] / c1) / (math.sqrt(s.V2[k][i] / c2) + 1e-8)
        for i in range(NF):
            s.w[i] += s.lc * gw[i]

    def walk(s, seed=7, tmax=60):
        """学完以后按概率走一遍，不学"""
        rE, rA, st, G, falls = rng(seed), rng(seed + 500), START, 0.0, 0
        for _ in range(tmax):
            st, r, done, fell, land = env_step(st, draw(s.pi(feats(st, .6)), rA()), rE, s.noise)
            G += r
            falls += fell
            if done:
                return G, falls, True
        return G, falls, False


def spread_samples(L, reps=2000, seed=77):
    """固定 L 的走法和 V，从起点第一步走 ↑，走很多局；每局留下每一步的 δ"""
    rA, rE, out = rng(seed), rng(seed + 1000), []
    for _ in range(reps):
        st, f, D = START, feats(START, .6), []
        for t in range(500):
            a = 0 if t == 0 else draw(L.pi(f), rA())
            st, r, done, fell, land = env_step(st, a, rE, L.noise)
            f2 = feats(st, .6)
            D.append(r + (0.0 if done else L.v(f2)) - L.v(f))
            f = f2
            if done:
                break
        out.append(D)
    return out


def spread(samples, lam):
    """同一批局，用 λ 估第一步的优势：返回 (平均, 标准差)"""
    x = []
    for D in samples:
        g = 0.0
        for d in reversed(D):
            g = d + lam * g
        x.append(g)
    m = sum(x) / len(x)
    return m, math.sqrt(sum((v - m) ** 2 for v in x) / len(x))


if __name__ == '__main__':
    import sys
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for name, kw in (('默认：每 32 步学一次，λ = 0.9', {}), ('λ = 0', dict(lam=0.0)), ('λ = 0.5', dict(lam=.5)), ('λ = 1', dict(lam=1.0)), ('走一步学一步', dict(n=1, lam=0.0)),
                     ('一局学一次，λ = 1（REINFORCE 减去 V(s)）', dict(n=0, lam=1.0)), ('Critic 不学（V 一直是 0）', dict(lc=0.0)), ('Critic 学得很慢，lc = 0.01', dict(lc=.01))):
        R = []
        for seed in range(1, K + 1):
            L = ActorCritic(seed=seed, **kw)
            for _ in range(600):
                L.episode()
            R.append((L.returns, sum(L.lens)))
        seg = lambda i, j: round(sum(sum(r[0][i:j]) for r in R) / (j - i) / K, 1)
        av = [sum(r[0][t] for r in R) / K for t in range(600)]
        hit = next((t + 1 for t in range(19, 600) if sum(av[t - 19:t + 1]) / 20 > -60), None)
        print(f'{name}：第 1–20 局 {seg(0, 20)}，第 21–50 局 {seg(20, 50)}，第 51–100 局 {seg(50, 100)}，最后 100 局 {seg(500, 600)}；平均回报升到 −60 要 {hit} 局；'
              f'平均走了 {sum(r[1] for r in R) / K:.0f} 步；没学会的 {sum(sum(r[0][500:]) / 100 < -200 for r in R)} 次', flush=True)
    L = ActorCritic()
    for _ in range(100):
        L.episode()
    S = spread_samples(L)
    print('跑 100 局以后（种子 3），从起点往 ↑ 走一步的优势，走 2000 局：' + '；'.join('λ = %s 平均 %.1f，标准差 %.1f' % ((l,) + spread(S, l)) for l in (0, .5, .9, 1)))
