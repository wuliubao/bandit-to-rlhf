"""第8层 REINFORCE 的 Python 参考实现。
还是第6层那条滑的悬崖石板路、那 32 个特征 φ(s)，W 还是 4 × 32。变的是输出：四个数 z = W φ(s) 不再当 Q，
过一遍 softmax 变成四个方向的概率 π(·|s)，按概率抽一个方向走（不用 ε-贪心，探索就在概率里）。
走完一整局才学一次：从后往前加出每一步的回报 G_t = r_t + G_{t+1}（γ = 1），把每一步做过的动作按 G_t 推一把：
损失 = 平均 G_t · (−log π(a_t|s_t))，对 z 的导数是 G_t (π − e_a)，对 W 是外积 G_t (π − e_a) φᵀ，四行一起改。用 Adam 走一步，这一局就扔掉。
每一步的权重有三种（weight）：
- 'G'     以后的回报 G_t（默认）
- 'base'  减去平时的平均：G_t − b，b 是最近各局 G_t 平均值的滑动平均（第9层基线的雏形）
- 'total' 整局的总回报 G_0，每一步都一样
最后一部分是小走廊（Sutton 和 Barto 书里的例子 13.1）：三块石板看上去一样，中间那块左右是反的，只有一个参数，坡度算得出来，
用来看一局估出来的坡度有多抖。
随机数（和页面里的 NV.rng、NV.gauss 一样）：抽动作一条（种子 seed），地面打滑一条（seed + 1000）。W 从 0 开始，不用随机数。"""
import math
from layer0 import rng
from layer6 import env_step, feats, in_goal, START, NF


def softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    t = e[0] + e[1] + e[2] + e[3]
    return [v / t for v in e]


def draw(p, u):
    """按概率抽：u 是 0 到 1 的随机数，看它落在哪一段"""
    a = 0
    while a < 3 and u >= p[a]:
        u -= p[a]
        a += 1
    return a


class Reinforce:
    def __init__(s, lr=.1, weight='G', noise=.2, sig=.6, seed=3, tmax=500):
        s.lr, s.weight, s.noise, s.sig, s.tmax = lr, weight, noise, sig, tmax
        s.rA, s.rE = rng(seed), rng(seed + 1000)
        s.W = [[0.0] * NF for _ in range(4)]
        s.M = [[0.0] * NF for _ in range(4)]
        s.V = [[0.0] * NF for _ in range(4)]
        s.p1 = s.p2 = 1.0
        s.b = 0.0                                  # 'base' 用的平时的平均
        s.returns, s.falls, s.lens = [], [], []

    def z(s, f):
        out = []
        for a in range(4):
            v = 0.0
            for i in range(NF):
                v += s.W[a][i] * f[i]
            out.append(v)
        return out

    def pi(s, st):
        return softmax(s.z(feats(st, s.sig)))

    def episode(s):
        st, ep, falls = START, [], 0
        for _ in range(s.tmax):
            f = feats(st, s.sig)
            p = softmax(s.z(f))
            a = draw(p, s.rA())
            st, r, done, fell, land = env_step(st, a, s.rE, s.noise)
            ep.append((f, p, a, r))
            falls += fell
            if done:
                break
        s.learn(ep)
        s.returns.append(sum(e[3] for e in ep))
        s.falls.append(falls)
        s.lens.append(len(ep))

    def weights(s, ep):
        n, G, g = len(ep), [0.0] * len(ep), 0.0
        for t in range(n - 1, -1, -1):             # 从后往前加
            g = ep[t][3] + g
            G[t] = g
        if s.weight == 'total':
            return [G[0]] * n
        if s.weight == 'base':
            b = s.b
            s.b += .05 * (sum(G) / n - b)
            return [v - b for v in G]
        return G

    def learn(s, ep):
        w, n = s.weights(ep), len(ep)
        g = [[0.0] * NF for _ in range(4)]
        for t in range(n):
            f, p, a, _ = ep[t]
            for k in range(4):
                d = w[t] * ((1.0 if k == a else 0.0) - p[k]) / n   # 往上推的方向：G (e_a − π)，一局里取平均
                for i in range(NF):
                    g[k][i] += d * f[i]
        s.p1 *= .9
        s.p2 *= .999
        c1, c2 = 1 - s.p1, 1 - s.p2
        for k in range(4):
            for i in range(NF):
                s.M[k][i] = .9 * s.M[k][i] + .1 * g[k][i]
                s.V[k][i] = .999 * s.V[k][i] + .001 * g[k][i] * g[k][i]
                s.W[k][i] += s.lr * (s.M[k][i] / c1) / (math.sqrt(s.V[k][i] / c2) + 1e-8)

    def walk(s, seed=7, tmax=60):
        """学完以后按概率走一遍，不学（地面打滑用种子 seed，抽动作用 seed + 500）"""
        rE, rA, st, G, falls, ok = rng(seed), rng(seed + 500), START, 0.0, 0, False
        for _ in range(tmax):
            st, r, done, fell, land = env_step(st, draw(s.pi(st), rA()), rE, s.noise)
            G += r
            falls += fell
            if done:
                ok = True
                break
        return G, falls, ok


# ---------- 小走廊：0 1 2 三块石板，走过 2 就到头；1 号石板左右是反的；三块看上去一样，只能用同一个“往右”的概率 p ----------
def corridor_J(p):
    """从起点出发的平均回报（每步 −1）；最好的 p = 2 − √2 ≈ 0.586"""
    return -(4 - 2 * p) / (p * (1 - p))


def corridor_slope(p):
    """平均回报对 θ 的坡度，p = sigmoid(θ)：dJ/dp · p(1 − p)"""
    n, d = -(4 - 2 * p), p * (1 - p)
    return (2 * d - n * (1 - 2 * p)) / (d * d) * d


def corridor_episode(p, r):
    """走一局，返回每一步是不是往右"""
    s, A = 0, []
    while s < 3 and len(A) < 5000:
        right = r() < p
        A.append(right)
        s = max(0, s + ((1 if right else -1) if s != 1 else (-1 if right else 1)))
    return A


def corridor_estimate(p, A, weight):
    """用一局估出来的坡度：Σ w_t · ∂log π(a_t)/∂θ，往右是 1 − p，往左是 −p"""
    n, g = len(A), 0.0
    for t in range(n):
        w = -n if weight == 'total' else -(n - t)
        if weight == 'base':
            w -= corridor_J(p)
        g += w * ((1.0 if A[t] else 0.0) - p)
    return g


def corridor_spread(p, weight, reps=10000, seed=1):
    r, x = rng(seed), []
    for _ in range(reps):
        x.append(corridor_estimate(p, corridor_episode(p, r), weight))
    m = sum(x) / reps
    return m, math.sqrt(sum((v - m) ** 2 for v in x) / reps)


def stats(n=600, seeds=20, **kw):
    out = []
    for k in range(1, seeds + 1):
        L = Reinforce(seed=k, **kw)
        for _ in range(n):
            L.episode()
        g = [L.walk(j) for j in range(1, 21)]
        out.append(dict(ret=L.returns, steps=sum(L.lens), w=sum(x[0] for x in g) / 20, wf=sum(x[1] for x in g), ok=sum(x[2] for x in g)))
    return out


if __name__ == '__main__':
    import sys
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for name, kw in (('以后的回报 G（默认）', {}), ('减去平时的平均', dict(weight='base')), ('整局的总回报', dict(weight='total')), ('步子太大，lr = 1', dict(lr=1.0)),
                     ('地面不滑', dict(noise=0.0))):
        R = stats(seeds=K, **kw)
        seg = lambda i, j: round(sum(sum(r['ret'][i:j]) for r in R) / (j - i) / K, 1)
        last = [sum(r['ret'][500:]) / 100 for r in R]
        print(f'{name}：第 1–50 局 {seg(0, 50)}，第 51–100 局 {seg(50, 100)}，第 201–300 局 {seg(200, 300)}，最后 100 局 {seg(500, 600)}；'
              f'平均走了 {sum(r["steps"] for r in R) / K:.0f} 步；没学会（最后 100 局平均不到 −200）的 {sum(v < -200 for v in last)} 次；'
              f'学完按概率走 20 遍平均 {sum(r["w"] for r in R) / K:.1f}，掉下去 {sum(r["wf"] for r in R) / K:.2f} 次', flush=True)
    for p in (.9, .5):
        print(f'走廊 p = {p}：平均回报 {corridor_J(p):.1f}，真坡度 {corridor_slope(p):.2f}；一局估出来的坡度（10000 局的平均 ± 标准差）：' +
              '，'.join('%s %.1f ± %.1f' % ((nm,) + corridor_spread(p, w)) for nm, w in (('整局总回报', 'total'), ('以后的回报', 'G'), ('减去平均', 'base'))))
