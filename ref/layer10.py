"""第10层 重要性采样和 TRPO 的 Python 参考实现。
环境、32 个特征、Actor（W，4 × 32）和 Critic（w，32 个数）都和第9层一样，优势也还是 GAE（λ = 0.9）。变的是一批数据怎么用：
每走 128 步一批，记下当时的概率 π旧。换了 W 以后，这一批还能接着用，只要每一步乘上概率比 π新(a|s) / π旧(a|s)：
  L(W) = 平均 [ π新(a|s) / π旧(a|s) · A ]          按旧数据算出来的“好处”
  KL(W) = 平均 Σ_a π旧(a|s) log(π旧(a|s) / π新(a|s))   新旧走法差多远
Actor 的四种学法（mode）：
- 'trpo'  自然梯度：解 F x = g（共轭梯度，10 次），步长 √(2δ / xᵀFx)，让 KL ≈ δ；再查一遍，KL 超了或者 L 没变大就退到 0.8 倍，最多 10 次
- 'gd'    只把方向 x 换成普通梯度 g，KL 上限和回退都一样
- 'is'    乘概率比，同一批用 Adam（学习率 0.1）反复学 10 遍，不设上限
- 'pg'    不乘概率比，同一批照普通策略梯度反复学 epochs 遍
Critic 每一批拟合 10 遍，目标是 A + V，步长 0.5。
随机数（和页面里的 NV.rng、NV.gauss 一样）：抽动作一条（种子 seed），地面打滑一条（seed + 1000）。"""
import math
from layer0 import rng
from layer6 import env_step, feats, START, NF
from layer8 import softmax, draw, corridor_J, corridor_episode

BATCH, D = 128, 4 * NF


def dot(a, b):
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


def probs(W, f):
    """W 摊平成 128 个数：第 a 行第 i 个在 a * 32 + i"""
    z = []
    for a in range(4):
        v = 0.0
        for i in range(NF):
            v += W[a * NF + i] * f[i]
        z.append(v)
    return softmax(z)


def surrogate(W, B, A):
    """按旧数据算：好处 L 和新旧走法的 KL"""
    L = kl = 0.0
    for x, adv in zip(B, A):
        q = probs(W, x[0])
        p, a = x[1], x[2]
        L += q[a] / p[a] * adv
        for k in range(4):
            if p[k] > 0:
                kl += p[k] * math.log(p[k] / q[k]) if q[k] > 0 else math.inf
    return L / len(B), kl / len(B)


def gradient(W, B, A, ratio=True):
    """L 对 W 的梯度；ratio=False 时不乘概率比"""
    g, n = [0.0] * D, len(B)
    for x, adv in zip(B, A):
        f, p, a = x[:3]
        q = probs(W, f)
        r = q[a] / p[a] if ratio else 1.0
        for k in range(4):
            d = r * adv * ((1.0 if k == a else 0.0) - q[k]) / n
            for i in range(NF):
                g[k * NF + i] += d * f[i]
    return g


def fisher(B, v, damp=1e-3):
    """F v：F 是 KL 在旧走法那里的二阶导，平均 (diag(π) − ππᵀ) ⊗ φφᵀ；不用把 128 × 128 的 F 写出来"""
    o, n = [0.0] * D, len(B)
    for x in B:
        f, p = x[0], x[1]
        u = []
        for k in range(4):
            s = 0.0
            for i in range(NF):
                s += v[k * NF + i] * f[i]
            u.append(s)
        m = dot(p, u)
        for k in range(4):
            c = p[k] * (u[k] - m) / n
            for i in range(NF):
                o[k * NF + i] += c * f[i]
    for i in range(D):
        o[i] += damp * v[i]
    return o


def natural(B, g, iters=10):
    """共轭梯度解 F x = g"""
    x, r, p = [0.0] * D, g[:], g[:]
    rs = dot(r, r)
    for _ in range(iters):
        if rs <= 1e-12:
            break
        Fp = fisher(B, p)
        al = rs / dot(p, Fp)
        for i in range(D):
            x[i] += al * p[i]
            r[i] -= al * Fp[i]
        rn = dot(r, r)
        be = rn / rs
        for i in range(D):
            p[i] = r[i] + be * p[i]
        rs = rn
    return x


class TRPO:
    def __init__(s, mode='trpo', delta=.01, epochs=10, lr=.1, lc=.5, lam=.9, noise=.2, seed=3, tmax=500):
        s.mode, s.delta, s.epochs, s.lr, s.lc, s.lam, s.noise, s.tmax = mode, delta, epochs, lr, lc, lam, noise, tmax
        s.rA, s.rE = rng(seed), rng(seed + 1000)
        s.W, s.w = [0.0] * D, [0.0] * NF
        s.M, s.V2, s.p1, s.p2 = [0.0] * D, [0.0] * D, 1.0, 1.0
        s.buf, s.returns, s.falls, s.lens, s.cum = [], [], [], [], []
        s.steps = s.updates = 0
        s.backs = []                               # 每次更新退了几次，−1 是一次都没成

    def v(s, f):
        return dot(s.w, f)

    def advantages(s, B):
        A, g = [0.0] * len(B), 0.0
        for t in range(len(B) - 1, -1, -1):
            f, p, a, r, f2, done, cut = B[t]
            d = r + (0.0 if done else s.v(f2)) - s.v(f)
            g = d + (0.0 if done or cut else s.lam * g)
            A[t] = g
        return A

    def adam(s, g):
        s.p1 *= .9
        s.p2 *= .999
        c1, c2, W = 1 - s.p1, 1 - s.p2, s.W[:]
        for i in range(D):
            s.M[i] = .9 * s.M[i] + .1 * g[i]
            s.V2[i] = .999 * s.V2[i] + .001 * g[i] * g[i]
            W[i] += s.lr * (s.M[i] / c1) / (math.sqrt(s.V2[i] / c2) + 1e-8)
        s.W = W

    def trust_step(s, B, A):
        """TRPO 的一步：返回 (方向 x, 满步长, 退了几次)"""
        g = gradient(s.W, B, A)
        x = natural(B, g) if s.mode == 'trpo' else g[:]
        xFx = dot(x, fisher(B, x))
        full = step = math.sqrt(2 * s.delta / xFx) if xFx > 0 else 0.0
        L0 = surrogate(s.W, B, A)[0]
        for j in range(10):
            W = [a + step * b for a, b in zip(s.W, x)]
            L, kl = surrogate(W, B, A)
            if kl <= s.delta and L > L0:
                s.W = W
                return x, full, j
            step *= .8
        return x, full, -1

    def learn(s):
        B, s.buf = s.buf, []
        A = s.advantages(B)
        target = [a + s.v(x[0]) for a, x in zip(A, B)]
        if s.mode in ('trpo', 'gd'):
            s.backs.append(s.trust_step(B, A)[2])
        else:
            for _ in range(s.epochs):
                s.adam(gradient(s.W, B, A, s.mode == 'is'))
        for _ in range(10):                        # Critic：同一批拟合 10 遍
            gw = [0.0] * NF
            for x, y in zip(B, target):
                e = (y - s.v(x[0])) / len(B)
                for i in range(NF):
                    gw[i] += e * x[0][i]
            for i in range(NF):
                s.w[i] += s.lc * gw[i]
        s.updates += 1

    def episode(s, stop=None):
        """走一局；给了 stop 就在学过 stop 次、又攒够一批的时候停下来，返回那一批（不学）"""
        st, G, falls, f = START, 0.0, 0, feats(START, .6)
        for t in range(s.tmax):
            p = probs(s.W, f)
            a = draw(p, s.rA())
            st, r, done, fell, land = env_step(st, a, s.rE, s.noise)
            f2 = feats(st, .6)
            s.buf.append((f, p, a, r, f2, done, not done and t == s.tmax - 1))
            s.steps += 1
            G += r
            falls += fell
            f = f2
            if len(s.buf) >= BATCH:
                if stop is not None and s.updates == stop:
                    return s.buf
                s.learn()
            if done:
                break
        s.returns.append(G)
        s.falls.append(falls)
        s.lens.append(t + 1)
        s.cum.append(s.steps)


def real_return(W, games=400, cap=200, noise=.2):
    """真的回报：用这套走法重新走 games 局（每局最多 cap 步）取平均，每次都用同一批随机数"""
    total = 0.0
    for k in range(games):
        rA, rE, st = rng(5000 + k), rng(9000 + k), START
        for _ in range(cap):
            st, r, done, fell, land = env_step(st, draw(probs(W, feats(st, .6)), rA()), rE, noise)
            total += r
            if done:
                break
    return total / games


def frozen(updates=10, seed=3):
    """讲解用的那一批：种子 3，学过 10 次以后攒下的第 11 批"""
    L, B = TRPO(seed=seed), None
    while B is None:
        B = L.episode(stop=updates)
    return L, B, L.advantages(B)


def reuse(L, B, A, epochs=40):
    """同一批乘概率比反复学 epochs 遍（Adam，不设上限），留下每一遍以后的 W"""
    s, out = TRPO(), [L.W]
    s.W = L.W
    for _ in range(epochs):
        s.adam(gradient(s.W, B, A))
        out.append(s.W)
    return out


# ---------- 小走廊：用 p = 0.5 走出来的 200 局，估别的 p 平均能拿多少 ----------
def corridor_data(p0=.5, games=200, seed=1):
    """每局只记往右几次、往左几次"""
    r, out = rng(seed), []
    for _ in range(games):
        A = corridor_episode(p0, r)
        k = sum(A)
        out.append((k, len(A) - k))
    return out


def corridor_is(data, p, p0=.5):
    """每一局的权重是一路上概率比的乘积；返回 (估出来的平均回报, 有效局数)"""
    S = w1 = w2 = 0.0
    for right, left in data:
        w = (p / p0) ** right * ((1 - p) / (1 - p0)) ** left
        S += -w * (right + left)
        w1 += w
        w2 += w * w
    return S / len(data), w1 * w1 / w2


if __name__ == '__main__':
    import sys
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    data = corridor_data()
    for p in (.5, .59, .7, .8, .9):
        e, n = corridor_is(data, p)
        print(f'走廊，旧数据 p = 0.5，200 局：p = {p} 真的平均回报 {corridor_J(p):.1f}，估出来 {e:.1f}，200 局只顶 {n:.0f} 局用')
    L, B, A = frozen()
    J0, L0 = real_return(L.W), surrogate(L.W, B, A)[0]
    print(f'那一批（第 {L.steps - 127}–{L.steps} 步）学之前，真的平均回报 {J0:.1f}')
    for k, W in enumerate(reuse(L, B, A)):
        if k in (1, 2, 5, 12, 20, 30, 40):
            l, kl = surrogate(W, B, A)
            print(f'   反复学 {k} 遍：好处涨了 {l - L0:.2f}，KL {kl:.2f}，真的平均回报 {real_return(W):.0f}')
    for mode, d in [('trpo', d) for d in (.001, .003, .01, .03, .1, .3, 1., 3.)] + [('gd', .01)]:
        T = TRPO(mode=mode, delta=d)
        T.W = L.W[:]
        j = T.trust_step(B, A)[2]
        l, kl = surrogate(T.W, B, A)
        print(f'   {"自然梯度" if mode == "trpo" else "普通梯度"}走一步，δ = {d:g}：退 {j} 次，KL {kl:.4f}，好处涨了 {l - L0:.2f}，真的平均回报 {real_return(T.W):.0f}')
    for name, kw in (('TRPO，δ = 0.01（默认）', {}), ('只留 KL 上限，方向用普通梯度', dict(mode='gd')), ('乘概率比反复学 10 遍，不设上限', dict(mode='is')), ('不乘概率比反复学 10 遍', dict(mode='pg')),
                     ('只学 1 遍（和第9层一样，每批 128 步）', dict(mode='pg', epochs=1)), ('δ = 0.1', dict(delta=.1)), ('δ = 3', dict(delta=3.0))):
        R = []
        for seed in range(1, K + 1):
            T = TRPO(seed=seed, **kw)
            for _ in range(600):
                T.episode()
            R.append(T)
        av = [sum(r.returns[t] for r in R) / K for t in range(600)]
        hit = next((t + 1 for t in range(19, 600) if sum(av[t - 19:t + 1]) / 20 > -60), None)
        last = [sum(r.returns[500:]) / 100 for r in R]
        print(f'{name}：第 1–50 局 {sum(av[:50]) / 50:.0f}，最后 100 局 {sum(last) / K:.1f}，最差的一次 {min(last):.0f}；升到 −60 要 {hit} 局' +
              (f'、{sum(r.cum[hit - 1] for r in R) / K:.0f} 步' if hit else '') + f'；600 局走了 {sum(r.steps for r in R) / K:.0f} 步；没学会的 {sum(v < -200 for v in last)} 次', flush=True)
