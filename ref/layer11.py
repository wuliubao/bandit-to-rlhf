"""第11层 PPO 的 Python 参考实现。
石板路：环境、32 个特征、Actor（W）、Critic（w）、优势（GAE，λ = 0.9）、每批 128 步、Adam（学习率 0.1）反复学 10 遍，都和第10层的“乘概率比，不设上限”一样，只多一行裁剪：
  r = π新(a|s) / π旧(a|s)
  L = 平均 min( r·A , clip(r, 1−ε, 1+ε)·A )
好的步（A > 0）比值超过 1+ε、差的步（A < 0）比值低于 1−ε，就不再给好处，梯度是 0；反过来走错了方向照样要扣。ε = None 就是不裁剪。
小车立杆：同一套学法，换环境，φ 和 W 换成两张小网络（四个数进、32 个 ReLU；Actor 出 2 个概率，Critic 出 1 个 V）。
  每步奖励 0.05，γ = 0.99，学习率 0.01，Critic 和 Actor 一起反复学 10 遍；杆子偏过 12 度或小车出了 ±2.4 就结束，最多 500 步。
随机数（和页面里的 NV.rng、NV.gauss 一样）：抽动作一条（种子 seed），打滑或开局位置一条（seed + 1000），网络初始权重一条（seed + 2000）。"""
import math
from layer0 import rng, gauss
from layer6 import NF
from layer10 import TRPO, BATCH, D, probs, surrogate, frozen, reuse, real_return


def stopped(r, adv, eps):
    """这一步是不是已经涨够（或降够）了：梯度是 0"""
    return eps is not None and (r > 1 + eps if adv > 0 else r < 1 - eps)


def clip_gradient(W, B, A, eps):
    """裁剪以后的 L 对 W 的梯度"""
    g, n = [0.0] * D, len(B)
    for x, adv in zip(B, A):
        f, p, a = x[:3]
        q = probs(W, f)
        r = q[a] / p[a]
        if stopped(r, adv, eps):
            continue
        for k in range(4):
            d = r * adv * ((1.0 if k == a else 0.0) - q[k]) / n
            for i in range(NF):
                g[k * NF + i] += d * f[i]
    return g


def clip_surface(r, adv, eps=.2):
    """一步的好处：min(r·A, clip(r)·A)"""
    return min(r * adv, max(1 - eps, min(1 + eps, r)) * adv)


class PPO(TRPO):
    """石板路"""
    def __init__(s, eps=.2, **kw):
        super().__init__(mode='is', **kw)
        s.eps = eps

    def learn(s):
        B, s.buf = s.buf, []
        A = s.advantages(B)
        target = [a + s.v(x[0]) for a, x in zip(A, B)]
        for _ in range(s.epochs):
            s.adam(clip_gradient(s.W, B, A, s.eps))
        for _ in range(10):                        # Critic：同一批拟合 10 遍（和第10层一样）
            gw = [0.0] * NF
            for x, y in zip(B, target):
                e = (y - s.v(x[0])) / len(B)
                for i in range(NF):
                    gw[i] += e * x[0][i]
            for i in range(NF):
                s.w[i] += s.lc * gw[i]
        s.updates += 1


def reuse_clip(L, B, A, eps=.2, epochs=40):
    """第10层那一批，加上裁剪反复学 epochs 遍，留下每一遍以后的 W"""
    s, out = TRPO(), [L.W]
    s.W = L.W
    for _ in range(epochs):
        s.adam(clip_gradient(s.W, B, A, eps))
        out.append(s.W)
    return out


# ---------- 小车立杆（和 Gymnasium 的 CartPole-v1 一样的公式） ----------
TH = 12 * math.pi / 180
SCALE = (2.4, 2.0, TH, 2.0)      # 四个数各除以一个尺度再喂给网络
H = 32


def cart_step(s, a):
    """s = (小车位置, 速度, 杆子角度, 角速度)；a：0 往左推，1 往右推。返回 (下一个状态, 倒了没有)"""
    x, v, th, w = s
    F, c, n = (10.0 if a else -10.0), math.cos(th), math.sin(th)
    tmp = (F + .05 * w * w * n) / 1.1
    al = (9.8 * n - c * tmp) / (.5 * (4 / 3 - .1 * c * c / 1.1))
    ac = tmp - .05 * al * c / 1.1
    x, v, th, w = x + .02 * v, v + .02 * ac, th + .02 * w, w + .02 * al
    return (x, v, th, w), abs(x) > 2.4 or abs(th) > TH


def softmax2(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    t = e[0] + e[1]
    return [v / t for v in e]


def draw2(p, u):
    return 0 if u < p[0] else 1


def inputs(s):
    return [a / b for a, b in zip(s, SCALE)]


class CartPPO:
    """两张小网络：h[j] 是 4 个权重加 1 个偏置；Actor 的头 2 × 33，Critic 的头 33（最后一个是偏置）"""
    def __init__(s, eps=.2, epochs=10, lr=.01, lam=.9, gamma=.99, reward=.05, seed=3, tmax=500):
        s.eps, s.epochs, s.lr, s.lam, s.gamma, s.reward, s.tmax = eps, epochs, lr, lam, gamma, reward, tmax
        s.rA, s.rE, rW = rng(seed), rng(seed + 1000), rng(seed + 2000)
        sd = math.sqrt(2) / 2
        hid = lambda: [v for _ in range(H) for v in [sd * gauss(rW) for _ in range(4)] + [0.0]]
        s.P = hid()                                # 0–159：Actor 的隐藏层
        s.P += [0.0] * (2 * (H + 1))               # 160–225：Actor 的头
        s.P += hid()                               # 226–385：Critic 的隐藏层
        s.P += [0.0] * (H + 1)                     # 386–418：Critic 的头
        s.n = len(s.P)
        s.M, s.V, s.p1, s.p2 = [0.0] * s.n, [0.0] * s.n, 1.0, 1.0
        s.buf, s.lens, s.cum = [], [], []
        s.steps = s.updates = 0

    def hidden(s, o, x):
        P, h = s.P, []
        for j in range(H):
            k = o + 5 * j
            z = P[k + 4] + P[k] * x[0] + P[k + 1] * x[1] + P[k + 2] * x[2] + P[k + 3] * x[3]
            h.append(z if z > 0 else 0.0)
        return h

    def head(s, o, h):
        z = s.P[o + H]
        for j in range(H):
            z += s.P[o + j] * h[j]
        return z

    def actor(s, x):
        h = s.hidden(0, x)
        return h, softmax2([s.head(160, h), s.head(193, h)])

    def critic(s, x):
        h = s.hidden(226, x)
        return h, s.head(386, h)

    def learn(s):
        B, s.buf = s.buf, []
        n = len(B)
        A, g = [0.0] * n, 0.0
        for t in range(n - 1, -1, -1):
            x, p, a, v, x2, done, cut = B[t]
            d = s.reward + (0.0 if done else s.gamma * s.critic(x2)[1]) - v
            g = d + (0.0 if done or cut else s.gamma * s.lam * g)
            A[t] = g
        Y = [a + b[3] for a, b in zip(A, B)]
        for _ in range(s.epochs):
            G = [0.0] * s.n
            for (x, p, a, v, x2, done, cut), adv, y in zip(B, A, Y):
                h, q = s.actor(x)
                r = q[a] / p[a]
                if not stopped(r, adv, s.eps):
                    dz = [-r * adv * ((1.0 if k == a else 0.0) - q[k]) / n for k in range(2)]
                    for k in range(2):
                        o = 160 + 33 * k
                        for j in range(H):
                            G[o + j] += dz[k] * h[j]
                        G[o + H] += dz[k]
                    for j in range(H):
                        if h[j] > 0:
                            u = dz[0] * s.P[160 + j] + dz[1] * s.P[193 + j]
                            for i in range(4):
                                G[5 * j + i] += u * x[i]
                            G[5 * j + 4] += u
                h, vv = s.critic(x)
                dv = 2 * (vv - y) / n
                for j in range(H):
                    G[386 + j] += dv * h[j]
                G[386 + H] += dv
                for j in range(H):
                    if h[j] > 0:
                        u = dv * s.P[386 + j]
                        for i in range(4):
                            G[226 + 5 * j + i] += u * x[i]
                        G[226 + 5 * j + 4] += u
            s.p1 *= .9
            s.p2 *= .999
            c1, c2 = 1 - s.p1, 1 - s.p2
            for i in range(s.n):
                s.M[i] = .9 * s.M[i] + .1 * G[i]
                s.V[i] = .999 * s.V[i] + .001 * G[i] * G[i]
                s.P[i] -= s.lr * (s.M[i] / c1) / (math.sqrt(s.V[i] / c2) + 1e-8)
        s.updates += 1

    def episode(s):
        st = tuple(s.rE() * .1 - .05 for _ in range(4))
        for t in range(s.tmax):
            x = inputs(st)
            p = s.actor(x)[1]
            a = draw2(p, s.rA())
            st, done = cart_step(st, a)
            s.buf.append((x, p, a, s.critic(x)[1], inputs(st), done, not done and t == s.tmax - 1))
            s.steps += 1
            if len(s.buf) >= BATCH:
                s.learn()
            if done:
                break
        s.lens.append(t + 1)
        s.cum.append(s.steps)


if __name__ == '__main__':
    import sys
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    L, B, A = frozen()
    L0 = surrogate(L.W, B, A)[0]
    for name, Ws in (('不裁剪（第10层）', reuse(L, B, A)), ('裁剪，ε = 0.2', reuse_clip(L, B, A))):
        for k, W in enumerate(Ws):
            if k in (0, 2, 5, 8, 12, 20, 30, 40):
                l, kl = surrogate(W, B, A)
                R = [probs(W, x[0])[x[2]] / x[1][x[2]] for x in B]
                print(f'{name}，同一批学 {k} 遍：KL {kl:.3f}，最大的比值 {max(R):.2f}，停住 {sum(stopped(r, a, .2) for r, a in zip(R, A))} 步，真的平均回报 {real_return(W):.0f}')
    for name, kw in (('PPO，ε = 0.2，10 遍（默认）', {}), ('不裁剪，10 遍', dict(eps=None)), ('PPO，40 遍', dict(epochs=40)), ('不裁剪，40 遍', dict(eps=None, epochs=40)), ('只学 1 遍', dict(epochs=1))):
        R = []
        for seed in range(1, K + 1):
            T = PPO(seed=seed, **kw)
            for _ in range(600):
                T.episode()
            R.append(T)
        av = [sum(r.returns[t] for r in R) / K for t in range(600)]
        hit = next((t + 1 for t in range(19, 600) if sum(av[t - 19:t + 1]) / 20 > -60), None)
        last = [sum(r.returns[500:]) / 100 for r in R]
        print(f'石板路 {name}：最后 100 局 {sum(last) / K:.1f}，最差的一次 {min(last):.0f}；升到 −60 要 {hit} 局；没学会的 {sum(v < -200 for v in last)} 次', flush=True)
    for name, kw in (('PPO（默认）', {}), ('不裁剪', dict(eps=None)), ('只学 1 遍', dict(epochs=1))):
        R = []
        for seed in range(1, K + 1):
            T = CartPPO(seed=seed, **kw)
            while T.steps < 20000:
                T.episode()
            R.append(T)
        last = [sum(r.lens[-10:]) / 10 for r in R]
        print(f'小车立杆 {name}：2 万步以后，最后 10 局平均撑 {sum(last) / K:.0f} 步，最差的一次 {min(last):.0f}', flush=True)
