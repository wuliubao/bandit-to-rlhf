"""第6层 表存不下：线性近似的 Python 参考实现。
还是第5层那条悬崖边的石板路，但小球的位置变成两个实数 (x, z)：每走一步沿方向走 1，再加一点随机偏差（地面有点滑），
可以停在任何地方，没法再一格一行地查表。
Q 不再查表，用 32 个特征一次算出来：Q(s, ·) = W φ(s)。φ(s) 的第 i 个分量看小球离第 i 块石板的中心有多近（高斯形状，
宽度 σ），再除以总和，加起来是 1。更新只改 W 的第 a 行：W[a] += α δ φ(s)，也就是外积 α δ e_a φ(s)ᵀ。
学法是第5层的 Q-learning：目标 r + γ max Q(s′, ·)。
随机数和页面里的 NV.rng、NV.gauss 一样：选动作一条流（种子 seed），地面打滑一条流（种子 seed + 1000）。"""
import math
from layer0 import rng, gauss

COLS, ROWS = 8, 4                       # x 方向 8 格，z 方向 4 格（z = 0 在最里面，z = 4 在最外面）
START = (0.5, 3.5)                      # 左下角那块石板的中心
DIRS = [(0, -1), (1, 0), (0, 1), (-1, 0)]   # 上 右 下 左，(dx, dz)
CENT = [(c + .5, r + .5) for r in range(ROWS) for c in range(COLS)]   # 32 个特征中心：每块石板的中心
NF = len(CENT)


def in_cliff(x, z): return 1 < x < 7 and z > 3     # 最外面一排的中间六块
def in_goal(x, z): return x >= 7 and z > 3         # 右下角那块


def env_step(s, a, r, noise=.2):
    """走一步：返回 (下一个位置, 奖励, 是否结束, 是否掉下去, 落脚点)。掉下去时回到起点，落脚点是掉下去的地方"""
    x, z = s
    x2 = x + DIRS[a][0] + noise * gauss(r)
    z2 = z + DIRS[a][1] + noise * gauss(r)
    if not 0 <= x2 <= COLS: x2 = x            # 撞到边：这个方向退回原地（不滑时和第5层一样）
    if not 0 <= z2 <= ROWS: z2 = z
    if in_cliff(x2, z2):
        return START, -100.0, False, True, (x2, z2)
    if in_goal(x2, z2):
        return (x2, z2), -1.0, True, False, (x2, z2)
    return (x2, z2), -1.0, False, False, (x2, z2)


def feats(s, sig):
    """32 个特征：离每个中心多近（高斯），再除以总和"""
    x, z = s
    k = [math.exp(-((x - cx) ** 2 + (z - cz) ** 2) / (2 * sig * sig)) for cx, cz in CENT]
    t = sum(k)
    return [v / t for v in k]


def argmax(q):
    b = 0
    for a in range(1, 4):
        if q[a] > q[b]:
            b = a
    return b


class Lin:
    def __init__(s, sig=.6, alpha=.5, eps=.1, gamma=1.0, noise=.2, seed=3, tmax=500):
        s.sig, s.alpha, s.eps, s.gamma, s.noise, s.tmax = sig, alpha, eps, gamma, noise, tmax
        s.rA, s.rE = rng(seed), rng(seed + 1000)
        s.W = [[0.0] * NF for _ in range(4)]
        s.returns, s.falls, s.lens = [], [], []

    def q(s, f):
        out = []
        for a in range(4):
            v = 0.0
            for i in range(NF):
                v += s.W[a][i] * f[i]
            out.append(v)
        return out

    def choose(s, f):
        if s.rA() < s.eps:
            return int(s.rA() * 4)
        return argmax(s.q(f))

    def episode(s):
        """和第5层的 Q-learning 一样的顺序：先选好第一步；每一步先改 W，再选下一步（走进终点那一步也照样选一次）"""
        st, G, falls = START, 0.0, 0
        f = feats(st, s.sig)
        a = s.choose(f)
        for t in range(s.tmax):
            s2, rew, done, fell, land = env_step(st, a, s.rE, s.noise)
            G += rew
            falls += fell
            f2 = feats(s2, s.sig)
            target = rew + (0.0 if done else s.gamma * max(s.q(f2)))
            d = target - s.q(f)[a]
            for i in range(NF):                      # 外积 α δ e_a φ(s)ᵀ：只改第 a 行
                s.W[a][i] += s.alpha * d * f[i]
            a2 = s.choose(f2)
            st, f, a = s2, f2, a2
            if done:
                break
        s.returns.append(G)
        s.falls.append(falls)
        s.lens.append(t + 1)
        return G

    def greedy(s, seed=7, tmax=60):
        """学完以后不探索、只按最大的 Q 走一遍（地面照样滑，用自己的一条随机数）"""
        r, st, G, falls, path = rng(seed), START, 0.0, 0, [START]
        for _ in range(tmax):
            a = argmax(s.q(feats(st, s.sig)))
            st, rew, done, fell, land = env_step(st, a, r, s.noise)
            G += rew
            falls += fell
            path.append(land)
            if done:
                break
        return G, falls, path


def compare(n=300, runs=100, **kw):
    acc = [0.0] * n
    for k in range(1, runs + 1):
        L = Lin(seed=k, **kw)
        for t in range(n):
            acc[t] += L.episode()
    return [v / runs for v in acc]


if __name__ == '__main__':
    seg = lambda a, i, j: round(sum(a[i:j]) / (j - i), 1)
    for name, kw in (('σ = 0.6（默认）', dict(sig=.6)), ('σ = 0.02（就是查表）', dict(sig=.02)), ('σ = 3（太宽）', dict(sig=3.0)),
                     ('地面不滑，σ = 0.6', dict(sig=.6, noise=0.0)), ('地面不滑，σ = 0.02（和第5层的 Q-learning 一模一样）', dict(sig=.02, noise=0.0))):
        L = Lin(**kw)
        for _ in range(300):
            L.episode()
        g = [L.greedy(seed=k) for k in range(1, 21)]
        print(name, '种子 3：最后 100 局平均回报', seg(L.returns, 200, 300), '掉下去', sum(L.falls[-100:]), '次；',
              '不探索走 20 遍平均', round(sum(x[0] for x in g) / 20, 1), '掉下去', sum(x[1] for x in g), '次')
        c = compare(**kw)
        print('   100 次平均：第 1–20 局', seg(c, 0, 20), '第 21–50 局', seg(c, 20, 50), '第 51–100 局', seg(c, 50, 100), '最后 100 局', seg(c, 200, 300))
