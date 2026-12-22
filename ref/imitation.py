"""支线 模仿学习和逆向 RL：没有奖励，只有高手的示范（NumPy，反向传播手写）。

一、悬空的弯路。学生看到 4 个数（自己在哪、车头朝哪），出一个方向，网络 4 → 64 → 64 → 1。
    照抄（行为克隆）：老司机开一圈 320 步，记下“看到什么 → 打多少方向”，当成有标准答案的题来学
    DAgger：学生自己开，老司机坐在旁边说换了他会怎么打，并进数据重新学，一轮 320 步
    推一把：老司机示范的时候，手上被随机推一下，记的还是他想打的方向
二、花园，8 × 8，四种地面走一步费的力气不一样，园丁心里有数，不说。
    反推（最大熵逆向 RL）：猜一组分，照着走，看每种地面踩的次数和园丁对不对得上，w ← w + η (园丁踩的 − 我踩的)，
        η 是 0.3，60 次以后慢慢变小
    照抄：按位置记下他往哪走；或者学一张小网络，看脚边四格和终点在哪边

随机数：开车示范 seed + 500，DAgger seed + 900，训练 seed；花园的脚印、网络各用自己的种子。

    python imitation.py        # 各 3 个种子（一分钟左右）；后面的数字是跑几个种子"""
import math
import numpy as np
from layer0 import rng, gauss
from ddpg import Net, Adam

# ---------- 弯路 ----------
NC, HW, VEL, TURN, LAP, ITS = 360, .4, .1, .16, 320, 4000


def _road():
    M, P, L = 4000, [], [0.]
    for i in range(M + 1):
        t = 2 * math.pi * i / M
        r = 4.2 + .9 * math.sin(2 * t + .6) + .75 * math.sin(3 * t) + .25 * math.sin(5 * t + 1)
        P.append((1.25 * r * math.cos(t), .8 * r * math.sin(t)))
        if i:
            L.append(L[-1] + math.hypot(P[i][0] - P[i - 1][0], P[i][1] - P[i - 1][1]))
    C, j = [], 0
    for k in range(NC):
        s = L[M] * k / NC
        while L[j + 1] < s:
            j += 1
        u = (s - L[j]) / (L[j + 1] - L[j])
        C.append([P[j][0] + u * (P[j + 1][0] - P[j][0]), P[j][1] + u * (P[j + 1][1] - P[j][1])])
    return np.array(C)


ROAD = _road()
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi


def near(s):
    d = (ROAD[:, 0] - s[0]) ** 2 + (ROAD[:, 1] - s[1]) ** 2
    k = int(d.argmin())
    return math.sqrt(d[k]), k


def start_at(k):
    a, b = ROAD[k].tolist(), ROAD[(k + 1) % NC].tolist()
    return a[0], a[1], math.atan2(b[1] - a[1], b[0] - a[0])


def drive(s, u):
    h = s[2] + TURN * max(-1., min(1., u))
    return s[0] + VEL * math.cos(h), s[1] + VEL * math.sin(h), h


def eyes(s):
    return [s[0] / 5, s[1] / 3.5, math.cos(s[2]), math.sin(s[2])]


def radar(s):
    """换一种眼睛：往 7 个方向量，离路边还有多远（最远看 2.5）。页面上没有用，只拿来对照"""
    t, out = np.arange(1, 51) * .05, []
    for d in (-80, -45, -20, 0, 20, 45, 80):
        a = s[2] + math.radians(d)
        x, y = s[0] + t * math.cos(a), s[1] + t * math.sin(a)
        off = ((x[:, None] - ROAD[:, 0]) ** 2 + (y[:, None] - ROAD[:, 1]) ** 2).min(1) > HW * HW
        out.append((t[off.argmax()] if off.any() else 2.5) / 2.5 * 2 - 1)
    return out


def old_hand(s):
    """老司机：盯着前面 0.8 远的路中间打方向"""
    c = ROAD[(near(s)[1] + 9) % NC].tolist()
    return max(-1., min(1., 2.2 * wrap(math.atan2(c[1] - s[1], c[0] - s[0]) - s[2])))


def lesson(n, seed, push=0, see=eyes):
    r, D = rng(seed + 500), []
    s = start_at(int(r() * NC))
    for _ in range(n):
        u = old_hand(s)
        D.append((see(s), u))
        s = drive(s, u + push * gauss(r) if push else u)
        if near(s)[0] > HW:
            s = start_at(int(r() * NC))
    return D


def fit(D, seed):
    r = rng(seed)
    N = Net([len(D[0][0]), 64, 64, 1], True, r)
    op, X, Y = Adam(N, .003), np.array([d[0] for d in D]), np.array([d[1] for d in D])
    for k in range(ITS):
        op.lr = .003 * (1 - k / ITS)
        i = [int(r() * len(D)) for _ in range(64)]
        p = N(X[i])[:, 0]
        op.step(N.back((2 * (p - Y[i]) / 64)[:, None])[0])
    return N


def sit_in(N, r, D):
    """DAgger 的一轮：学生开 320 步，掉下去就换个地方接着开；老司机坐在旁边标"""
    left = LAP
    while left > 0:
        s = start_at(int(r() * NC))
        while left > 0:
            D.append((eyes(s), old_hand(s)))
            s = drive(s, N(np.array([eyes(s)]))[0, 0])
            left -= 1
            if near(s)[0] > HW:
                break
    return D


def exam(N, see=eyes):
    """24 个起点，各开一圈，几成没掉下去"""
    ok = 0
    for k in range(24):
        s = start_at(k * 15)
        for _ in range(LAP):
            s = drive(s, N(np.array([see(s)]))[0, 0])
            if near(s)[0] > HW:
                break
        else:
            ok += 1
    return ok / 24


# ---------- 花园 ----------
R, G4, LAND, W0 = 8, 64, ['石板', '草地', '泥地', '水'], np.array([-1.6, -2.4, -5., -8.])
STEP, CAP = [(-1, 0), (0, 1), (1, 0), (0, -1)], -1.45


class Garden:
    def __init__(self, m, goal):
        self.m, self.goal = list(m), goal
        self.m[goal] = 0
        self.stop = np.arange(G4) == goal
        self.nx = np.array([[to(s, a) for a in range(4)] for s in range(G4)])
        self.ok = self.nx >= 0

    def gain(self, w):
        """每个格子往四个方向走一步得几分，走进终点得 0"""
        g = np.where(self.stop, 0., np.asarray(w, float)[self.m])
        return np.where(self.ok, g[self.nx], -np.inf)


def to(s, a):
    y, x = s // R + STEP[a][0], s % R + STEP[a][1]
    return y * R + x if 0 <= y < R and 0 <= x < R else -1


def parse(t):
    m = ['石草泥水★'.index(c) for c in t]
    return Garden(m, m.index(4))


HOME = parse('草草草草石石石★草泥泥草石水水草草泥泥泥石水水草石石石石石水草草石水水泥泥泥草草石水水泥泥草石石石草草草草草石草石石石石石石石草')
AWAY = parse('草草石石石石石石草草石泥泥草草石水水石泥泥水草石水水石草草水草石石石石石草泥泥石石草泥水水泥草石石草泥水草草草石★石石石石石石石')


def wild(seed):
    r, m = rng(seed), [1] * G4
    for k, n, ln, st in ((2, 3, 6, 0), (3, 3, 5, .3), (0, 3, 9, .75)):
        for _ in range(n):
            p, d = int(r() * G4), int(r() * 4)
            for _ in range(ln):
                m[p] = k
                if r() > st:
                    d = int(r() * 4)
                q = to(p, d)
                if q >= 0:
                    p = q
                else:
                    d = int(r() * 4)
    return Garden(m, int(r() * G4))


def soften(g, w):
    """知道每种地面的分，算怎么走（第3层的办法，max 换成软的）"""
    V, r = np.where(g.stop, 0., -1e9), g.gain(w)
    for _ in range(60):
        q = r + V[g.nx]
        m = q.max(1)
        V = np.where(g.stop, 0., m + np.log(np.exp(q - m[:, None]).sum(1)))
    p = np.exp(r + V[g.nx] - V[:, None])
    p[g.goal] = 0
    return V, p


def treads(g, p, d0):
    """从 d0 出发照 p 走，每一格平均会踩几次"""
    d, D = np.array(d0), np.zeros(G4)
    for _ in range(60):
        e = np.zeros(G4)
        np.add.at(e, g.nx[g.ok], (d[:, None] * p)[g.ok])
        D += np.where(g.stop, 0., e)
        d = np.where(g.stop, 0., e)
    return D


def by_land(g, D):
    return np.array([sum(D[s] for s in range(G4) if s != g.goal and g.m[s] == j) for j in range(4)])


def stroll(g, p, s, r, T=60):
    path = [s]
    while len(path) <= T and s != g.goal:
        u, a = r() * sum(p[s]), 0
        while a < 3:
            u -= p[s][a]
            if u <= 0:
                break
            a += 1
        while p[s][a] == 0:
            a = (a + 3) % 4
        s = to(s, a)
        path.append(s)
    return path


def footprints(g, n, seed):
    r, (_, p) = rng(seed), soften(g, W0)
    P, d0, D = [], np.zeros(G4), np.zeros(G4)
    for _ in range(n):
        s = int(r() * G4)
        while s == g.goal:
            s = int(r() * G4)
        d0[s] += 1 / n
        P.append(stroll(g, p, s, r))
        for q in P[-1][1:]:
            if q != g.goal:
                D[q] += 1 / n
    return P, d0, D


def irl(g, prints, steps=300):
    _, d0, D = prints
    w, f = np.full(4, -3.), by_land(g, D)
    for k in range(steps):
        w = np.minimum(CAP, w + .3 * min(1, 60 / (k + 1)) * (f - by_land(g, treads(g, soften(g, w)[1], d0))))
    return w


def moves(P):
    return [(s, next(a for a in range(4) if to(s, a) == q)) for p in P for s, q in zip(p, p[1:])]


def copy_cell(g, P):
    c = np.zeros((G4, 4))
    for s, a in moves(P):
        c[s, a] += 1
    c = np.where(c.any(1)[:, None], c, 1.) * 1.
    return c


def on(g, c):
    """把记下的走法放到图 g 上：撞墙的去掉，全没有就乱走"""
    t = c * g.ok
    t = np.where(t.any(1)[:, None], t, g.ok * 1.)
    return t / t.sum(1)[:, None]


def around(g, s):
    x = []
    for a in range(4):
        n = to(s, a)
        x += [float(n >= 0 and g.m[n] == k) for k in range(4)] + [float(n < 0)]
    dy, dx = g.goal // R - s // R, g.goal % R - s % R
    return x + [dy / 4, dx / 4, np.sign(dy), np.sign(dx), float(dy == 0), float(dx == 0)]


def soft(z):
    e = np.exp(z - z.max(1)[:, None])
    return e / e.sum(1)[:, None]


def copy_net(data, seed):
    """data：[(图, 脚印), …]"""
    r = rng(seed)
    D = [(around(g, s), a) for g, P in data for s, a in moves(P)]
    X, A, N = np.array([d[0] for d in D]), np.array([d[1] for d in D]), Net([26, 32, 4], False, r)
    op = Adam(N, .005)
    for _ in range(1500):
        i = [int(r() * len(D)) for _ in range(32)]
        q = soft(N(X[i]))
        q[np.arange(32), A[i]] -= 1
        op.step(N.back(q / 32)[0])
    return N


def net_pi(g, N):
    p = soft(N(np.array([around(g, s) for s in range(G4)]))) * g.ok
    return p / p.sum(1)[:, None]


def tour(g, p, seed):
    """每一格出发走一趟：按园丁真的喜好平均得几分，几成走到了终点"""
    r, c, ok = rng(seed), 0, 0
    for s in range(G4):
        if s != g.goal:
            path = stroll(g, p, s, r)
            c += sum(W0[g.m[q]] for q in path[1:] if q != g.goal) / (G4 - 1)
            ok += (path[-1] == g.goal) / (G4 - 1)
    return c, ok


if __name__ == '__main__':
    import sys
    S = range(1, (int(sys.argv[1]) if len(sys.argv) > 1 else 3) + 1)
    for name, f in (('照抄 1 圈', lambda s: lesson(LAP, s)), ('照抄 5 圈', lambda s: lesson(5 * LAP, s)), ('示范时推一把，1 圈', lambda s: lesson(LAP, s, .3))):
        print(f'{name}：24 个起点跑完一圈的 ' + '，'.join(f'{exam(fit(f(s), s)):.0%}' for s in S), flush=True)
    print('换成雷达，照抄 1 圈：' + '，'.join(f'{exam(fit(lesson(LAP, s, see=radar), s), radar):.0%}' for s in S), flush=True)
    for s in S:
        D, r, out = lesson(LAP, s), rng(s + 900), []
        N = fit(D, s)
        for k in range(1, 5):
            N = fit(sit_in(N, r, D), 10 * s + k)
            out.append(f'第 {k} 轮（{len(D)} 条）{exam(N):.0%}')
        print(f'DAgger，种子 {s}：' + '，'.join(out), flush=True)
    for s in S:
        E = footprints(HOME, 30, s)
        w, N = irl(HOME, E), copy_net([(HOME, E[0])], s)
        print(f'花园，种子 {s}：反推出来 ' + '，'.join(f'{n} {v:.1f}' for n, v in zip(LAND, w)) + '（真的 −1.6，−2.4，−5，−8）')
        for name, g in (('原图', HOME), ('新图', AWAY)):
            row = (('园丁', soften(g, W0)[1]), ('反推再规划', soften(g, w)[1]), ('按位置照抄', on(g, copy_cell(HOME, E[0]))), ('网络照抄', net_pi(g, N)))
            print(f'  {name}：' + '，'.join('%s %.1f 分、%.0f%% 走到' % (n, c, k * 100) for n, (c, k) in ((n, tour(g, p, 5)) for n, p in row)))
