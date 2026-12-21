"""第4层 不知道规则就去试：蒙特卡洛和 TD 的 Python 参考实现。
还是第3层那张网格（3 行 4 列，终点 +1，陷阱 −1，石墩，每步 −0.02，打滑 0.2，γ = 0.9），
小球沿着第3层算好的箭头走，但不知道 P：只能一局局去走，从走出来的经历里学每格的价值。
格子编号 i = 行 × 4 + 列；终点 3，陷阱 7，石墩 5，左下角 8。
随机数和页面里的 NV.rng 一样：起点一条流（rS），打滑一条流（rE）。两种方法吃同一批经历。"""
from layer0 import rng

ROWS, COLS, GOAL, PIT, BLOCK, CORNER, NC = 3, 4, 3, 7, 5, 8, 12
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
CELLS = [i for i in range(NC) if i != BLOCK]
LIVE = [i for i in CELLS if i not in (GOAL, PIT)]


def term(i):
    return i in (GOAL, PIT)


def move(i, a):
    r, c = divmod(i, COLS)
    r2, c2 = r + DIRS[a][0], c + DIRS[a][1]
    if not (0 <= r2 < ROWS and 0 <= c2 < COLS):
        return i
    j = r2 * COLS + c2
    return i if j == BLOCK else j


def R(j, c=-.02):
    return 1.0 if j == GOAL else -1.0 if j == PIT else c


def outcomes(i, a, p):
    o = [(1 - p, move(i, a))]
    if p > 0:
        o += [(p / 2, move(i, (a + 1) % 4)), (p / 2, move(i, (a + 3) % 4))]
    return o


def qv(V, i, a, g, p, c):
    q = 0.0
    for pr, j in outcomes(i, a, p):
        q += pr * (R(j, c) + g * V[j])
    return q


def solve_policy(g=.9, p=.2, c=-.02, tol=1e-4):
    """第3层的价值迭代：算出最优箭头"""
    V = [0.0] * NC
    while True:
        n = [0.0] * NC
        for i in LIVE:
            n[i] = max(qv(V, i, a, g, p, c) for a in range(4))
        d = max(abs(n[i] - V[i]) for i in CELLS)
        V = n
        if d < tol:
            break
    pol = [0] * NC
    for i in LIVE:
        q = [qv(V, i, a, g, p, c) for a in range(4)]
        b = 0
        for a in range(1, 4):
            if q[a] > q[b]:
                b = a
        pol[i] = b
    return pol


def true_V(pol, g=.9, p=.2, c=-.02):
    """沿着这套箭头走的真实价值（智能体看不到，用来对照）：反复代入直到不再变化"""
    V = [0.0] * NC
    while True:
        n = [0.0] * NC
        for i in LIVE:
            n[i] = (sum(.25 * (R(move(i, a), c) + g * V[move(i, a)]) for a in range(4)) if pol is None
                    else qv(V, i, pol[i], g, p, c))
        d = max(abs(n[i] - V[i]) for i in CELLS)
        V = n
        if d < 1e-12:
            return V


def episode(pol, start, p, c, rS, rE, tmax=200):
    """走一局：返回 [(s, r, s2), ...]。起点：'rand' 在 9 个格子里随机，否则就是那一格。
    pol 是每格的箭头；pol 为 None 时随便走（四个方向各 1/4，打不打滑都一样随机）。每步只抽一个数。"""
    u = rS()
    s = LIVE[int(u * len(LIVE))] if start == 'rand' else start
    steps = []
    while not term(s) and len(steps) < tmax:
        u = rE()
        if pol is None:
            b = int(u * 4)
        else:
            a = pol[s]
            b = a if u < 1 - p else (a + 1) % 4 if u < 1 - p / 2 else (a + 3) % 4
        s2 = move(s, b)
        steps.append((s, R(s2, c), s2))
        s = s2
    return steps


def mc_update(V, steps, alpha, g, first=True):
    """蒙特卡洛：一局走完，倒着算每一步的回报 G，再把每格往 G 挪一点（默认只用第一次到这一格的那一步）"""
    G, Gs = 0.0, [0.0] * len(steps)
    for t in range(len(steps) - 1, -1, -1):
        G = steps[t][1] + g * G
        Gs[t] = G
    seen = set()
    for t, (s, r, s2) in enumerate(steps):
        if first and s in seen:
            continue
        seen.add(s)
        V[s] += alpha * (Gs[t] - V[s])
    return Gs


def td_step(V, s, r, s2, alpha, g):
    """TD(0)：走一步就更新，目标是 r + γ V(s′)（终点的 V 是 0）"""
    target = r + g * (0.0 if term(s2) else V[s2])
    d = target - V[s]
    V[s] += alpha * d
    return target, d


def rms(V, T):
    return (sum((V[i] - T[i]) ** 2 for i in LIVE) / len(LIVE)) ** .5


class Run:
    def __init__(s, alpha=.1, g=.9, p=.2, c=-.02, start='rand', seedS=1, seedE=2, first=True, rand=False):
        s.alpha, s.g, s.p, s.c, s.start, s.first = alpha, g, p, c, start, first
        s.pol = None if rand else solve_policy(g, p, c)
        s.T = true_V(s.pol, g, p, c)
        s.rS, s.rE = rng(seedS), rng(seedE)
        s.Vmc, s.Vtd = [0.0] * NC, [0.0] * NC
        s.n = 0
        s.err = []

    def run(s):
        steps = episode(s.pol, s.start, s.p, s.c, s.rS, s.rE)
        for (a, r, b) in steps:
            td_step(s.Vtd, a, r, b, s.alpha, s.g)
        mc_update(s.Vmc, steps, s.alpha, s.g, s.first)
        s.n += 1
        s.err.append((rms(s.Vmc, s.T), rms(s.Vtd, s.T)))
        return steps


def compare(alpha, n=300, runs=100, **kw):
    acc = [[0.0, 0.0] for _ in range(n)]
    for k in range(runs):
        R_ = Run(alpha, seedS=k + 1, seedE=k + 1001, **kw)
        for t in range(n):
            R_.run()
            acc[t][0] += R_.err[-1][0]
            acc[t][1] += R_.err[-1][1]
    return [(a / runs, b / runs) for a, b in acc]


if __name__ == '__main__':
    R0 = Run()
    print('箭头', ''.join('↑→↓←'[R0.pol[i]] if i in LIVE else '■*'[int(term(i))] for i in range(NC)))
    print('真实 V', [round(v, 3) for v in R0.T])
    for _ in range(3):
        print(R0.run())
    for a in (.02, .05, .1, .2, .4):
        e = compare(a)
        print(f'α = {a}: 第 10/50/100/300 局的平均误差 MC', [round(e[t][0], 3) for t in (9, 49, 99, 299)],
              'TD', [round(e[t][1], 3) for t in (9, 49, 99, 299)])
