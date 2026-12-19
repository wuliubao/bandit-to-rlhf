"""第3层 动态规划 的 Python 参考实现。
网格世界和课程第 01 讲一样：3 行 4 列，右上角终点 +1，它下面一格是陷阱 −1，中间一块石墩走不进去，
别的格子每走一步扣一点（课程里是 −0.02，“模拟耗电”），γ = 0.9。
走一步：有 1 − p 的概率按想走的方向走，各有 p/2 的概率滑向两侧；撞墙或撞石墩就留在原地。
奖励记在“走进的那一格”上，终点和陷阱走进去就结束，它们的 V 是 0。"""

ROWS, COLS = 3, 4
GOAL, PIT, BLOCK, START = (0, 3), (1, 3), (1, 1), (2, 0)
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]          # 上 右 下 左
NAMES = '↑→↓←'
CELLS = [(r, c) for r in range(ROWS) for c in range(COLS) if (r, c) != BLOCK]


def term(s):
    return s in (GOAL, PIT)


def move(s, a):
    r, c = s[0] + DIRS[a][0], s[1] + DIRS[a][1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) == BLOCK:
        return s
    return (r, c)


def outcomes(s, a, p):
    """[(概率, 下一格)]：想走的方向 1 − p，两侧各 p/2"""
    out = [(1 - p, move(s, a))]
    if p > 0:
        for b in ((a + 1) % 4, (a + 3) % 4):
            out.append((p / 2, move(s, b)))
    return out


def R(s2, step):
    return 1.0 if s2 == GOAL else -1.0 if s2 == PIT else step


def q_value(V, s, a, gamma, p, step):
    q = 0.0
    for pr, s2 in outcomes(s, a, p):
        q += pr * (R(s2, step) + gamma * V[s2])
    return q


def zeros():
    return {s: 0.0 for s in CELLS}


def sweep_eval(V, pi, gamma, p, step):
    """策略评估的一轮：用上一轮的表算这一轮（同步更新）。pi[s] 是四个动作的概率"""
    nv = {}
    for s in CELLS:
        nv[s] = 0.0 if term(s) else sum(pi[s][a] * q_value(V, s, a, gamma, p, step) for a in range(4))
    return nv


def sweep_vi(V, gamma, p, step):
    nv = {}
    for s in CELLS:
        nv[s] = 0.0 if term(s) else max(q_value(V, s, a, gamma, p, step) for a in range(4))
    return nv


def delta(V, W):
    return max(abs(V[s] - W[s]) for s in CELLS)


def greedy(V, gamma, p, step):
    """策略改进：每格选 Q 最大的动作（并列时取编号小的），返回独热的概率"""
    pi = {}
    for s in CELLS:
        if term(s):
            pi[s] = [0, 0, 0, 0]
            continue
        qs = [q_value(V, s, a, gamma, p, step) for a in range(4)]
        b = max(range(4), key=lambda a: (qs[a], -a))
        pi[s] = [1 if a == b else 0 for a in range(4)]
    return pi


def uniform():
    return {s: [0, 0, 0, 0] if term(s) else [.25] * 4 for s in CELLS}


def evaluate(pi, gamma, p, step, tol=1e-4, V=None, maxit=10000):
    V = V or zeros()
    for k in range(1, maxit + 1):
        nv = sweep_eval(V, pi, gamma, p, step)
        d = delta(V, nv)
        V = nv
        if d < tol:
            return V, k
    return V, maxit


def policy_iteration(gamma, p, step, tol=1e-4):
    pi, V, hist = uniform(), zeros(), []
    while True:
        V, k = evaluate(pi, gamma, p, step, tol, V)
        new = greedy(V, gamma, p, step)
        changed = sum(new[s] != pi[s] for s in CELLS if not term(s))
        hist.append((k, changed))
        pi = new
        if not changed:
            return pi, V, hist


def value_iteration(gamma, p, step, tol=1e-4):
    V, k = zeros(), 0
    while True:
        nv = sweep_vi(V, gamma, p, step)
        k += 1
        d = delta(V, nv)
        V = nv
        if d < tol:
            return V, k


def show(V, pi=None):
    for r in range(ROWS):
        row = []
        for c in range(COLS):
            s = (r, c)
            if s == BLOCK:
                row.append('  ■■  ')
            elif term(s):
                row.append(' 终点 ' if s == GOAL else ' 陷阱 ')
            else:
                a = pi[s].index(1) if pi else None
                row.append(f'{V[s]:+.3f}' + (NAMES[a] if pi else ''))
        print('  '.join(row))


if __name__ == '__main__':
    g, p, step = .9, .2, -.02
    V, k = evaluate(uniform(), g, p, step)
    print(f'随便走的策略评估：{k} 轮收敛');show(V)
    pi, V2, hist = policy_iteration(g, p, step)
    print('策略迭代：每次评估的轮数和改动的格子数', hist);show(V2, pi)
    V3, k3 = value_iteration(g, p, step)
    print(f'价值迭代：{k3} 轮收敛');show(V3, greedy(V3, g, p, step))
    for st in (-.02, -.1, -.3, -.6, -1.2):
        Vs, _ = value_iteration(g, p, st)
        print('每步', st);show(Vs, greedy(Vs, g, p, st))
    Vd, kd = value_iteration(g, 0, step)
    print('不打滑', kd);show(Vd, greedy(Vd, g, 0, step))


def walk(pi, gamma, p, step, r, tmax=100):
    """沿着策略走一遍：每步抽一个数决定滑不滑、往哪边滑。返回 (回报, 路径, 是否打滑)"""
    s, G, disc, path, slips = START, 0.0, 1.0, [START], []
    while not term(s) and len(slips) < tmax:
        a = pi[s].index(max(pi[s]))
        u = r()
        b = a if u < 1 - p else (a + 1) % 4 if u < 1 - p / 2 else (a + 3) % 4
        s = move(s, b)
        G += disc * R(s, step)
        disc *= gamma
        path.append(s)
        slips.append(b != a)
    return G, path, slips
