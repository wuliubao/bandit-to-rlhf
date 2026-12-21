"""第5层 边走边学怎么走：Q-learning 和 SARSA 的 Python 参考实现。
悬崖边的石板路：ROWS 行 COLS 列，起点在左下角，终点在右下角，中间那一段是悬崖。
每走一步 −1；掉下悬崖 −100，回到起点接着走（和教材里的悬崖行走一样）；走进终点这一局结束。
格子编号 i = 行 × COLS + 列。动作 0 上 1 右 2 下 3 左。
随机数和页面里的 NV.rng 一样：每个学法自己一条流，每步先抽一个数决定探不探索，探索时再抽一个数选方向。"""
from layer0 import rng

ROWS, COLS = 4, 8
START, GOAL = (ROWS - 1) * COLS, ROWS * COLS - 1
CLIFF = set(range(START + 1, GOAL))
NC = ROWS * COLS
DIRS = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def move(i, a):
    r, c = divmod(i, COLS)
    r2, c2 = r + DIRS[a][0], c + DIRS[a][1]
    if not (0 <= r2 < ROWS and 0 <= c2 < COLS):
        return i
    return r2 * COLS + c2


def env_step(s, a):
    """返回 (下一格, 奖励, 是否结束, 是否掉下去)"""
    s2 = move(s, a)
    if s2 in CLIFF:
        return START, -100.0, False, True
    if s2 == GOAL:
        return GOAL, -1.0, True, False
    return s2, -1.0, False, False


def argmax(q):
    b = 0
    for a in range(1, 4):
        if q[a] > q[b]:
            b = a
    return b


def eps_greedy(Q, s, eps, r):
    if r() < eps:
        return int(r() * 4)
    return argmax(Q[s])


class Learner:
    def __init__(s, method='q', alpha=.5, gamma=1.0, eps=.1, seed=1, tmax=500):
        s.method, s.alpha, s.gamma, s.eps, s.tmax = method, alpha, gamma, eps, tmax
        s.r = rng(seed)
        s.Q = [[0.0] * 4 for _ in range(NC)]
        s.returns, s.falls = [], []

    def episode(s):
        """跑一局，边走边更新；返回这一局的 (回报, 步数, 掉了几次, 路径)"""
        Q, st, G, falls, path = s.Q, START, 0.0, 0, [START]
        a = eps_greedy(Q, st, s.eps, s.r)
        for t in range(s.tmax):
            s2, rew, done, fell = env_step(st, a)
            G += rew
            falls += fell
            path.append(s2)
            if s.method == 'q':                       # Q-learning：目标取下一格最大的 Q
                target = rew + (0.0 if done else s.gamma * max(Q[s2]))
                Q[st][a] += s.alpha * (target - Q[st][a])
                a2 = eps_greedy(Q, s2, s.eps, s.r)
            else:                                     # SARSA：先选好下一步真正要做的动作，目标用它的 Q
                a2 = eps_greedy(Q, s2, s.eps, s.r)
                target = rew + (0.0 if done else s.gamma * Q[s2][a2])
                Q[st][a] += s.alpha * (target - Q[st][a])
            st, a = s2, a2
            if done:
                break
        s.returns.append(G)
        s.falls.append(falls)
        return G, t + 1, falls, path

    def greedy_path(s, tmax=60):
        """学完以后不探索、只按最大的 Q 走一遍"""
        st, G, path = START, 0.0, [START]
        for _ in range(tmax):
            s2, rew, done, fell = env_step(st, argmax(s.Q[st]))
            G += rew
            path.append(s2)
            st = s2
            if done:
                break
        return G, path


def compare(n=500, runs=100, **kw):
    acc = {m: [0.0] * n for m in ('q', 's')}
    for k in range(1, runs + 1):
        for m in ('q', 's'):
            L = Learner(m, seed=k, **kw)
            for t in range(n):
                acc[m][t] += L.episode()[0]
    return {m: [v / runs for v in acc[m]] for m in acc}


def draw_path(path):
    g = [['.'] * COLS for _ in range(ROWS)]
    for i in CLIFF:
        g[i // COLS][i % COLS] = 'x'
    for i in path:
        g[i // COLS][i % COLS] = '*'
    return '\n'.join(''.join(r) for r in g)


if __name__ == '__main__':
    # 页面上的三组设定：默认 ε = 0.1（种子 3），小实验 ε = 0.01（种子 3）和 ε = 0.3（种子 2）
    for eps, seed in ((.1, 3), (.01, 3), (.3, 2)):
        print(f'ε = {eps}，种子 {seed}，各跑 500 局')
        for m in ('q', 's'):
            L = Learner(m, eps=eps, seed=seed)
            for _ in range(500):
                L.episode()
            G, p = L.greedy_path()
            print(' ', 'Q-learning' if m == 'q' else 'SARSA', '最后 100 局的平均回报', round(sum(L.returns[-100:]) / 100, 1), '不探索走一遍', G)
            print('   ' + draw_path(p).replace('\n', '\n   '))
        c = compare(eps=eps)
        print('  100 次平均，最后 100 局：Q-learning', round(sum(c['q'][-100:]) / 100, 1), 'SARSA', round(sum(c['s'][-100:]) / 100, 1))
