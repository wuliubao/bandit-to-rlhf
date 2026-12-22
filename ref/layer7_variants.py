"""第7层的两个变体：Double DQN 和 Dueling。页面上只讲思路，这里是“在这条石板路上看不出差别”那句话的依据。
Double：现在的网络挑下一步，目标网络给这一步打分。
Dueling：输出层改成四个 A(s, a) 加一个 V(s)，Q = V + A − A 的平均。
用法：python layer7_variants.py（各跑 20 次、每次 300 局，要十几分钟；加一个数字可以只跑前几个种子）"""
import math
from layer0 import rng, gauss
import layer7 as m
from layer7 import DQN, H, CAP, BATCH, argmax


class Double(DQN):
    def y_next(s, x2):
        return m.forward(s.T, x2)[1][argmax(m.forward(s.P, x2)[1])]


class Dueling(DQN):
    """W2、b2 多一行：前四行是 A，第五行是 V"""
    def __init__(s, **kw):
        super().__init__(**kw)
        r = rng(kw.get('seed', 3) + 2000)
        c = math.sqrt(1 / H)
        for _ in range(H * 6):                 # 跳过 W1 和前四行已经用掉的高斯数
            gauss(r)
        s.P[2].append([gauss(r) * c for _ in range(H)])
        s.P[3].append(0.0)
        s.T = m.copy(s.P)
        for Z in (s.M, s.V):
            Z[2].append([0.0] * H)
            Z[3].append(0.0)


def dueling_forward(P, x):
    W1, b1, W2, b2 = P
    h = []
    for j in range(H):
        v = W1[j][0] * x[0] + W1[j][1] * x[1] + b1[j]
        h.append(v if v > 0 else 0.0)
    o = []
    for a in range(5):
        v = 0.0
        for j in range(H):
            v += W2[a][j] * h[j]
        o.append(v + b2[a])
    mean = (o[0] + o[1] + o[2] + o[3]) / 4
    return h, [o[4] + o[a] - mean for a in range(4)]


def learn(s, fw, rows):
    """和 layer7.DQN.learn 一样，只是输出层可以多一行，目标可以换算法"""
    n, idx = len(s.D), []
    idx = [int(s.rB() * n) for _ in range(BATCH)]
    gW1, gb1 = [[0.0, 0.0] for _ in range(H)], [0.0] * H
    gW2, gb2 = [[0.0] * H for _ in range(rows)], [0.0] * rows
    for i in idx:
        x, a, r, x2, done = s.D[i]
        y = r + (0.0 if done else (s.y_next(x2) if hasattr(s, 'y_next') else max(fw(s.T, x2)[1])))
        h, q = fw(s.P, x)
        g = -(y - q[a]) / BATCH
        go = [g * ((1 if k == a else 0) - .25) for k in range(4)] + [g] if rows == 5 else [g if k == a else 0.0 for k in range(4)]
        for k in range(rows):
            for j in range(H):
                gW2[k][j] += go[k] * h[j]
            gb2[k] += go[k]
        for j in range(H):
            if h[j] > 0:
                gh = 0.0
                for k in range(rows):
                    gh += go[k] * s.P[2][k][j]
                gW1[j][0] += gh * x[0]
                gW1[j][1] += gh * x[1]
                gb1[j] += gh
    s.updates += 1
    s.p1 *= 0.9
    s.p2 *= 0.999
    c1, c2 = 1 - s.p1, 1 - s.p2

    def adam(p, mm, v, g, k):
        mm[k] = 0.9 * mm[k] + 0.1 * g
        v[k] = 0.999 * v[k] + 0.001 * g * g
        p[k] -= s.lr * (mm[k] / c1) / (math.sqrt(v[k] / c2) + 1e-8)
    for j in range(H):
        for k in range(2):
            adam(s.P[0][j], s.M[0][j], s.V[0][j], gW1[j][k], k)
        adam(s.P[1], s.M[1], s.V[1], gb1[j], j)
    for k in range(rows):
        for j in range(H):
            adam(s.P[2][k], s.M[2][k], s.V[2][k], gW2[k][j], j)
        adam(s.P[3], s.M[3], s.V[3], gb2[k], k)


Double.learn = lambda s: learn(s, m.forward, 4)
Dueling.learn = lambda s: learn(s, dueling_forward, 5)


def run(kind, seed, n=300):
    base = m.forward
    if kind == 'dueling':
        m.forward = dueling_forward            # act、greedy、q_start 都从 layer7 里取 forward
    try:
        L = (Dueling if kind == 'dueling' else Double)(seed=seed)
        for _ in range(n):
            L.episode()
        g = [L.greedy(seed=k) for k in range(1, 21)]
        return L.returns, L.steps, L.q_start(), sum(x[0] for x in g) / 20, sum(x[1] for x in g)
    finally:
        m.forward = base


if __name__ == '__main__':
    import sys
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    for kind in ('double', 'dueling'):
        R = [run(kind, s) for s in range(1, N + 1)]
        print(kind, N, '次平均：最后 100 局', round(sum(sum(r[0][200:]) / 100 for r in R) / N, 1), '步数', round(sum(r[1] for r in R) / N),
              '不探索走 20 遍', round(sum(r[3] for r in R) / N, 1), '起点 Q 低于走法回报的有', sum(r[2] < r[3] for r in R), '次', flush=True)
