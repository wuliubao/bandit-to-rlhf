"""第7层 DQN 的 Python 参考实现。
还是第6层那条滑的悬崖石板路（位置是两个实数，每步沿方向走 1，再滑一点），只是 Q 不再用人挑的 32 个特征算，
换成一张小神经网络：输入两个数 s̃ = (x/4 − 1, z/2 − 1)，隐藏层 32 个 ReLU 单元 h = ReLU(W1 s̃ + b1)，
输出四个 Q = W2 h + b2。最后一层和第6层的 Q = Wφ(s) 一样，只是 φ 换成了网络自己算的 h。
再加两样东西：
- 经验回放：每走一步把 (s, a, r, s′, 是否结束) 存进一个能装 10000 条的回放池，每次从池里随机抽 32 条一起学；
- 目标网络：算目标 r + γ max Q(s′, ·) 用的是网络的一份旧拷贝 θ⁻，每 200 步才照抄一次。
损失是 ½(Q(s, a) − y)² 在 32 条上的平均，反向传播求梯度，用 Adam 调步长（学习率 0.003）。
所有加法、乘法的顺序都和页面里的 JS 一样，所以两边每一局的回报、步数完全相同（四种开关各 20 个种子都逐局比过）；
权重和 Q 只在小数第 15 位左右有差别，来自高斯随机数里的对数和余弦。
max_bias 是页面第 7 步的小算例：四个方向真值都是 0，为什么取最大会高估，一份挑、另一份打分为什么就不会。
随机数（和页面里的 NV.rng、NV.gauss 一样）：选动作一条（种子 seed），地面打滑一条（seed + 1000），
初始权重一条（seed + 2000），从回放池里抽样一条（seed + 3000）。"""
import math
from layer0 import rng, gauss
from layer6 import env_step, START, in_goal

H = 32          # 隐藏单元个数，和第6层的特征一样多
CAP = 10000     # 回放池能装多少条
BATCH = 32      # 每次抽多少条一起学
WARM = 500      # 池里先攒够这么多步才开始学
SYNC = 200      # 目标网络每走这么多步照抄一次


def norm(s): return (s[0] / 4 - 1, s[1] / 2 - 1)   # 位置缩到 [−1, 1]


def argmax(q):
    b = 0
    for a in range(1, 4):
        if q[a] > q[b]:
            b = a
    return b


def forward(P, x):
    """P = [W1, b1, W2, b2]；返回 (h, q)"""
    W1, b1, W2, b2 = P
    h = []
    for j in range(H):
        v = W1[j][0] * x[0] + W1[j][1] * x[1] + b1[j]
        h.append(v if v > 0 else 0.0)
    q = []
    for a in range(4):
        v = 0.0
        for j in range(H):
            v += W2[a][j] * h[j]
        q.append(v + b2[a])
    return h, q


def copy(P): return [[r[:] for r in P[0]], P[1][:], [r[:] for r in P[2]], P[3][:]]


class DQN:
    def __init__(s, lr=.003, eps=.1, gamma=1.0, noise=.2, seed=3, replay=True, target=True, tmax=500):
        s.lr, s.eps, s.gamma, s.noise, s.replay, s.target, s.tmax = lr, eps, gamma, noise, replay, target, tmax
        s.rA, s.rE, rI, s.rB = rng(seed), rng(seed + 1000), rng(seed + 2000), rng(seed + 3000)
        c = math.sqrt(1 / H)
        W1 = [[gauss(rI), gauss(rI)] for _ in range(H)]          # 方差 2 / 输入个数 = 1
        W2 = [[gauss(rI) * c for _ in range(H)] for _ in range(4)]
        s.P = [W1, [0.0] * H, W2, [0.0] * 4]
        s.T = copy(s.P)                                            # 目标网络
        s.M = [[[0.0, 0.0] for _ in range(H)], [0.0] * H, [[0.0] * H for _ in range(4)], [0.0] * 4]
        s.V = [[[0.0, 0.0] for _ in range(H)], [0.0] * H, [[0.0] * H for _ in range(4)], [0.0] * 4]
        s.p1, s.p2 = 1.0, 1.0                                      # 0.9 和 0.999 的 t 次方，Adam 的偏差修正
        s.D, s.pos, s.steps, s.updates = [], 0, 0, 0
        s.returns, s.falls, s.lens = [], [], []

    def act(s, x):
        if s.rA() < s.eps:
            return int(s.rA() * 4)
        return argmax(forward(s.P, x)[1])

    def learn(s):
        """抽一批，算目标和 δ，反向传播，Adam 走一步；返回这一批的下标、目标和 δ"""
        n = len(s.D)
        if s.replay == 'recent':                                   # 也学 32 条，但不随机，只拿最近的 32 条
            idx = [(s.pos - 1 - k) % CAP for k in range(BATCH)]
        elif s.replay:
            idx = [int(s.rB() * n) for _ in range(BATCH)]
        else:                                                      # 不回放：只学刚走的那一步
            idx = [(s.pos - 1) % CAP]
        B = len(idx)
        TP = s.T if s.target else s.P
        gW1 = [[0.0, 0.0] for _ in range(H)]
        gb1 = [0.0] * H
        gW2 = [[0.0] * H for _ in range(4)]
        gb2 = [0.0] * 4
        ys, ds = [], []
        for i in idx:
            x, a, r, x2, done = s.D[i]
            y = r + (0.0 if done else s.gamma * max(forward(TP, x2)[1]))
            h, q = forward(s.P, x)
            d = y - q[a]                                           # TD 误差 δ
            ys.append(y)
            ds.append(d)
            g = -d / B                                             # ½(q − y)² 对 q[a] 的导数，再除以批大小
            for j in range(H):
                gW2[a][j] += g * h[j]
            gb2[a] += g
            for j in range(H):
                if h[j] > 0:
                    gh = g * s.P[2][a][j]
                    gW1[j][0] += gh * x[0]
                    gW1[j][1] += gh * x[1]
                    gb1[j] += gh
        s.updates += 1
        s.p1 *= 0.9
        s.p2 *= 0.999
        c1, c2 = 1 - s.p1, 1 - s.p2

        def adam(p, m, v, g, k):
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g * g
            p[k] -= s.lr * (m[k] / c1) / (math.sqrt(v[k] / c2) + 1e-8)
        for j in range(H):
            for k in range(2):
                adam(s.P[0][j], s.M[0][j], s.V[0][j], gW1[j][k], k)
        for j in range(H):
            adam(s.P[1], s.M[1], s.V[1], gb1[j], j)
        for a in range(4):
            for j in range(H):
                adam(s.P[2][a], s.M[2][a], s.V[2][a], gW2[a][j], j)
        for a in range(4):
            adam(s.P[3], s.M[3], s.V[3], gb2[a], a)
        return idx, ys, ds

    def step(s, st):
        """走一步、存进回放池、（攒够了就）学一批；返回 (下一个位置, 奖励, 是否结束, 是否掉下去)"""
        x = norm(st)
        a = s.act(x)
        s2, r, done, fell, land = env_step(st, a, s.rE, s.noise)
        tr = (x, a, r, norm(s2), done)
        if len(s.D) < CAP:
            s.D.append(tr)
        else:
            s.D[s.pos] = tr
        s.pos = (s.pos + 1) % CAP
        s.steps += 1
        if s.steps >= WARM:
            s.learn()
            if s.target and s.steps % SYNC == 0:
                s.T = copy(s.P)
        return s2, r, done, fell

    def episode(s):
        st, G, falls = START, 0.0, 0
        for t in range(s.tmax):
            st, r, done, fell = s.step(st)
            G += r
            falls += fell
            if done:
                break
        s.returns.append(G)
        s.falls.append(falls)
        s.lens.append(t + 1)
        return G

    def q_start(s): return max(forward(s.P, norm(START))[1])

    def greedy(s, seed=7, tmax=60):
        r, st, G, falls = rng(seed), START, 0.0, 0
        for _ in range(tmax):
            a = argmax(forward(s.P, norm(st))[1])
            st, rew, done, fell, land = env_step(st, a, r, s.noise)
            G += rew
            falls += fell
            if done:
                break
        return G, falls


def max_bias(n=5, reps=2000, seed=1):
    """四个方向的真值都是 0，每个方向试 n 次，每次的回报带标准差 1 的噪声，取平均当估计。
    返回 reps 次里：同一份估计取最大的平均，和“一份挑、另一份打分”的平均"""
    r, m, d = rng(seed), 0.0, 0.0
    for _ in range(reps):
        A = [sum(gauss(r) for _ in range(n)) / n for _ in range(4)]
        B = [sum(gauss(r) for _ in range(n)) / n for _ in range(4)]
        k = argmax(A)
        m += A[k]
        d += B[k]
    return m / reps, d / reps


if __name__ == '__main__':
    import sys, time
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    for name, kw in (('DQN（默认）', {}), ('拿掉目标网络', dict(target=False)), ('一次也学 32 条，但只拿最近的', dict(replay='recent')), ('拿掉经验回放', dict(replay=False)), ('两样都拿掉', dict(replay=False, target=False))):
        t0 = time.time()
        L = DQN(**kw)
        for _ in range(n):
            L.episode()
        g = [L.greedy(seed=k) for k in range(1, 21)]
        tail = L.returns[-100:]
        print(f'{name} 种子 3，{n} 局（{L.steps} 步）：最后 100 局平均回报 {sum(tail) / len(tail):.1f}，掉下去 {sum(L.falls[-100:])} 次；'
              f'起点的 max Q {L.q_start():.1f}；不探索走 20 遍平均 {sum(x[0] for x in g) / 20:.1f}，掉下去 {sum(x[1] for x in g)} 次（{time.time() - t0:.0f} 秒）', flush=True)
    for n in (5, 20, 100):
        print('四个方向真值都是 0，各试', n, '次：取最大平均 %.3f，一份挑、另一份打分平均 %.3f' % max_bias(n))
