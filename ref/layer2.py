"""第2层 一串决策：MDP 和回报 的 Python 参考实现。
走廊 7 块石板 0..6，两头是终点：走进 0 拿 +1，走进 6 拿 +10，其余 0。
随机数和页面里的 NV.rng 一样；每一步都抽两个数：先抽策略（rA），再抽打滑（rE），
所以换策略、换打滑概率，随机数的顺序不变。"""
from layer0 import rng

N, LEFT, RIGHT = 7, 1.0, 10.0
PI_RIGHT = {'right': 1.0, 'left': 0.0, 'rand': .5}


def R(s):
    return LEFT if s == 0 else RIGHT if s == N - 1 else 0.0


def episode(s0, pol, p, rA, rE, tmax=1000):
    """跑一局，返回 (步数 T, 终点奖励, 状态序列, 是否打滑序列)。奖励只在最后一步，G = γ^(T-1) × 终点奖励"""
    s, states, slips = s0, [s0], []
    while True:
        a = 1 if rA() < PI_RIGHT[pol] else -1
        slip = rE() < p
        if slip:
            a = -a
        s += a
        states.append(s)
        slips.append(slip)
        if s in (0, N - 1) or len(slips) >= tmax:
            return len(slips), R(s), states, slips


def G_of(T, rend, gamma):
    return gamma ** (T - 1) * rend


def exact_V(pol, gamma, p, tol=1e-13, it=200000):
    """按策略和打滑概率反复代入，直到不再变化（第3层会细讲）"""
    V = [0.0] * N
    pr = PI_RIGHT[pol]
    for _ in range(it):
        nv = [0.0] * N
        d = 0.0
        for s in range(1, N - 1):
            v = 0.0
            for a, pa in ((1, pr), (-1, 1 - pr)):
                if pa == 0:
                    continue
                q = (1 - p) * (R(s + a) + gamma * V[s + a]) + p * (R(s - a) + gamma * V[s - a])
                v += pa * q
            nv[s] = v
            d = max(d, abs(v - V[s]))
        V = nv
        if d < tol:
            break
    return V


class Run:
    def __init__(s, pol='right', gamma=.9, p=0., seedA=1, seedE=2):
        s.pol, s.gamma, s.p = pol, gamma, p
        s.rA, s.rE = rng(seedA), rng(seedE)
        s.eps = {k: [] for k in range(1, N - 1)}   # 每个起点：[(T, 终点奖励), ...]

    def run(s, s0):
        T, rend, st, sl = episode(s0, s.pol, s.p, s.rA, s.rE)
        s.eps[s0].append((T, rend))
        return T, rend, st, sl

    def V_est(s, k):
        e = s.eps[k]
        return sum(G_of(T, r, s.gamma) for T, r in e) / len(e) if e else 0.0


if __name__ == '__main__':
    print('γ = 0.9 精确 V（一直往右，不打滑）', [round(v, 4) for v in exact_V('right', .9, 0)])
    print('γ = 1 随便走：V(s) = 1 + 1.5 s', [round(v, 4) for v in exact_V('rand', 1., 0)])
    for p in (.2, .3):
        print(f'一直往右，γ = 0.9，打滑 {p}', [round(v, 4) for v in exact_V('right', .9, p)])
    # 交叉点：从 1 号出发，往左 G = 1，往右 G = 10 γ^4
    print('交叉 γ =', round(0.1 ** .25, 4))
    # 一个固定种子的样例
    R1 = Run('right', .9, .3, 1, 2)
    for _ in range(5):
        print(R1.run(1)[:3])
