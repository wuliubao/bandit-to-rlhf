"""支线 离线强化学习：页面和 docs/plan.md 里那些“20 组随机数的平均”是这么来的。

    python offline_stats.py main     # 四种学法，加上猜的分、目标里挑中没人走过的方向占几成（三分钟左右）
    python offline_stats.py knobs    # τ 和 α 从头拧到尾（十分钟左右）
    python offline_stats.py data     # 换几种旧记录（十分钟左右）
    python offline_stats.py eyes     # 只给网络看位置的两个数（两分钟左右）
    python offline_stats.py bold     # 旧记录里有人掉下去过（五分钟左右）
最后加一个数字，是跑几组随机数（默认 20）。每一行是 20 组随机数、每组从西门和南码头各走 50 趟的平均。"""
import sys
import offline as F
from offline import *

what, S = sys.argv[1], range(1, (int(sys.argv[2]) if len(sys.argv) > 2 else 20) + 1)
mean = lambda v: sum(v) / len(v)


def row(name, runs, more=''):
    """runs：每组随机数一对（西门的成绩，南码头的成绩）"""
    out = []
    for k, n in enumerate(('西门', '南码头')):
        c = [r[k][0] for r in runs]
        out.append(f'{n} ' + ' '.join(f'{e} {mean([q[e] for q in c]) / 50:.1%}' for e in ('东塔', '北亭', '掉下去', '没走完')) + f'，平均 {mean([r[k][1] for r in runs]):.2f} 分，最差一组到东塔 {min(q["东塔"] for q in c) / 50:.0%}')
    print(f'{name}：' + ' ｜ '.join(out) + more, flush=True)


test = lambda Q, G=None, tau=0: [exam(pick(Q, G, tau), w) for w in (WEST, SOUTH)]
top = lambda Q: Q(np.array([see(WEST), see(SOUTH)])).max(1)
WAY = [('离线 DQN', {}), ('BCQ，τ = 0.3', dict(tau=.3)), ('CQL，α = 0.3', dict(alpha=.3))]


def fresh(P, T, Q, G, tau):
    """算目标的时候，挑中的方向在 0.4 以内没有一个人走过的，占几成"""
    D = [d for t in T for d in t]
    at = np.array([d[0] for d in D])
    ok = allow(G, P.X2, tau) if tau else np.ones((P.n, 8), bool)
    a, live = np.where(ok, Q(P.X2), -np.inf).argmax(1), [i for i in range(P.n) if P.go_on[i]]
    return mean([not any((np.hypot(*(at - D[i][3]).T) < .4) & (P.A == a[i])) for i in live])


def all_ways(name, make, ways=WAY, extra=True):
    R = {}
    for s in S:
        T = make(s)
        P = Pool(T)
        G = copy_them(P, s)
        R.setdefault('照抄', []).append((test(G), 0, 0, 0, 0))
        for n, kw in ways:
            tau = kw.get('tau', 0)
            Q = learn(P, s, G=G, **kw)
            v = top(Q)
            R.setdefault(n, []).append((test(Q, G if tau else None, tau), v[0], v[1], Q(P.X).max(), fresh(P, T, Q, G, tau) if extra else 0))
    for n, v in R.items():
        row(name + n, [x[0] for x in v], '' if n == '照抄' else f' ｜ 猜西门 {mean([x[1] for x in v]):.1f}，南码头 {mean([x[2] for x in v]):.1f}，记录里最高 {mean([x[3] for x in v]):.1f}（{min(x[3] for x in v):.1f} 到 {max(x[3] for x in v):.1f}）' + (f'，目标挑中没人走过的 {mean([x[4] for x in v]):.0%}' if extra else ''))


if what == 'main':
    all_ways('', lambda s: records(100, s))

if what == 'knobs':
    R = {}
    for s in S:
        P = Pool(records(100, s))
        G = copy_them(P, s)
        for t in (0, .01, .03, .1, .2, .3, .5, .7, 1):
            R.setdefault(f'τ = {t}', []).append(test(learn(P, s, G, t), G if t else None, t))
        for a in (.001, .01, .03, .1, .3, 1, 3, 10, 30):
            R.setdefault(f'α = {a}', []).append(test(learn(P, s, alpha=a)))
    for n, v in R.items():
        row(n, v)

if what == 'data':
    for name, make in (('只有 20 趟，', lambda s: records(20, s)), ('300 趟，', lambda s: records(300, s)), ('100 趟全是从西门到东塔的，', lambda s: records(100, s, 'x')), ('200 趟乱走的，', lambda s: records(200, s, 'r')),
                       ('两拨人，外加 50 趟乱走的，', lambda s: records(150, s, 'wsr'))):
        all_ways(name, make, extra=False)

if what == 'bold':
    for b in (.1, .3):
        n = mean([sum(t[-1][5] == '掉下去' for t in records(100, s, 'ws', b)) for s in S])
        all_ways(f'每一步有 {b:.0%} 随便迈（100 趟里掉下去 {n:.0f} 趟），', lambda s: records(100, s, 'ws', b), extra=False)

if what == 'eyes':
    F.see = lambda s: [s[0] / 6 - 1, s[1] / 4.5 - 1]
    F.Net = lambda sz, t, r: Net([2] + sz[1:], t, r)
    see = F.see
    all_ways('只看两个数，', lambda s: records(100, s), extra=False)
