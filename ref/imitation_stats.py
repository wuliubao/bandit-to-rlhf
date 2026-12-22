"""支线 模仿学习：页面和 docs/plan.md 里那些“20 组随机数的平均”是这么来的。

    python imitation_stats.py road      # 照抄 1 到 10 圈、推一把、换成雷达（十分钟左右）
    python imitation_stats.py dagger    # DAgger 四轮（五分钟左右）
    python imitation_stats.py garden    # 20 张随机的花园反推，各换 2 张新地图（不到一分钟）
最后加一个数字，是跑几组随机数（默认 20）。"""
import sys
from imitation import *

what, S = sys.argv[1], range(1, (int(sys.argv[2]) if len(sys.argv) > 2 else 20) + 1)
mean = lambda v: sum(v) / len(v)

if what == 'road':
    for n in (1, 2, 3, 4, 5, 10):
        print(f'照抄 {n} 圈：{mean([exam(fit(lesson(n * LAP, s), s)) for s in S]):.1%}', flush=True)
    for z in (.1, .3, 1):
        print(f'示范 1 圈，每一步推一把（标准差 {z}）：{mean([exam(fit(lesson(LAP, s, z), s)) for s in S]):.1%}', flush=True)
    print(f'换成雷达，照抄 1 圈：{mean([exam(fit(lesson(LAP, s, see=radar), s), radar) for s in S]):.1%}')

if what == 'dagger':
    out = []
    for s in S:
        D, r = lesson(LAP, s), rng(s + 900)
        N = fit(D, s)
        row = [exam(N)]
        for k in range(1, 5):
            N = fit(sit_in(N, r, D), 10 * s + k)
            row.append(exam(N))
        out.append(row)
    for k in range(5):
        print(f'第 {k} 轮，题库 {LAP * (k + 1)} 条：{mean([o[k] for o in out]):.1%}')

if what == 'garden':
    W, T = {}, {}
    for s in S:
        g = wild(s)
        for n in (1, 3, 10, 30, 100):
            W.setdefault(n, []).append(irl(g, footprints(g, n, s * 10 + n)))
        E = footprints(g, 30, s * 10 + 30)
        w, more = irl(g, E), [(wild(s * 100 + 3000 + j), s * 10 + j) for j in range(9)]
        one, ten = copy_net([(g, E[0])], s), copy_net([(g, E[0])] + [(q, footprints(q, 30, j)[0]) for q, j in more], s)
        for where, q in (('原图', g), ('新图', wild(s + 1000)), ('新图', wild(s + 2000))):
            for name, p in (('园丁自己', soften(q, W0)[1]), ('反推再规划', soften(q, w)[1]), ('按位置照抄', on(q, copy_cell(g, E[0]))), ('网络照抄，看过 1 张图', net_pi(q, one)),
                            ('网络照抄，看过 10 张图', net_pi(q, ten)), ('不看地面，只抄近路', soften(q, [-2.5] * 4)[1]), ('乱走', on(q, np.ones((G4, 4))))):
                T.setdefault((where, name), []).append(tour(q, p, 5))
    for n, v in W.items():
        v = np.array(v)
        print(f'看 {n} 趟脚印：' + '，'.join(f'{l} {a:.2f} ± {b:.2f}' for l, a, b in zip(LAND, v.mean(0), v.std(0))))
    for (where, name), v in T.items():
        print(f'{where}，{name}：平均 {mean([a for a, _ in v]):.1f} 分，{mean([b for _, b in v]):.0%} 走到')
