"""第1层第3步「往后看」里的数：换成课程第 05 讲的点击率例子，UCB 的 c 要跟着奖励的大小改。

奖励只有 0 或 1（点了是 1），5 个商品的点击率 0.2、0.4、0.6、0.8、0.3，和课程一样。
三种方法各跑 200 次、每次 1000 轮，看平均后悔值。汤普森的信念是 Beta(点击 + 1, 没点 + 1)。
这里用 NumPy 自己的随机数，不和页面逐位对应，只看大小。
"""
import numpy as np

P = np.array([.2, .4, .6, .8, .3])
K, T, RUNS = len(P), 1000, 200


def run(method, seed, eps=.1, c=2.):
    rng = np.random.default_rng(seed)
    Q, N = np.zeros(K), np.zeros(K)
    alpha, beta = np.ones(K), np.ones(K)
    regret = 0.
    for t in range(T):
        if method == 'eps':
            a = rng.integers(K) if rng.random() < eps else int(np.argmax(Q))
        elif method == 'ucb':
            a = int(np.argmin(N)) if (N == 0).any() else int(np.argmax(Q + c * np.sqrt(np.log(t) / N)))
        else:
            a = int(np.argmax(rng.beta(alpha, beta)))
        r = float(rng.random() < P[a])
        N[a] += 1
        Q[a] += (r - Q[a]) / N[a]
        alpha[a] += r
        beta[a] += 1 - r
        regret += P.max() - P[a]
    return regret


if __name__ == '__main__':
    for name, method, kw in [('ε-贪心 ε=0.1', 'eps', {}), ('UCB c=2', 'ucb', {'c': 2.}),
                             ('UCB c=0.5', 'ucb', {'c': .5}), ('汤普森', 'ts', {})]:
        avg = np.mean([run(method, s, **kw) for s in range(RUNS)])
        print(f'{name:12s} 平均后悔值 {avg:6.1f}')
