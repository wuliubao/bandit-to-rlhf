"""第13层 DPO 和 GRPO 的参考实现（NumPy，反向传播手写）。小模型、数据、标注员、奖励模型、PPO 和考试都从 layer12 里拿。
DPO：不学奖励模型。策略比原来的模型（SFT）更想写哪一句，就当它给哪一句打的分高：
    藏着的分 = β·[log π(下句) − log π_SFT(下句)]，损失 = −log σ(挑中的分 − 没挑中的分)
    一步 32 对；从头到尾不用自己写句子。为了画曲线，每学 8 步让它写 64 句看看，这 64 句不参加学习。
GRPO：不要 Critic。同一个上句写 K 句，一起打分，谁比这一组的平均高多少，就是谁的优势，一句里每个字都一样：
    A = (Q − 组平均) / 组标准差，Q = 分 − β·KL；其余（裁剪、反复学 4 遍、β）和第12层的 PPO 一样
    打分可以用奖励模型，也可以直接用标注员的规矩（rm 传 None）。
随机数：挑标注对或上句（seed）、抽字（seed + 1000）、看一眼时抽字（seed + 2000）各一条。"""
import math
import numpy as np
from layer0 import rng
from layer12 import Data, Adam, L, view, body, body_back, logp_all, lm_back, answer, score, ends, gold, exam


def pick(lp, A):
    return np.take_along_axis(lp, A[..., None], 2)[..., 0]


def mask(A):
    """写到句号为止算 1，后面补的算 0"""
    return (np.arange(L)[None] <= ends(A)[:, None]).astype(float)


def logps(d, p, U, A):
    """每个字的 log π，句号后面的是 0"""
    W = view(p, d.lay)
    return pick(logp_all(W, body(W, np.concatenate([U, A], 1)[:, :-1])[0][:, 5:]), A) * mask(A)


def push(d, p, opt, U, A, f):
    """改一次策略：f 吃每个字现在的 log π，吐出损失对它的梯度"""
    W, g = view(p, d.lay), np.zeros(d.lay[1])
    y, c = body(W, np.concatenate([U, A], 1)[:, :-1])
    lp = logp_all(W, y[:, 5:])
    w = f(pick(lp, A))
    dz = -np.exp(lp) * w[..., None]
    np.put_along_axis(dz, A[..., None], np.take_along_axis(dz, A[..., None], 2) + w[..., None], 2)
    G, dy = view(g, d.lay), np.zeros_like(y)
    dy[:, 5:] = lm_back(W, G, dz, y[:, 5:])
    body_back(W, G, dy, c)
    opt.step(p, g)


# ---------- DPO ----------
class DPO:
    def __init__(s, d, sft, beta=.2, n=1024, B=32, lr=1e-3, seed=1):
        s.d, s.ref, s.beta, s.n, s.B = d, sft, beta, n, B
        s.pi, s.o, s.r, s.rl, s.q = sft.copy(), Adam(d.lay[1], lr), rng(seed), rng(seed + 2000), []
        P = d.pairs[:n]
        s.U, s.W, s.Z = d.up[[x[0] for x in P]], np.array([x[1] for x in P]), np.array([x[2] for x in P])   # 上句、挑中的、没挑中的
        s.fw, s.fz = logps(d, sft, s.U, s.W).sum(1), logps(d, sft, s.U, s.Z).sum(1)                       # 原来的模型写它们的 log 概率，算一次就够
        s.hist, s.look = [], []

    def step(s):
        if not s.q:                                    # 一遍学完，重新洗牌（和奖励模型的洗法一样）
            s.q = list(range(s.n))
            for i in range(s.n - 1, 0, -1):
                j = int(s.r() * (i + 1))
                s.q[i], s.q[j] = s.q[j], s.q[i]
        b, s.q = s.q[:s.B], s.q[s.B:]
        m, A = len(b), np.concatenate([s.W[b], s.Z[b]])
        M = mask(A)

        def f(lp):
            t = (lp * M).sum(1)
            dw, dz = t[:m] - s.fw[b], t[m:] - s.fz[b]                  # 比原来的模型更想写多少
            x = s.beta * (dw - dz)                                     # 藏着的分，挑中的减没挑中的
            s.last = dict(b=b, dw=dw, dz=dz)
            s.hist.append((np.logaddexp(0, -x).mean(), dw.mean(), dz.mean(), (x > 0).mean()))
            k = -s.beta / (1 + np.exp(x)) / m
            return np.concatenate([k, -k])[:, None] * M
        push(s.d, s.pi, s.o, np.concatenate([s.U[b], s.U[b]]), A, f)

    def peek(s, n=64):
        """旁观：让它写 64 句，标注员看看。不参加学习"""
        d = s.d
        U = d.up[d.test[:n]]
        A, LP, M = answer(d, view(s.pi, d.lay), U, s.rl)
        s.see = dict(U=U, A=A, kl=(LP - logps(d, s.ref, U, A)) * M)
        s.look.append((len(s.hist), gold(d, A).mean(), s.see['kl'].sum(1).mean()))


# ---------- GRPO ----------
class GRPO:
    def __init__(s, d, sft, rm, nm, beta=.1, K=8, B=64, eps=.2, epochs=4, lr=1e-3, seed=1):
        s.d, s.ref, s.rm, s.nm, s.beta, s.K, s.B, s.eps, s.epochs = d, sft, rm, nm, beta, K, B, eps, epochs
        s.pi, s.o, s.ru, s.ra, s.hist = sft.copy(), Adam(d.lay[1], lr), rng(seed), rng(seed + 1000), []

    def step(s):
        d, B, K = s.d, s.B, s.K
        g = [d.tune[int(s.ru() * len(d.tune))] for _ in range(B // K)]
        U = d.up[np.repeat(g, K)]                                       # 同一个上句连着写 K 句
        A, LP, M = answer(d, view(s.pi, d.lay), U, s.ra)
        kl = (LP - logps(d, s.ref, U, A)) * M
        R = gold(d, A) if s.rm is None else (score(d, s.rm, U, A) - s.nm[0]) / s.nm[1]
        Q = (R - s.beta * kl.sum(1)).reshape(-1, K)
        a = ((Q - Q.mean(1, keepdims=True)) / (Q.std(1, keepdims=True) + 1e-4)).reshape(-1)
        s.last = dict(U=U, A=A, R=R, kl=kl, a=a)
        s.hist.append((R.mean(), gold(d, A).mean(), kl.sum(1).mean()))
        n, a = M.sum(), a[:, None] * M

        def f(lp):
            q = np.exp(lp - LP)
            on = np.where(a > 0, q <= 1 + s.eps, q >= 1 - s.eps)         # 第11层的裁剪
            return -(q * a * on) * M / n
        for _ in range(s.epochs):
            push(d, s.pi, s.o, U, A, f)


def right(d, p, sft, lo=1024):
    """没用来学的标注对：标注员心里分得出高低的那些，藏着的分判对了多少"""
    b = d.pairs[lo:]
    U, A, Z = d.up[[x[0] for x in b]], np.array([x[1] for x in b]), np.array([x[2] for x in b])
    x = (logps(d, p, U, A) - logps(d, sft, U, A)).sum(1) - (logps(d, p, U, Z) - logps(d, sft, U, Z)).sum(1)
    g = gold(d, A) - gold(d, Z)
    k = np.abs(g) > .5
    return float(((x > 0) == (g > 0))[k].mean())


if __name__ == '__main__':
    import sys
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    d = Data()
    s0 = d.weights('sft')
    say = lambda E: f'标注员打分 {np.mean([e["gold"] for e in E]):.2f}，五个字 {np.mean([e["five"] for e in E]):.0%}，有夜景 {np.mean([e["night"] for e in E]):.0%}，有重复字 {np.mean([e["rep"] for e in E]):.0%}，KL {np.mean([e["kl"] for e in E]):.1f}　' + '　'.join(E[0]['text'][:4])
    print('有监督微调：' + say([exam(d, s0, s0)]))
    for n, beta in ((1024, .05), (1024, .1), (1024, .2), (1024, .5), (256, .2)):
        P = [DPO(d, s0, beta, n, seed=k) for k in range(1, S + 1)]
        for t in (32, 128, 256, 512):
            for p in P:
                while len(p.hist) < t:
                    p.step()
            h = np.mean([np.mean(p.hist[-8:], 0) for p in P], 0)
            print(f'DPO {n} 对 β = {beta}，{t} 步：损失 {h[0]:.2f}，挑中的 {h[1]:.1f}，没挑中的 {h[2]:.1f}，没学过的对判对 {np.mean([right(d, p.pi, s0) for p in P]):.0%}；' + say([exam(d, p.pi, s0) for p in P]), flush=True)
    for name, rm, set_ in (('奖励模型', 'rm1024', ((0, 8), (.05, 8), (.1, 8), (.2, 8), (.1, 2), (.1, 4), (.1, 16))), ('规矩', None, ((0, 8), (.1, 8)))):
        for beta, K in set_:
            E = []
            for k in range(1, S + 1):
                P = GRPO(d, s0, d.weights(rm) if rm else None, d.J['norm'].get(rm), beta, K, seed=k)
                for _ in range(60):
                    P.step()
                E.append(exam(d, P.pi, s0))
            print(f'GRPO 用{name}打分 一组 {K} 句 β = {beta}，60 轮：' + say(E), flush=True)
