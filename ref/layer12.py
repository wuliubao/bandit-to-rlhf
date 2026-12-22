"""第12层 RLHF 的参考实现（NumPy，反向传播手写）。
模型：两块的小 Transformer，宽 32，2 个头，前馈 64，最多 16 个字，字表 403（， 。 ▢ 加 400 个常用字），输入输出共用一张字表，30387 个参数。
任务：给上句（5 个字加逗号），写下句，写到句号就停。
三段：
1 有监督微调（SFT）：人写的对句，只在下句上算交叉熵
2 奖励模型：同一个上句两个下句，标注员挑一个好的，学 P(A 比 B 好) = σ(r_A − r_B)
3 PPO：一个字一步；写完由奖励模型打分，每个字再扣 β·log(π / π_SFT)；Critic 从奖励模型的权重开始
“标注员”是一条规则（gold）：下句里有夜景的字 +1（一个就够），每重复一个字 −1，格式不对 −2；两句比的时候按 σ(3·分差) 的概率挑。
随机数用 ref.rng（和页面里的 NV.rng 一样）。权重和数据在 rlhf/rlhf-data.js，由 rlhf/pretrain.py 和 rlhf/make_data.py 生成。"""
import json, math, base64, pathlib
import numpy as np
from layer0 import rng

D, H, FF, NB, T = 32, 2, 64, 2, 16
DK = D // H
COMMA, STOP, UNK = 0, 1, 2          # ， 。 ▢
L = 8                               # 下句最多写 8 个字，写到。就停
NIGHT = '月夜星光明影霜露晓暮夕'


# ---------- 参数摊平成一串 ----------
def layout(V):
    o, at = {}, 0
    for k, sh in [('E', (V, D)), ('P', (T, D))] + [(k + str(b), sh) for b in range(NB) for k, sh in (('Wq', (D, D)), ('Wk', (D, D)), ('Wv', (D, D)), ('Wo', (D, D)), ('W1', (D, FF)), ('b1', (FF,)), ('W2', (FF, D)), ('b2', (D,)))] + [('bu', (V,)), ('h', (D,)), ('hb', (1,))]:
        n = int(np.prod(sh))
        o[k] = (at, sh)
        at += n
    return o, at                    # 最后 33 个数是打分的头（h、hb），只有奖励模型和 Critic 用


def view(p, lay):
    return {k: p[a:a + int(np.prod(sh))].reshape(sh) for k, (a, sh) in lay[0].items()}


def ln(x):
    x = x - x.mean(-1, keepdims=True)
    s = np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
    return x / s, s


def ln_back(dy, y, s):
    return (dy - dy.mean(-1, keepdims=True) - y * (dy * y).mean(-1, keepdims=True)) / s


def body(W, tok):
    """返回每个位置最后的 32 个数，和反向传播要用的中间结果"""
    B, n = tok.shape
    x, cache, mask = W['E'][tok] + W['P'][:n], [], np.triu(np.ones((n, n), bool), 1)
    for b in range(NB):
        h, s = ln(x)
        q, k, v = [(h @ W[w + str(b)]).reshape(B, n, H, DK).transpose(0, 2, 1, 3) for w in ('Wq', 'Wk', 'Wv')]
        a = q @ k.transpose(0, 1, 3, 2) / math.sqrt(DK)
        a[:, :, mask] = -np.inf
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        o = (a @ v).transpose(0, 2, 1, 3).reshape(B, n, D)
        x = x + o @ W[f'Wo{b}']
        h2, s2 = ln(x)
        r = np.maximum(h2 @ W[f'W1{b}'] + W[f'b1{b}'], 0)
        x = x + r @ W[f'W2{b}'] + W[f'b2{b}']
        cache.append((h, s, q, k, v, a, o, h2, s2, r))
    y, s = ln(x)
    return y, (tok, cache, y, s)


def body_back(W, G, dy, c):
    """dy：损失对最后 32 个数的梯度；往回传，累加到 G"""
    tok, cache, y, s = c
    B, n = tok.shape
    dx = ln_back(dy, y, s)
    fl = lambda t, m: t.reshape(-1, m)
    for b in reversed(range(NB)):
        h, s, q, k, v, a, o, h2, s2, r = cache[b]
        G[f'W2{b}'] += fl(r, FF).T @ fl(dx, D)
        G[f'b2{b}'] += fl(dx, D).sum(0)
        dr = (dx @ W[f'W2{b}'].T) * (r > 0)
        G[f'W1{b}'] += fl(h2, D).T @ fl(dr, FF)
        G[f'b1{b}'] += fl(dr, FF).sum(0)
        dx = dx + ln_back(dr @ W[f'W1{b}'].T, h2, s2)
        G[f'Wo{b}'] += fl(o, D).T @ fl(dx, D)
        do = (dx @ W[f'Wo{b}'].T).reshape(B, n, H, DK).transpose(0, 2, 1, 3)
        da = do @ v.transpose(0, 1, 3, 2)
        ds = a * (da - (da * a).sum(-1, keepdims=True)) / math.sqrt(DK)
        dh = 0
        for w, dw in (('Wq', ds @ k), ('Wk', ds.transpose(0, 1, 3, 2) @ q), ('Wv', a.transpose(0, 1, 3, 2) @ do)):
            dw = dw.transpose(0, 2, 1, 3).reshape(B, n, D)
            G[w + str(b)] += fl(h, D).T @ fl(dw, D)
            dh = dh + dw @ W[w + str(b)].T
        dx = dx + ln_back(dh, h, s)
    np.add.at(G['E'], tok, dx)
    G['P'][:n] += dx.sum(0)


def logp_all(W, y):
    z = y @ W['E'].T + W['bu']
    z[..., UNK] = -np.inf           # ▢ 不许写
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return z - np.log(e.sum(-1, keepdims=True))


def lm_back(W, G, dz, y):
    """dz：损失对每个字打分的梯度；返回对 y 的梯度，顺手把字表和偏置的梯度加上"""
    G['E'] += dz.reshape(-1, dz.shape[-1]).T @ y.reshape(-1, D)
    G['bu'] += dz.reshape(-1, dz.shape[-1]).sum(0)
    return dz @ W['E']


class Adam:
    def __init__(s, n, lr):
        s.m, s.v, s.t, s.lr = np.zeros(n), np.zeros(n), 0, lr

    def step(s, p, g):
        s.t += 1
        s.m = .9 * s.m + .1 * g
        s.v = .999 * s.v + .001 * g * g
        p -= s.lr * (s.m / (1 - .9 ** s.t)) / (np.sqrt(s.v / (1 - .999 ** s.t)) + 1e-8)


# ---------- 数据 ----------
class Data:
    """rlhf-data.js：字表、对句、标注对、四份权重"""
    def __init__(s, path=None):
        t = (pathlib.Path(path) if path else next(q for q in (pathlib.Path(__file__).parent / 'rlhf/rlhf-data.js', pathlib.Path(__file__).parent.parent / 'rlhf/rlhf-data.js') if q.exists())).read_text()
        J = s.J = json.loads(t[t.index('{'):t.rindex('}') + 1])
        s.voc = J['vocab']
        s.ix = {c: i for i, c in enumerate(s.voc)}
        s.V = len(s.voc)
        s.lay = layout(s.V)
        s.night = np.array([c in NIGHT for c in s.voc])
        P = J['pairs']
        s.up = np.array([[s.ix[c] for c in t] + [COMMA] for t in J['up']])
        s.down = np.array([[s.ix[c] for c in t] + [STOP] for t in J['down']])
        s.tune, s.test = J['tune'], J['test']                 # SFT 用的对句下标；考试用的上句下标
        s.pairs = [(q[0], s.enc(q[1]), s.enc(q[2])) for q in P]   # (上句下标, 挑中的, 没挑中的)

    def enc(s, t):
        a = [s.ix[c] for c in t]
        return np.array(a + [STOP] * (L - len(a)))

    def dec(s, a):
        t = ''.join(s.voc[i] for i in a)
        return t[:t.index('。')] if '。' in t else t

    def weights(s, name):
        """乘回比例；打分的头没有的补 0。大多用 int16 存，中途的几份用 int8（字表一行一个比例）"""
        p = np.zeros(s.lay[1])
        for k, (sc, b) in s.J.get('w8', {}).get(name, {}).items():
            a, sh = s.lay[0][k]
            v = np.frombuffer(base64.b64decode(b), 'i1').astype(float)
            v = (v.reshape(sh) * np.array(sc)[:, None]).ravel() if isinstance(sc, list) else v * sc
            p[a:a + len(v)] = v
        for k, (sc, b) in s.J['w'].get(name, {}).items():
            a, sh = s.lay[0][k]
            v = np.frombuffer(base64.b64decode(b), '<i2') * sc
            p[a:a + len(v)] = v
        return p


def gold(d, A):
    """标注员心里的分"""
    out = []
    for r in A:
        t = list(r[:5])
        if r[5] != STOP or min(t) <= UNK:
            out.append(-2.0)
        else:
            out.append((1.0 if any(d.night[x] for x in t) else 0.0) - (5 - len(set(t))))
    return np.array(out)


def answer(d, W, U, r):
    """按概率一个字一个字写；r 是随机数，一轮一轮、一句一句按顺序取。返回 (下句, 每个字当时的 log π, 掩码)"""
    B = len(U)
    t, A, LP, M = U.copy(), np.full((B, L), STOP), np.zeros((B, L)), np.zeros((B, L))
    alive = np.ones(B, bool)
    for k in range(L):
        lp = logp_all(W, body(W, t)[0][:, -1:])[:, 0]
        for i in np.flatnonzero(alive):
            u, a, p = r(), 0, np.exp(lp[i])
            while a < d.V - 1 and u >= p[a]:
                u -= p[a]
                a += 1
            A[i, k], LP[i, k], M[i, k] = a, lp[i, a], 1
        alive &= A[:, k] != STOP
        t = np.concatenate([t, A[:, k:k + 1]], 1)
        if not alive.any():
            break
    return A, LP, M


# ---------- 1 有监督微调 ----------
def sft(d, p, steps=200, B=32, lr=1e-3, seed=1, log=None):
    opt, r = Adam(d.lay[1], lr), rng(seed)
    for it in range(steps):
        i = [d.tune[int(r() * len(d.tune))] for _ in range(B)]
        X = np.concatenate([d.up[i], d.down[i]], 1)
        W, g = view(p, d.lay), np.zeros(d.lay[1])
        y, c = body(W, X[:, :-1])
        lp = logp_all(W, y[:, 5:])
        t, e = X[:, 6:], np.exp(lp)
        loss = -np.take_along_axis(lp, t[..., None], 2).mean()
        np.put_along_axis(e, t[..., None], np.take_along_axis(e, t[..., None], 2) - 1, 2)
        G, dy = view(g, d.lay), np.zeros_like(y)
        dy[:, 5:] = lm_back(W, G, e / t.size, y[:, 5:])
        body_back(W, G, dy, c)
        opt.step(p, g)
        if log:
            log(it, loss)
    return p


# ---------- 2 奖励模型 ----------
def ends(A):
    return np.array([list(a).index(STOP) if STOP in a else L - 1 for a in A])


def score(d, p, U, A):
    """读完一整句（读到句号那一格）打一个分"""
    W = view(p, d.lay)
    y = body(W, np.concatenate([U, A], 1))[0]
    return (y @ W['h'] + W['hb'])[np.arange(len(U)), 6 + ends(A)]


def train_rm(d, p, n=1024, epochs=8, B=32, lr=1e-3, seed=1, log=None):
    """从 SFT 的权重开始，头从 0 开始；每一批 32 对"""
    opt, r = Adam(d.lay[1], lr), rng(seed)
    for ep in range(epochs):
        q = list(range(n))
        for i in range(n - 1, 0, -1):
            j = int(r() * (i + 1))
            q[i], q[j] = q[j], q[i]
        for s in range(0, n, B):
            b = [d.pairs[i] for i in q[s:s + B]]
            U = d.up[[x[0] for x in b] * 2]
            A = np.array([x[1] for x in b] + [x[2] for x in b])
            W, g = view(p, d.lay), np.zeros(d.lay[1])
            y, c = body(W, np.concatenate([U, A], 1))
            at = (np.arange(len(U)), 6 + ends(A))
            v = y[at] @ W['h'] + W['hb']
            m = len(b)
            x = v[:m] - v[m:]
            dv = -1 / (1 + np.exp(x)) / m              # softplus(−x) 的梯度
            dv = np.concatenate([dv, -dv])
            G, dy = view(g, d.lay), np.zeros_like(y)
            G['h'] += dv @ y[at]
            G['hb'] += dv.sum()
            dy[at] = dv[:, None] * W['h']
            body_back(W, G, dy, c)
            opt.step(p, g)
            if log:
                log(ep, np.logaddexp(0, -x).mean())
    return p


def rm_acc(d, p, lo, hi):
    """在没学过的标注对上，标注员心里分得出高低的那些，奖励模型判对了多少"""
    b = d.pairs[lo:hi]
    U, A, Z = d.up[[x[0] for x in b]], np.array([x[1] for x in b]), np.array([x[2] for x in b])
    g = gold(d, A) - gold(d, Z)
    k = np.abs(g) > .5
    return float((((score(d, p, U, A) - score(d, p, U, Z)) > 0) == (g > 0))[k].mean())


# ---------- 3 PPO ----------
class PPO:
    def __init__(s, d, sft, rm, nm, beta=.05, B=64, eps=.2, epochs=4, lr=1e-3, lam=.95, seed=1):
        s.d, s.ref, s.rm, s.beta, s.B, s.eps, s.epochs, s.lam = d, sft, rm, beta, B, eps, epochs, lam
        s.pi, s.cr = sft.copy(), rm.copy()             # 策略从 SFT 开始，Critic 从奖励模型开始
        s.o1, s.o2 = Adam(d.lay[1], lr), Adam(d.lay[1], lr)
        s.ru, s.ra = rng(seed), rng(seed + 1000)       # 挑上句一条，抽字一条
        s.mu, s.sd = nm                                # 奖励模型给 SFT 打分的平均和标准差
        s.hist = []

    def step(s, learn=True):
        d, B = s.d, s.B
        U = d.up[[d.tune[int(s.ru() * len(d.tune))] for _ in range(B)]]
        W, WR, WC = view(s.pi, d.lay), view(s.ref, d.lay), view(s.cr, d.lay)
        A, LP, M = answer(d, W, U, s.ra)
        X, n = np.concatenate([U, A], 1), M.sum()
        pick = lambda lp: np.take_along_axis(lp, A[..., None], 2)[..., 0]
        kl = (LP - pick(logp_all(WR, body(WR, X[:, :-1])[0][:, 5:]))) * M
        R = (score(d, s.rm, U, A) - s.mu) / s.sd
        r = -s.beta * kl
        r[np.arange(B), M.sum(1).astype(int) - 1] += R
        V = (body(WC, X[:, :-1])[0][:, 5:] @ WC['h'] + WC['hb']) * M
        adv, g = np.zeros((B, L)), np.zeros(B)
        for k in reversed(range(L)):
            nx = M[:, k + 1] if k + 1 < L else np.zeros(B)
            dl = r[:, k] + (V[:, k + 1] if k + 1 < L else 0) * nx - V[:, k]
            g = (dl + s.lam * nx * g) * M[:, k]
            adv[:, k] = g
        ret, m = adv + V, (adv * M).sum() / n
        a = (adv - m) / (math.sqrt((((adv - m) ** 2) * M).sum() / n) + 1e-8) * M
        s.last = dict(U=U, A=A, M=M, LP=LP, kl=kl, R=R, V=V, adv=adv, a=a)
        s.hist.append((R.mean(), gold(d, A).mean(), kl.sum(1).mean()))
        if not learn:
            return
        for _ in range(s.epochs):
            W, gp = view(s.pi, d.lay), np.zeros(d.lay[1])
            y, c = body(W, X[:, :-1])
            lp = logp_all(W, y[:, 5:])
            q = np.exp(pick(lp) - LP)
            on = np.where(a > 0, q <= 1 + s.eps, q >= 1 - s.eps) * M      # 第11层的裁剪：过线的梯度是 0
            w = -(q * a * on) / n
            dz = -np.exp(lp) * w[..., None]
            np.put_along_axis(dz, A[..., None], np.take_along_axis(dz, A[..., None], 2) + w[..., None], 2)
            G, dy = view(gp, d.lay), np.zeros_like(y)
            dy[:, 5:] = lm_back(W, G, dz, y[:, 5:])
            body_back(W, G, dy, c)
            s.o1.step(s.pi, gp)
            W, gp = view(s.cr, d.lay), np.zeros(d.lay[1])
            y, c = body(W, X[:, :-1])
            dv = (y[:, 5:] @ W['h'] + W['hb'] - ret) * M / n
            G, dy = view(gp, d.lay), np.zeros_like(y)
            G['h'] += np.tensordot(dv, y[:, 5:], 2)
            G['hb'] += dv.sum()
            dy[:, 5:] = dv[..., None] * W['h']
            body_back(W, G, dy, c)
            s.o2.step(s.cr, gp)


def norm(d, sft, rm, seed=77):
    """SFT 自己写的 800 句，奖励模型打分的平均和标准差：后面的分都减去平均、除以标准差，0 就是 SFT 的水平"""
    U = d.up[d.tune[:800]]
    v = score(d, rm, U, answer(d, view(sft, d.lay), U, rng(seed))[0])
    return float(v.mean()), float(v.std())


def exam(d, p, ref=None, seed=5):
    """考试：没用来学过的上句，每句写一次"""
    U, W = d.up[d.test], view(p, d.lay)
    A, LP, M = answer(d, W, U, rng(seed))
    T_ = [d.dec(a) for a in A]
    o = dict(gold=float(gold(d, A).mean()), five=float(np.mean([a[5] == STOP and min(a[:5]) > UNK for a in A])), night=float(np.mean([any(d.night[x] for x in a[:5]) for a in A])),
             rep=float(np.mean([len(set(t)) < len(t) for t in T_])), uniq=len(set(T_)) / len(T_), text=T_)
    if ref is not None:
        WR = view(ref, d.lay)
        lp = logp_all(WR, body(WR, np.concatenate([U, A], 1)[:, :-1])[0][:, 5:])
        o['kl'] = float(((LP - np.take_along_axis(lp, A[..., None], 2)[..., 0]) * M).sum(1).mean())
    return o


if __name__ == '__main__':
    import sys
    K, it = int(sys.argv[1]) if len(sys.argv) > 1 else 2, 60
    d = Data()
    base, s0, rm = d.weights('base'), d.weights('sft'), d.weights('rm1024')
    for name, p in (('预训练', base), ('有监督微调以后', s0)):
        e = exam(d, p, s0)
        print(f'{name}：正好五个字的 {e["five"]:.0%}，标注员打分 {e["gold"]:.2f}', '　'.join(d.dec(d.up[i][:5]) + '，' + t for i, t in zip(d.test[:4], e['text'])))
    print('奖励模型，没学过的标注对判对了 %.0f%%' % (100 * rm_acc(d, rm, 1024, len(d.pairs))))
    for beta in (0, .02, .05, .1, .2):
        E = []
        for seed in range(1, K + 1):
            P = PPO(d, s0, rm, d.J['norm']['rm1024'], beta, seed=seed)
            for _ in range(it):
                P.step()
            E.append((exam(d, P.pi, s0), np.mean([h[0] for h in P.hist[-5:]])))
        m = lambda k: sum(e[0][k] for e in E) / K
        print(f'β = {beta}，{it} 轮：奖励模型给 {sum(e[1] for e in E) / K:.2f}，标注员打分 {m("gold"):.2f}，有夜景 {m("night"):.0%}，有重复字 {m("rep"):.0%}，不重样的句子 {m("uniq"):.0%}，KL {m("kl"):.1f}', '　'.join(E[0][0]['text'][:5]), flush=True)
