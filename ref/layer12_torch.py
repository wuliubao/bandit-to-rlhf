"""第12层页面代码面板用的底子（PyTorch）：小 Transformer、写句子、打分、数据。
页面里那三段代码接在 from layer12_torch import * 后面就能跑。"""
import json, math, pathlib
import torch
from torch.nn import functional as F
from layer12 import Data, L, STOP, UNK, NB, D, H, DK, T, layout

d = Data()
up, down = torch.tensor(d.up), torch.tensor(d.down)                       # 2,600 副对句；前 2,400 副用来学
good = torch.tensor([[*d.up[u], *a] for u, a, b in d.pairs])              # 标注员挑中的：上句 + 下句，后面补句号
bad = torch.tensor([[*d.up[u], *b] for u, a, b in d.pairs])               # 没挑中的
mu, sd = d.J['norm']['rm1024']


class Net(torch.nn.Module):
    def __init__(s, name):
        super().__init__()
        p = d.weights(name)
        for k, (a, sh) in d.lay[0].items():
            s.register_parameter(k, torch.nn.Parameter(torch.tensor(p[a:a + math.prod(sh)].reshape(sh), dtype=torch.float32)))

    def forward(s, t):
        """每个位置 32 个数"""
        ln = lambda x: F.layer_norm(x, (D,), eps=1e-5)
        B, n = t.shape
        x = s.E[t] + s.P[:n]
        for b in range(NB):
            w = lambda k: getattr(s, k + str(b))
            h = ln(x)
            q, k, v = [(h @ w(i)).view(B, n, H, DK).transpose(1, 2) for i in ('Wq', 'Wk', 'Wv')]
            x = x + F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, n, D) @ w('Wo')
            x = x + F.relu(ln(x) @ w('W1') + w('b1')) @ w('W2') + w('b2')
        return ln(x)

    def value(s, X):
        """下句每个字之前的那个位置，各打一个分（Critic 用）"""
        return s(X[:, :-1])[:, 5:] @ s.h + s.hb[0]

    def score(s, X):
        """读完一整句打一个分（奖励模型用）"""
        end = (X[:, 6:] == STOP).float().argmax(1) + 6
        return (s(X)[range(len(X)), end] @ s.h + s.hb[0])


def logits(m, X):
    z = (m(X) @ m.E.T + m.bu).clone()
    z[..., UNK] = -1e9                                                    # ▢ 不许写
    return z


def logp(m, X):
    """下句每个字的 log π"""
    return logits(m, X[:, :-1])[:, 5:].log_softmax(-1).gather(2, X[:, 6:, None])[..., 0]


@torch.no_grad()
def write(m, U):
    """一个字一个字写，写到句号就停；返回 (上句 + 下句, 掩码, 当时的 log π)"""
    X, M, on = U, [], torch.ones(len(U))
    for _ in range(L):
        a = torch.multinomial(logits(m, X)[:, -1].softmax(-1), 1)[:, 0]
        a[on == 0] = STOP
        M.append(on)
        on = on * (a != STOP)
        X = torch.cat([X, a[:, None]], 1)
    return X, torch.stack(M, 1), logp(m, X)


def show(m, U):
    return ['，'.join([d.dec(x[:5]), d.dec(x[6:])]) for x in write(m, U)[0].tolist()]
