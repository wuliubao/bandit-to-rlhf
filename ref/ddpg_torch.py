"""支线 DDPG 页面代码面板里的那一段 PyTorch，原样放在这里，最后考一次试（1 万步，半分钟左右，需要 PyTorch）。
随机数和初始化用的是 PyTorch 自己的，分数和页面、和 ddpg.py 不会一样，走势是一样的。"""
import copy, random, torch, torch.nn as nn, torch.nn.functional as F
from torch.optim import Adam
from ddpg import new_arm, look, move, rng
def mlp(i, o, *end):
    return nn.Sequential(nn.Linear(i, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                         nn.Linear(64, o), *end)
mu, Q = mlp(6, 2, nn.Tanh()), mlp(6 + 2, 1)
mu_, Q_ = copy.deepcopy(mu), copy.deepcopy(Q)
oa, oc = Adam(mu.parameters(), 1e-3), Adam(Q.parameters(), 2e-3)
pool, rnd, T = [], rng(1), lambda v: torch.tensor(v, dtype=torch.float32)
s = new_arm(rnd)
for n in range(10000):
    x = T(look(s))
    a = mu(x).detach() + 0.2 * torch.randn(2)
    a = a.clamp(-1, 1) if n >= 500 else 2 * torch.rand(2) - 1
    s, r = move(s, a.numpy())
    pool.append((x, a, T([r]), T(look(s))))
    if n % 50 == 49: s = new_arm(rnd)
    if n < 500: continue
    X, A, R, X2 = map(torch.stack, zip(*random.choices(pool, k=32)))
    with torch.no_grad():
        y = R + 0.9 * Q_(torch.cat([X2, mu_(X2)], 1))
    loss = F.mse_loss(Q(torch.cat([X, A], 1)), y)
    oc.zero_grad(); loss.backward(); oc.step()
    up = -Q(torch.cat([X, mu(X)], 1)).mean()
    oa.zero_grad(); up.backward(); oa.step()
    for old, new in ((mu_, mu), (Q_, Q)):
        for p, q in zip(old.parameters(), new.parameters()):
            p.data.lerp_(q.data, 0.01)
from ddpg import exam
print('1 万步，考试 %.1f 分，停稳的 %d / 20' % (lambda e: (e[0], round(e[1] * 20)))(exam(lambda s: mu(T(look(s))).detach().numpy())))
