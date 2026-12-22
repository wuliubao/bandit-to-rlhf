"""第13层页面代码面板用的底子（PyTorch）：第12层那一份，再加上只数到句号的 log π 和标注员的规矩。
页面里那两段代码接在 from layer13_torch import * 后面就能跑。"""
from layer12_torch import *
import layer12 as base


def logs(m, X):
    """下句一整句的 log π：写到句号为止，后面补的不算"""
    e = (X[:, 6:] == STOP).float()
    return (logp(m, X) * ((e.cumsum(1) - e) == 0)).sum(1)


def rule(X):
    """标注员的规矩：有夜景的字 +1，每重复一个字 −1，格式不对 −2"""
    return torch.tensor(base.gold(d, X[:, 6:].numpy()), dtype=torch.float32)
