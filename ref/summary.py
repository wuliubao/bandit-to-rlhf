"""汇总层的 Python 参考实现。
一、同一条路，七种学法：第6到第11层都在同一条滑的悬崖石板路上（4 × 8，每步 −1，掉下悬崖 −100 回到起点），
    直接拿那几层的参考实现来跑，设定都是各层页面的默认值，只统一两件事：
    1. 横轴用走了多少步，不用第几局（有的学法一局几百步，有的十几步）；
    2. 考试时只走不学，20 局取平均：学 Q 的只挑最大的，学概率的照概率抽，最多走 200 步。
    走满 1000、2000、… 步的那一局结束时各考一次。
二、选型：choose() 按几个问题挑一种学法，是经验之谈，不是定理。"""
from layer0 import rng
from layer6 import Lin, Table, START, env_step, feats, argmax
from layer7 import DQN, forward, norm
from layer8 import Reinforce, softmax, draw
from layer9 import ActorCritic
from layer10 import TRPO, probs
from layer11 import PPO

KINDS = {'tab': '查表的 Q-learning（第5层）', 'lin': '线性近似的 Q-learning（第6层）', 'dqn': 'DQN（第7层）', 'rf': 'REINFORCE（第8层）',
         'ac': 'Actor-Critic（第9层）', 'trpo': 'TRPO（第10层）', 'ppo': 'PPO（第11层）'}
MAKE = {'tab': lambda k: Table(1, seed=k), 'lin': lambda k: Lin(seed=k), 'dqn': lambda k: DQN(seed=k), 'rf': lambda k: Reinforce(seed=k),
        'ac': lambda k: ActorCritic(seed=k), 'trpo': lambda k: TRPO(seed=k), 'ppo': lambda k: PPO(seed=k)}


def act(kind, L, s, r):
    """考试时怎么走"""
    if kind == 'tab':
        return argmax(L.Q[L.cell(s)])
    if kind == 'lin':
        return argmax(L.q(feats(s, L.sig)))
    if kind == 'dqn':
        return argmax(forward(L.P, norm(s))[1])
    f = feats(s, .6)
    if kind in ('rf', 'ac'):
        return draw(softmax([sum(w * x for w, x in zip(row, f)) for row in L.W]), r())
    return draw(probs(L.W, f), r())


def walk(kind, L, seed, tmax=200):
    rE, rA, s, G = rng(seed), rng(seed + 500), START, 0.0
    for _ in range(tmax):
        s, rew, done, fell, land = env_step(s, act(kind, L, s, rA), rE)
        G += rew
        if done:
            break
    return G


def test(kind, L):
    return sum(walk(kind, L, k) for k in range(1, 21)) / 20


def race(kind, seed, steps=30000, every=1000):
    """返回 (每局回报, 每局结束时一共走了多少步, 每 1000 步一次的考试成绩)"""
    L, cum, ex, n = MAKE[kind](seed), [], [], 0
    while n < steps:
        L.episode()
        G, F = L.returns[-1], L.falls[-1]
        n += int(round(-G - 100 * F)) + F              # 没掉的步每步 −1，掉的那步 −100
        cum.append(n)
        if n >= every * (len(ex) + 1):
            g = test(kind, L)
            while n >= every * (len(ex) + 1):
                ex.append(g)
    return L.returns, cum, ex


def choose(one_shot=False, know_rules=False, small=False, can_try=True, demos=False, reward='env', per_answer=False, continuous=False, costly=False):
    """按几个问题挑一种学法"""
    if one_shot:                                       # 选完马上就有结果，下一次从头来
        return '第0、1层：多臂老虎机'
    if know_rules:                                     # 走一步会怎样，算得出来
        return '第3层：动态规划' if small else '支线：MCTS'
    if not can_try:                                    # 不许拿真的去试错
        return '支线：模仿学习' if demos else '支线：离线强化学习'
    if reward == 'people':                             # 好不好只有人说得准
        return '第12层：RLHF' if per_answer else '第13层：DPO'
    if reward == 'checker':                            # 对错能自动检查，一道题能答很多遍
        return '第13层：GRPO'
    if continuous:                                     # 动作是一串实数，比如关节的力矩
        return '支线：DDPG' if costly else '第11层：PPO'
    if small:                                          # 局面数得过来
        return '第5层：Q 表'
    return '第7层：DQN' if costly else '第11层：PPO'      # 试一次很贵，旧数据要反复用


if __name__ == '__main__':
    import sys
    K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for kind, name in KINDS.items():
        E = [race(kind, s)[2] for s in range(1, K + 1)]
        print(f'{name}：' + '，'.join(f'{t} 千步 {sum(e[t - 1] for e in E) / K:.0f}' for t in (1, 2, 3, 5, 10, 20, 30)), flush=True)
