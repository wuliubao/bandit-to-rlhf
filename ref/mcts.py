"""支线 MCTS：有模型就往前搜（选择、扩展、模拟、回溯）。

两盘棋：井字棋小，后面所有走法能走完，有标准答案，拿来看搜得对不对；
四子棋（7 列 6 行，棋子往下落，四颗连成一线赢）局面有四万多亿个，走不完，只能搜。

约定：1 号先画的那一方叫蓝方，2 号叫橙方；赢 1 分，和 0.5 分，输 0 分。
页面里的 JavaScript 和这里用同一个随机数生成器，同一个种子每一次模拟都一样。

    python mcts.py        # 半分钟左右
"""
import math

RAYS = [(1, 0), (0, 1), (1, 1), (1, -1)]


def rng(seed):
    """mulberry32，和页面里的 NV.rng 逐位一致"""
    s = seed & 0xffffffff

    def f():
        nonlocal s
        s = (s + 0x6D2B79F5) & 0xffffffff
        t = ((s ^ s >> 15) * (1 | s)) & 0xffffffff
        t = (t + ((t ^ t >> 7) * (61 | t) & 0xffffffff) & 0xffffffff) ^ t
        return ((t ^ t >> 14) & 0xffffffff) / 4294967296
    return f


# ---------- 两盘棋：只要会“能走哪、走了会怎样、谁赢了”，就能搜 ----------
class Board:
    """W 列 H 行，K 子连成一线算赢。drop=True 时棋子往下落，走法就是第几列。"""

    def __init__(self, W=3, H=3, K=3, drop=False, cells=None, turn=1):
        self.W, self.H, self.K, self.drop = W, H, K, drop
        self.b = [int(c) for c in cells] if cells else [0] * (W * H)
        self.turn, self.over = turn, 0          # over：0 没下完，1、2 谁赢了，3 和棋

    def copy(self):
        c = Board.__new__(Board)
        c.__dict__.update(self.__dict__)
        c.b = self.b[:]
        return c

    def legal(self):
        if self.drop:
            top = (self.H - 1) * self.W
            return [c for c in range(self.W) if not self.b[top + c]]
        return [i for i, v in enumerate(self.b) if not v]

    def play(self, m):
        W, H, b, p = self.W, self.H, self.b, self.turn
        i = next(r * W + m for r in range(H) if not b[r * W + m]) if self.drop else m
        b[i], (r, c) = p, divmod(i, W)
        for dx, dy in RAYS:
            k = 1
            for s in (1, -1):
                x, y = c + s * dx, r + s * dy
                while 0 <= x < W and 0 <= y < H and b[y * W + x] == p:
                    k, x, y = k + 1, x + s * dx, y + s * dy
            if k >= self.K:
                self.over = p
        if not self.over and 0 not in b:
            self.over = 3
        self.turn = 3 - p


def tictactoe(cells='000000000', turn=1):
    return Board(3, 3, 3, False, cells, turn)


def connect4():
    return Board(7, 6, 4, True)


def score(over, who):
    return .5 if over == 3 else float(over == who)


# ---------- MCTS ----------
class Node:
    """树上的一个点：走 move 到了这里。n 次模拟路过，走这一步的那一方（who）一共得 w 分。"""

    def __init__(self, board, move=-1, up=None):
        self.move, self.up, self.who = move, up, 3 - board.turn
        self.left = [] if board.over else board.legal()     # 还没试过的走法
        self.kids, self.n, self.w = [], 0, 0.


def ucb(k, c):
    return k.w / k.n + c * math.sqrt(math.log(k.up.n) / k.n)


def simulate(root, board, c, rnd):
    v, b = root, board.copy()
    while not v.left and v.kids:                            # 1 选择：平均分 + 没把握的加分
        v = max(v.kids, key=lambda k: ucb(k, c))
        b.play(v.move)
    if v.left:                                              # 2 扩展：长出一个新的点
        m = v.left.pop(int(rnd() * len(v.left)))
        b.play(m)
        v.kids.append(Node(b, m, v))
        v = v.kids[-1]
    while not b.over:                                       # 3 模拟：两边都乱走，走到底
        ms = b.legal()
        b.play(ms[int(rnd() * len(ms))])
    while v:                                                # 4 回溯：一路传回去，各记各的分
        v.n, v.w, v = v.n + 1, v.w + score(b.over, v.who), v.up


def mcts(board, sims=1000, c=2 ** .5, seed=1):
    rnd = seed if callable(seed) else rng(seed)
    root = Node(board)
    for _ in range(sims):
        simulate(root, board, c, rnd)
    return root


def best(root):
    """最后走次数最多的那一步，不是平均分最高的那一步"""
    return max(root.kids, key=lambda k: (k.n, -k.move)).move


# ---------- 对照：不带树，每一步轮流乱走到底 ----------
def flat(board, sims=1000, seed=1):
    rnd = seed if callable(seed) else rng(seed)
    ms = board.legal()
    n, w = [0] * len(ms), [0.] * len(ms)
    for t in range(sims):
        i, b = t % len(ms), board.copy()
        b.play(ms[i])
        while not b.over:
            q = b.legal()
            b.play(q[int(rnd() * len(q))])
        n[i], w[i] = n[i] + 1, w[i] + score(b.over, board.turn)
    q = [w[i] / n[i] if n[i] else 0. for i in range(len(ms))]
    return ms[q.index(max(q))], dict(zip(ms, q))


# ---------- 标准答案：把后面所有走法走完（第3层的办法），井字棋才做得到 ----------
def exact(b, memo={}):
    if b.over:
        return score(b.over, b.turn)
    k = tuple(b.b), b.turn
    if k not in memo:
        vs = []
        for m in b.legal():
            c = b.copy()
            c.play(m)
            vs.append(1 - exact(c))
        memo[k] = max(vs)
    return memo[k]


# ---------- 四子棋：两种下法对打 ----------
def match(A, B, games=20):
    """A 和 B 是函数 (board, rnd) → 走哪一列，轮流先走。返回 A 的得分率"""
    s = 0
    for g in range(games):
        rnd, b, me = rng(1000 + g), connect4(), 2 if g % 2 else 1
        while not b.over:
            b.play((A if b.turn == me else B)(b, rnd))
        s += score(b.over, me)
    return s / games


POS = {'守和': '201000020', '一步定胜负': '021200000', '藏得深': '020102000'}    # 都轮到蓝方（1）走

if __name__ == '__main__':
    NAME = ['左上', '上中', '右上', '左中', '中心', '右中', '左下', '下中', '右下']
    for name, cells in POS.items():
        b = tictactoe(cells)
        ans = {}
        for m in b.legal():
            c = b.copy()
            c.play(m)
            ans[m] = 1 - exact(c)
        good = {m for m, v in ans.items() if v == max(ans.values())}
        print(f'{name} {cells}  标准答案：' + '，'.join(f'{NAME[m]} {["输", "和", "赢"][int(v * 2)]}' for m, v in ans.items()))
        for sims in (100, 500, 2000):
            a = sum(best(mcts(b, sims, seed=s)) in good for s in range(1, 21))
            z = sum(best(mcts(b, sims, 0, s)) in good for s in range(1, 21))
            f = sum(flat(b, sims, s)[0] in good for s in range(1, 21))
            print(f'  {sims:5d} 次模拟，20 次里选对：带树 {a:2d}，c = 0 {z:2d}，不带树 {f:2d}')
    P = lambda n, c=2 ** .5: lambda b, r: best(mcts(b, n, c, r))
    F = lambda n: lambda b, r: flat(b, n, r)[0]
    R = lambda b, r: b.legal()[int(r() * len(b.legal()))]
    print('四子棋，各 20 局的得分率（局数少，只看个大概；页面上的数是各 200 局）')
    for name, x, y in (('100 次 对 乱走', P(100), R), ('300 次 对 100 次', P(300), P(100)), ('300 次带树 对 300 次不带树', P(300), F(300))):
        print(f'  {name}：{match(x, y):.0%}')
