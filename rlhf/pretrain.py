"""第12层的小模型从哪来：全唐诗 → 字表、对句、预训练（PyTorch，CPU 上七八分钟）。
  git clone --depth 1 https://github.com/chinese-poetry/chinese-poetry
  pip install torch opencc-python-reimplemented
  python pretrain.py chinese-poetry/全唐诗        # 写出 base.json，再跑 make_data.py
诗文是公有领域的，数据来自 chinese-poetry 仓库（MIT 许可），繁体转成了简体。"""
import collections, glob, json, math, random, re, sys
import torch
from opencc import OpenCC
from torch.nn import functional as F

D, H, FF, NB, T, N = 32, 2, 64, 2, 16, 400
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
cc, poems, couplets = OpenCC('t2s'), [], []
for f in sorted(glob.glob(sys.argv[1] + '/poet.tang.*.json')):
    for p in json.load(open(f)):
        raw = cc.convert(''.join(p['paragraphs']))
        t = re.sub(r'[：、]', '，', re.sub(r'[！？；]', '。', raw))
        if re.fullmatch(r'[\u4e00-\u9fff，。]+', t) and len(t) >= 20:
            poems.append(t)
        if not re.search(r'[□{}（）()\[\]〖〗《》/a-zA-Z0-9]', raw):
            couplets += re.findall(r'(?:^|(?<=[。！？；]))([\u4e00-\u9fff]{5})，([\u4e00-\u9fff]{5})(?=[。！？；])', raw)
cnt = collections.Counter(c for t in poems for c in t if c not in '，。')
voc = ['，', '。', '▢'] + [c for c, _ in cnt.most_common(N)]           # ▢ 是字表以外的字，只读不写
ix, V = {c: i for i, c in enumerate(voc)}, N + 3
print('诗', len(poems), '五言对句', len(couplets), '字表能盖住', round(sum(cnt[c] for c in voc[3:]) / sum(cnt.values()), 3))

random.Random(1).shuffle(poems)
S = torch.tensor([ix.get(c, 2) for t in poems for c in t])
torch.manual_seed(0)
p = {'E': torch.randn(V, D) * .3, 'P': torch.randn(T, D) * .1}
for b in range(NB):
    p.update({k + str(b): torch.randn(D, D) / math.sqrt(D) for k in ('Wq', 'Wk', 'Wv', 'Wo')})
    p.update({f'W1{b}': torch.randn(D, FF) / math.sqrt(D), f'b1{b}': torch.zeros(FF), f'W2{b}': torch.randn(FF, D) / math.sqrt(FF) / 2, f'b2{b}': torch.zeros(D)})
p['bu'] = torch.zeros(V)
p = {k: v.requires_grad_() for k, v in p.items()}


def logits(t):
    ln = lambda x: F.layer_norm(x, (D,), eps=1e-5)
    B, n = t.shape
    x = p['E'][t] + p['P'][:n]
    for b in range(NB):
        h = ln(x)
        q, k, v = [(h @ p[w + str(b)]).view(B, n, H, D // H).transpose(1, 2) for w in ('Wq', 'Wk', 'Wv')]
        x = x + F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, n, D) @ p[f'Wo{b}']
        x = x + F.relu(ln(x) @ p[f'W1{b}'] + p[f'b1{b}']) @ p[f'W2{b}'] + p[f'b2{b}']
    return ln(x) @ p['E'].T + p['bu']


opt = torch.optim.AdamW(p.values(), lr=3e-3, weight_decay=.01)
for it in range(STEPS):
    for g in opt.param_groups:
        g['lr'] = 4e-3 * min(1, (it + 1) / 300) * (.03 + .97 * .5 * (1 + math.cos(math.pi * it / STEPS)))
    i = torch.randint(0, len(S) - T - 201000, (256,))
    x = S[i[:, None] + torch.arange(T + 1)]
    y = torch.where(x[:, 1:] == 2, -100, x[:, 1:])
    loss = F.cross_entropy(logits(x[:, :-1]).reshape(-1, V), y.reshape(-1), ignore_index=-100)
    opt.zero_grad(); loss.backward(); opt.step()
    if it % 1000 == 999:
        print(it + 1, round(loss.item(), 3), flush=True)
json.dump(dict(vocab=voc, couplets=list(dict.fromkeys(couplets)), w={k: v.detach().flatten().tolist() for k, v in p.items()}), open('base.json', 'w'), ensure_ascii=False)
