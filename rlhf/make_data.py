"""由 base.json（pretrain.py 写出来的）生成 rlhf-data.js：有监督微调、标注对、两个奖励模型、几份中途的策略。
用的就是 ref/layer12.py 里的函数，几分钟跑完。权重存成 int16，中途的几份存成 int8。"""
import base64, json, pathlib, random, sys
import numpy as np
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / 'ref'))
import layer12 as R

OUT, B = HERE / 'rlhf-data.js', json.load(open('base.json'))
voc = B['vocab']
lay, ok = R.layout(len(voc)), set(voc[3:])
K = [(a, b) for a, b in B['couplets'] if set(a + b) <= ok and a != b]
random.Random(3).shuffle(K)
K = K[:2600]
enc = lambda v, t: base64.b64encode(np.round(v).astype(t).tobytes()).decode()


def q16(p, head=False):
    o = {}
    for k, (a, sh) in lay[0].items():
        if head or k not in ('h', 'hb'):
            v = p[a:a + int(np.prod(sh))]
            s = float(np.abs(v).max()) / 32767 or 1.
            o[k] = [s, enc(v / s, '<i2')]
    return o


def q8(p, head=False):
    o = {}
    for k, (a, sh) in lay[0].items():
        if head or k not in ('h', 'hb'):
            v = p[a:a + int(np.prod(sh))].reshape(sh)
            if k in ('E', 'P'):             # 一行一个比例
                s = np.abs(v).max(1) / 127 + 1e-12
                o[k] = [[float('%.4g' % x) for x in s], enc(v / s[:, None], 'i1')]
            else:
                s = float(np.abs(v).max()) / 127 or 1.
                o[k] = [s, enc(v / s, 'i1')]
    return o


p = np.zeros(lay[1])
for k, v in B['w'].items():
    p[lay[0][k][0]:lay[0][k][0] + len(v)] = v
J = dict(vocab=''.join(voc), up=[a for a, b in K], down=[b for a, b in K], tune=list(range(2400)), test=list(range(2400, 2600)), pairs=[], norm={}, w=dict(base=q16(p)), w8={})


def save():
    OUT.write_text('window.RLHF=' + json.dumps(J, ensure_ascii=False, separators=(',', ':')) + ';\n')
    return R.Data(OUT)


d = save()
J['w']['sft'] = q16(R.sft(d, d.weights('base'), 200))
d = save()
s0, W, n = d.weights('sft'), R.view(d.weights('sft'), lay), 1536
r, ra = R.rng(11), R.rng(12)
up = [d.tune[int(r() * 2400)] for _ in range(n)]                        # 标注对：同一个上句写两句，标注员挑
X, Y = [np.concatenate([R.answer(d, W, d.up[up[i:i + 128]], ra)[0] for i in range(0, n, 128)]) for _ in range(2)]
for i, (g, h) in enumerate(zip(R.gold(d, X), R.gold(d, Y))):
    a, b = (X[i], Y[i]) if r() < 1 / (1 + np.exp(-3 * (g - h))) else (Y[i], X[i])
    J['pairs'].append([up[i], d.dec(a), d.dec(b)])
d = save()
for m in (256, 1024):
    J['w'][f'rm{m}'] = q16(R.train_rm(d, s0.copy(), m), True)
    d = save()
    J['norm'][f'rm{m}'] = [round(v, 6) for v in R.norm(d, s0, d.weights(f'rm{m}'))]
    d = save()
    print('奖励模型', m, '没学过的标注对判对', R.rm_acc(d, d.weights(f'rm{m}'), 1024, n))
for beta, name in ((.1, 'pi'), (0., 'pin')):
    P = R.PPO(d, s0, d.weights('rm1024'), J['norm']['rm1024'], beta, seed=1)
    for i in range(1, 61):
        P.step()
        if i == 20 and beta:
            J['w8']['pi20'], J['w8']['cr20'] = q8(P.pi), q8(P.cr, True)
    J['w8'][name + '60'] = q8(P.pi)
save()
print('写好了', OUT, OUT.stat().st_size // 1024, 'KB')
