"""由 rlhf-data.js 生成 layer13-data.js：第13层用的几份中途的策略（存成 int8），都是种子 1。
DPO（β = 0.2，1,024 对）学到 16、32、64、128、512 步；GRPO（β = 0.1，一组 8 句，奖励模型打分）和按规矩打分的 GRPO（β = 0）各 60 轮。一分钟左右。"""
import base64, json, pathlib, sys
import numpy as np
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parent / 'ref'))
import layer13 as R

d = R.Data()
s0, W = d.weights('sft'), {}


def q8(p):
    o = {}
    for k, (a, sh) in d.lay[0].items():
        if k in ('h', 'hb'):
            continue
        v = p[a:a + int(np.prod(sh))].reshape(sh)
        s = np.abs(v).max(1) / 127 + 1e-12 if k in ('E', 'P') else np.array(float(np.abs(v).max()) / 127 or 1.)   # 字表一行一个比例
        b = np.round(v / (s[:, None] if s.ndim else s)).astype('i1').tobytes()
        o[k] = [[float('%.4g' % x) for x in s] if s.ndim else float(s), base64.b64encode(b).decode()]
    return o


P = R.DPO(d, s0, .2, 1024, seed=1)
while len(P.hist) < 512:
    P.step()
    if len(P.hist) in (16, 32, 64, 128, 512):
        W[f'dp{len(P.hist)}'] = q8(P.pi)
for name, rm, beta in (('gr60', 'rm1024', .1), ('gk60', None, 0.)):
    P = R.GRPO(d, s0, d.weights(rm) if rm else None, d.J['norm'].get(rm), beta, 8, seed=1)
    for _ in range(60):
        P.step()
    W[name] = q8(P.pi)
out = HERE / 'layer13-data.js'
out.write_text('Object.assign(window.RLHF.w8,' + json.dumps(W, separators=(',', ':')) + ');\n')
print('写好了', out, out.stat().st_size // 1024, 'KB')
