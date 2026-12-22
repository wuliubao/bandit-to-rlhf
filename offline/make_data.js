/* 生成 offline-data.js：用页面里的引擎，两拨人、随机数 1 的旧记录，四种学法各存一份网络，
   外加学的过程里猜的最高分。
   用法：node offline/make_data.js（在仓库目录里跑，半分钟左右） */
const fs = require('fs'), path = require('path'), R = path.join(__dirname, '..');
const page = fs.readFileSync(path.join(R, 'branch-offline.html'), 'utf8'), lib = fs.readFileSync(path.join(R, 'nnviz/nnviz.js'), 'utf8');
const NV = {};
for (const n of ['rng', 'gauss']) eval(lib.match(new RegExp('^NV\\.' + n + '=.*$', 'm'))[0]);
const src = page.slice(page.indexOf('/* ---------- 悬空的石廊'), page.indexOf('/* ---------- 步骤 '));
const E = new Function('NV', src + ';return {records,newPool,newCopy,newQ,jobStep,runJob,choose,exam,allow,WEST,SOUTH}')(NV);
const pack = n => { const a = Float64Array.from([].concat(...[...n.W, ...n.b].map(w => [...w]))); return Buffer.from(a.buffer).toString('base64') };
const nets = {}, curves = {}, P = E.newPool(E.records(100, 1, 'ws'));
const put = (k, N, G, tau) => { nets['two/1/' + k] = pack(N); const t = w => { const c = E.exam(s => E.choose(N, G, tau, s), w); return `东塔 ${c.t}，北亭 ${c.p}，掉下去 ${c.f}，没走完 ${c.l}` }; console.log(k, '从西门：' + t(E.WEST), '；从南码头：' + t(E.SOUTH)) };
const G = E.runJob(E.newCopy(P, 1));
put('copy', G, null, 0);
const g = G.run(P.X, P.n), ok = P.D.map((_, i) => E.allow(g, i * 8, .3));
for (const [k, o] of [['dqn', {}], ['bcq0.3', { G, tau: .3 }], ['cql0.3', { alpha: .3 }]]) {
  const J = E.newQ(P, 1, o), cv = [];
  while (J.k < J.its) {
    E.jobStep(J);
    if (J.k % 100 === 0) { const q = J.N.run(P.X, P.n); let m = -Infinity; for (let i = 0; i < P.n; i++) for (let a = 0; a < 8; a++) if ((!o.tau || ok[i][a]) && q[i * 8 + a] > m) m = q[i * 8 + a]; cv.push([J.k, +m.toFixed(2)]) }
  }
  curves['two/1/' + k] = cv; put(k, J.N, G, o.tau || 0);
}
fs.writeFileSync(path.join(__dirname, 'offline-data.js'), '/* 离线强化学习页面用的几份网络和曲线，由 make_data.js 生成（网络是 float64，base64） */\nvar OFF_DATA=' + JSON.stringify({ nets, curves }) + ';\n');
