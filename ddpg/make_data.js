/* 生成 ddpg-data.js：用页面里的引擎（默认设置、种子 1）学到 1,000、2,000、5,000、10,000 步，各存一份网络。
   用法：node ddpg/make_data.js（在仓库目录里跑，半分钟左右） */
const fs = require('fs'), path = require('path'), R = path.join(__dirname, '..');
const page = fs.readFileSync(path.join(R, 'branch-ddpg.html'), 'utf8'), lib = fs.readFileSync(path.join(R, 'nnviz/nnviz.js'), 'utf8');
const NV = {};
for (const n of ['rng', 'gauss']) eval(lib.match(new RegExp('^NV\\.' + n + '=.*$', 'm'))[0]);
const src = page.slice(page.indexOf('/* ---------- 两关节机械臂'), page.indexOf('/* ---------- 步骤 '));
const E = new Function('NV', src + ';return {newD,stepD,examD,useNet}')(NV);
const pack = n => { const a = Float32Array.from([].concat(...[...n.W, ...n.b].map(w => [...w]))); return Buffer.from(a.buffer).toString('base64') };
const L = E.newD({ seed: 1 }), S = {};
for (const n of [1000, 2000, 5000, 10000]) {
  while (L.n < n) E.stepD(L);
  S[n] = { A: pack(L.A), Q: pack(L.Q) };
  if (n === 2000) { S[n].At = pack(L.At); S[n].Qt = pack(L.Qt) }
  S[n].e = E.examD(E.useNet(L.A));
  console.log(n, '步，考试', S[n].e);
}
fs.writeFileSync(path.join(__dirname, 'ddpg-data.js'), '/* DDPG 页面用的几份网络，由 make_data.js 生成：默认设置、种子 1，学到 1,000、2,000、5,000、10,000 步时存下来的（float32，base64） */\nvar DDPG_DATA=' + JSON.stringify(S) + ';\n');
