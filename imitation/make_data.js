/* 生成 imitation-data.js：用页面里的引擎，随机数 1 的几个学生各存一份网络
   （照抄一圈、DAgger 四轮、照抄十圈、示范时推一把）。
   用法：node imitation/make_data.js（在仓库目录里跑，不到一分钟） */
const fs = require('fs'), path = require('path'), R = path.join(__dirname, '..');
const page = fs.readFileSync(path.join(R, 'branch-imitation.html'), 'utf8'), lib = fs.readFileSync(path.join(R, 'nnviz/nnviz.js'), 'utf8');
const NV = {};
for (const n of ['rng', 'gauss']) eval(lib.match(new RegExp('^NV\\.' + n + '=.*$', 'm'))[0]);
const src = page.slice(page.indexOf('/* ---------- 悬空的弯路'), page.indexOf('/* ---------- 步骤 '));
const E = new Function('NV', src + ';return {lesson,fit,sitIn,examR,LAP}')(NV);
const pack = n => { const a = Float64Array.from([].concat(...[...n.W, ...n.b].map(w => [...w]))); return Buffer.from(a.buffer).toString('base64') };
const S = {}, put = (k, N) => { S[k] = pack(N); console.log(k, '24 个起点跑完', E.examR(N)[0]) };
const D = E.lesson(E.LAP, 1), r = NV.rng(901);
let N = E.fit(D, 1);
put('bc1', N);
for (let k = 1; k <= 4; k++) { E.sitIn(N, r, D); N = E.fit(D, 10 + k); put('dag' + k, N) }
put('bc10', E.fit(E.lesson(E.LAP * 10, 1), 1));
put('push1', E.fit(E.lesson(E.LAP, 1, .3), 1));
fs.writeFileSync(path.join(__dirname, 'imitation-data.js'), '/* 模仿学习页面用的几份网络，由 make_data.js 生成（float64，base64） */\nvar IMIT_DATA=' + JSON.stringify(S) + ';\n');
