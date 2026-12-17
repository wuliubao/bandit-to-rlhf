/* mvworld.js v2.0 — 纪念碑谷造型的 three.js 环境组件：悬浮石岛、石板网格、石柱、台阶、道具、小球智能体
 * 两种用法：
 *  1. 单独用：MV.stage(el) 自带正交等距相机、标签、悬停提示、飞行粒子、分步控制和两套主题，不需要别的库。
 *  2. 和 nnviz 混用：部件直接画在 NV.stage 上（只用到舞台的 add / group / show / onFrame / box），
 *     用 NV.links 把石柱接到方块墙。深色主题 dusk 的数值配色和 nnviz 完全一样。
 * 依赖：three.js r128（必需）；examples/js/controls/OrbitControls.js（可选，没有时用自带的拖动旋转）；nnviz.js（只有混用时才要）。
 *
 *   MV.theme('pastel');                                             // 主题：pastel 纪念碑谷粉彩 | dusk 深色（和 nnviz 一致）
 *   const S = MV.stage(document.querySelector('#stage'));          // 舞台：正交等距相机，默认 iso 视角
 *   const G = MV.grid(S, {group:'grid', rows:4, cols:5});           // 石板网格世界，G.pos(r,c) 是格子顶面中心
 *   const F = MV.field(S, {group:'V', grid:G, scale:10}); F.set(V); // 每格一根石柱：高度看 |值|，颜色看正负
 *   const A = MV.agent(S, {group:'agent', at:G.pos(3,0)});          // 小球：A.hop(p) / A.path([p, ...])
 *   MV.box(S, 'grid', [G]); S.fly(S.fit(['grid']));                // 注册取景外框，镜头飞过去
 *   S.show('grid'); S.show('V', true, .5);                          // 分组出场（delay < 0 立即出现、不放动画）
 */
(function(root){
'use strict';
if(!root.THREE)throw new Error('mvworld.js 需要先加载 three.js（r128）');
const MV={version:'2.0.0'};
const ease=k=>k<=0?0:k>=1?1:1-(1-k)**3;
const V3=p=>p&&p.isVector3?p.clone():new THREE.Vector3(...(p||[0,0,0]));

/* ---------- 小工具（和 nnviz 的同名函数一样） ---------- */
MV.RM=typeof matchMedia!=='undefined'&&matchMedia('(prefers-reduced-motion: reduce)').matches;
MV.clock=()=>performance.now()/1000;
MV.rng=s=>()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
MV.gauss=r=>{let u=0;while(!u)u=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*r())};
MV.esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
MV.fmt=(v,d=2)=>{if(!isFinite(v))return '∞';const a=Math.abs(v),s=a>=1e5?a.toExponential(1):a.toFixed(d);return(v<0&&+s!==0?'−':'')+s};

/* ---------- 主题 ---------- */
// stone：石头配色，只做造型；val：表达数值的颜色（zero 接近 0、pos 正、neg 负、posC/negC 最大处、ice 只有大小的量、
// magBase 大小为 0 时、acc 智能体和当前、fwd/cP/cN 粒子、res 更新）；css：舞台背景和标签；light：灯光
MV.themes={
  dusk:{name:'dusk',dark:true,
    stone:{top:0x5B6680,top2:0x515C75,body:0x36415A,foot:0x232C40,step:0x48536B,prop:0x9AA8BC,dark:0x0E1729,stick:0x64748B,knob:0xF0F9FF},
    val:{zero:0x0E1729,pos:0x38BDF8,neg:0xF97316,posC:0xE0F2FE,negC:0xFFEDD5,ice:0xF0F9FF,magBase:0x000000,acc:0x00F2A9,fwd:0x7DD3FC,cP:0x3B9ED8,cN:0xE69156,res:0x34D399,line:0x1E293B},
    css:{bg:'stars',base:'#060A14',ink:'#E2E8F0',mute:'#94A3B8',halo:'rgba(6,10,20,.92)',tip:'rgba(15,23,42,.94)',line:'#1E293B',acc:'#00F2A9'},
    light:{sky:0xdbeafe,ground:0x1e293b,hemi:.6,dir:.5,pos:[3,8,8]}},
  // 强化学习 3D 实验台那套：粉彩石头、渐变天空；数值用青绿（正）和玫瑰红（负），越大越深
  pastel:{name:'pastel',dark:false,
    stone:{top:0xF1E4D8,top2:0xEADBCD,body:0xD9C3B5,foot:0xB9A1A0,step:0xE6D2C4,prop:0xFFFAF6,dark:0x3B3350,stick:0xB9A1A0,knob:0xF0A35C},
    val:{zero:0xEDE2DA,pos:0x4E9F98,neg:0xD8707C,posC:0x2C6E69,negC:0xA8414F,ice:0x7E6BD0,magBase:0xEDE2DA,acc:0xF0A35C,fwd:0x8F84D6,cP:0x5EA6A1,cN:0xE38A7A,res:0x6FBF9F,line:0xE6D6D0},
    css:{bg:'linear-gradient(170deg,#FBE0D0 0%,#CFC7EA 100%)',base:'#F7EBE4',ink:'#3B3350',mute:'#7A7090',halo:'rgba(255,250,246,.92)',tip:'rgba(255,250,246,.96)',line:'#E6D6D0',acc:'#3E8D87'},
    light:{sky:0xfff3ea,ground:0x9a8fc4,hemi:.6,dir:.5,pos:[7,12,2.5]}}
};
MV.T=MV.themes.dusk;
MV.palettes={dusk:MV.themes.dusk.stone,pastel:MV.themes.pastel.stone};   // v1 的写法，保留兼容
MV.palette=Object.assign({},MV.T.stone);
let MAT={},CC=null;
// 换主题：要在建舞台和部件之前调用
MV.theme=t=>{const th=typeof t==='string'?MV.themes[t]:t;if(!th)throw new Error('没有这个主题：'+t);MV.T=th;MV.palette=Object.assign({},th.stone);MAT={};CC=null;return th};
MV.setPalette=p=>{Object.assign(MV.palette,typeof p==='string'?MV.themes[p].stone:p);MAT={}};
MV.mat=key=>{const c=typeof key==='number'?key:MV.palette[key];return MAT[c]||(MAT[c]=new THREE.MeshLambertMaterial({color:c}))};
MV.colors=()=>{if(!CC){CC={};for(const k in MV.T.val)CC[k]=new THREE.Color(MV.T.val[k])}return CC};
// 有正负的数：接近 0 隐入背景，越大越鲜明，最大处偏向 posC / negC（和 NV.signColor 同一个公式）
MV.signColor=(v,scale,out)=>{
  const c=MV.colors();if(!isFinite(v))return out.copy(c.neg);
  const a=Math.max(-1,Math.min(1,v/scale)),m=Math.abs(a);
  out.copy(c.zero).lerp(a<0?c.neg:c.pos,Math.min(1,Math.pow(m,.7)*1.12));
  if(m>.64)out.lerp(a<0?c.negC:c.posC,(m-.64)/.36*.5);
  return out;
};
// 只有大小的数（概率、次数）：从 magBase 到 ice，越大越鲜明（深色主题下和 NV.magColor 一样）
MV.magColor=(v,scale,out)=>{const c=MV.colors();return out.copy(c.magBase).lerp(c.ice,.18+.82*Math.sqrt(Math.min(1,Math.abs(v)/scale)))};
// 粒子：前向按正负，upd 是更新
MV.flowColor=(w,mode)=>{const c=MV.colors();return mode==='upd'?c.res:(w>=0?c.cP:c.cN)};

/* ---------- 舞台用的样式：注入一次，颜色取主题的 CSS 变量 ---------- */
let cssDone=false;
function injectCSS(){
  if(cssDone||typeof document==='undefined')return;cssDone=true;
  const st=document.createElement('style');st.dataset.mvworld='';
  st.textContent=`.mv-stage{position:relative;overflow:hidden;background:var(--mv-base)}
.mv-stage>canvas{display:block;width:100%;height:100%;touch-action:none;cursor:grab}
.mv-stage>canvas:active{cursor:grabbing}
.mv-labels{position:absolute;inset:0;pointer-events:none;overflow:hidden}
.mv-lb{position:absolute;left:0;top:0;white-space:nowrap;font:500 13px/1.25 var(--mv-font,"Noto Sans SC","PingFang SC","Microsoft YaHei",system-ui,sans-serif);color:var(--mv-ink);text-shadow:0 0 4px var(--mv-halo),0 0 10px var(--mv-halo);will-change:transform}
.mv-lb.sm{font-size:12px;font-weight:400;color:var(--mv-mute)}
.mv-lb b{font-weight:600}.mv-lb span{color:var(--mv-mute);font-weight:400}.mv-lb.far span{display:none}
.mv-lb.ac{color:var(--mv-acc);font-weight:600}
a.mv-lb{pointer-events:auto;color:var(--mv-acc);text-decoration:none;border:1px solid currentColor;border-radius:999px;padding:2px 9px;background:var(--mv-tip)}
.mv-tip{position:absolute;left:0;top:0;z-index:3;pointer-events:none;font:12px/1.4 var(--mv-font,"Noto Sans SC",system-ui,sans-serif);color:var(--mv-ink);background:var(--mv-tip);border:1px solid var(--mv-line);border-radius:4px;padding:5px 9px;white-space:nowrap}`;
  document.head.appendChild(st);
}
MV.cssVars=el=>{const c=MV.T.css;[['base',c.base],['ink',c.ink],['mute',c.mute],['halo',c.halo],['tip',c.tip],['line',c.line],['acc',c.acc]].forEach(([k,v])=>el.style.setProperty('--mv-'+k,v))};
// 深色主题的星空：一张画好的小光点贴图当舞台背景，慢慢横移
let starURL=null;
function starBg(){
  if(starURL)return starURL;
  const cv=document.createElement('canvas');cv.width=1200;cv.height=760;const x=cv.getContext('2d'),r=MV.rng(9527);
  for(let i=0;i<900;i++){const b=(.25+r()*.5).toFixed(2),blue=r()>.38;x.fillStyle=blue?`rgba(59,158,216,${b})`:`rgba(230,145,86,${b})`;x.beginPath();x.arc(r()*1200,r()*760,.4+r()*.9,0,7);x.fill()}
  return starURL=cv.toDataURL();
}

/* ---------- 没有 OrbitControls 时的简易控制：拖动绕目标转，滚轮缩放 ---------- */
function simpleControls(cam,dom){
  const c={target:new THREE.Vector3(),hs:[]},sp=new THREE.Spherical(),off=new THREE.Vector3();let drag=null;
  const start=()=>c.hs.forEach(f=>f());
  c.addEventListener=(ev,f)=>{if(ev==='start')c.hs.push(f)};
  dom.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};dom.setPointerCapture(e.pointerId);start()});
  dom.addEventListener('pointermove',e=>{if(!drag)return;off.copy(cam.position).sub(c.target);sp.setFromVector3(off);
    sp.theta-=(e.clientX-drag.x)*.008;sp.phi=Math.min(1.5,Math.max(.12,sp.phi-(e.clientY-drag.y)*.006));
    off.setFromSpherical(sp);cam.position.copy(c.target).add(off);drag={x:e.clientX,y:e.clientY}});
  const end=()=>{drag=null};dom.addEventListener('pointerup',end);dom.addEventListener('pointercancel',end);
  dom.addEventListener('wheel',e=>{e.preventDefault();start();cam.zoom=Math.min(20,Math.max(.01,cam.zoom*(e.deltaY>0?.92:1.08)));cam.updateProjectionMatrix()},{passive:false});
  c.update=()=>cam.lookAt(c.target);
  return c;
}

/* ---------- 舞台：正交等距相机、灯光、标签层、悬停提示、粒子、分组显示 ---------- */
// o：floor（网格地面高度，不给就没有地面）、background（false 时不设舞台背景）、maxParticles（800）、particleSize（.04）
MV.stage=function(el,o={}){
  injectCSS();const T=MV.T,C=MV.colors();
  el.classList.add('mv-stage');MV.cssVars(el);
  const stars=o.background!==false&&T.css.bg==='stars';
  if(o.background!==false)el.style.background=stars?`url(${starBg()}) 0 0/1200px 760px repeat, ${T.css.base}`:T.css.bg;
  const renderer=new THREE.WebGLRenderer({antialias:true,alpha:true});renderer.setClearColor(0x000000,0);
  renderer.setPixelRatio(Math.min(root.devicePixelRatio||1,2));el.insertBefore(renderer.domElement,el.firstChild);
  const scene=new THREE.Scene(),L=T.light;
  scene.add(new THREE.HemisphereLight(L.sky,L.ground,L.hemi));const dl=new THREE.DirectionalLight(0xffffff,L.dir);dl.position.set(...L.pos);scene.add(dl);
  const cam=new THREE.OrthographicCamera(-1,1,1,-1,.1,800);cam.position.set(40,40,40);cam.zoom=.15;
  let controls;
  if(THREE.OrbitControls){controls=new THREE.OrbitControls(cam,renderer.domElement);controls.enableDamping=true;controls.dampingFactor=.09;controls.screenSpacePanning=true;controls.minZoom=.01;controls.maxZoom=20}
  else controls=simpleControls(cam,renderer.domElement);
  if(o.floor!==undefined){const g=new THREE.GridHelper(400,400);g.material.vertexColors=false;g.material.transparent=true;g.material.opacity=T.dark?.45:.3;g.material.color.copy(C.line);g.position.y=o.floor;scene.add(g)}
  const lb=document.createElement('div');lb.className='mv-labels';el.appendChild(lb);
  const tip=document.createElement('div');tip.className='mv-tip';tip.hidden=true;el.appendChild(tip);
  const cap=o.maxParticles||800;
  const pm=new THREE.InstancedMesh(new THREE.SphereGeometry(o.particleSize||.04,12,8),new THREE.MeshBasicMaterial({color:0xffffff}),cap);
  for(let i=0;i<cap;i++)pm.setColorAt(i,C.fwd);   // r128：instanceColor 按第一次 setColorAt 时的 count 分配，先填满再改 count
  pm.frustumCulled=false;pm.count=0;scene.add(pm);
  const S={isMV:true,el,wrap:el,renderer,scene,camera:cam,controls,C,tipEl:tip,
    groups:{},boxes:{},labels:[],frames:[],parts:[],tw:null,moved:false,refit:null,view:'iso',W:0,H:0,
    DIR:new THREE.Vector3(1,1,1).normalize(),ODIR:new THREE.Vector3(1,1,1).normalize()};
  const v3=new THREE.Vector3(),M4=new THREE.Matrix4(),pa=new THREE.Vector3();

  /* 分组：同一个 id 下的物体、标签一起显示和隐藏；at 是出现的时刻（和 nnviz 一样） */
  S.group=id=>S.groups[id]||(S.groups[id]={id,vis:false,at:0,objs:[],anim:[]});
  S.add=(id,...objs)=>{const g=S.group(id);objs.forEach(ob=>{ob.visible=false;scene.add(ob);g.objs.push(ob)});return g};
  S.show=(id,on=true,delay=0)=>{const g=S.group(id),now=MV.clock();if(on&&(!g.vis||delay))g.at=now+delay;if(on&&delay<0)g.at=now-9;g.vis=on;g.anim.forEach(f=>f())};
  S.visible=id=>{const g=S.groups[id];return !!g&&g.vis&&MV.clock()>=g.at};

  /* 取景：外框是三维的，按镜头方向投影后装进画面 */
  S.box=(id,b)=>{const B=b&&b.isBox3?b.clone():new THREE.Box3(new THREE.Vector3(b.x-b.w/2,b.y-b.h/2,(b.z||0)-(b.d||0)/2),new THREE.Vector3(b.x+b.w/2,b.y+b.h/2,(b.z||0)+(b.d||0)/2));S.boxes[id]=B;return B};
  S.fit=(ids,dir=S.DIR,k=1.06)=>{
    const b=new THREE.Box3();ids.forEach(id=>{if(S.boxes[id])b.union(S.boxes[id])});
    if(b.isEmpty())b.set(new THREE.Vector3(-4,-2,-2),new THREE.Vector3(4,2,2));
    const z=dir.clone().normalize(),x=new THREE.Vector3(0,1,0).cross(z).normalize(),y=z.clone().cross(x),c=b.getCenter(new THREE.Vector3());
    let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
    for(let i=0;i<8;i++){v3.set(i&1?b.max.x:b.min.x,i&2?b.max.y:b.min.y,i&4?b.max.z:b.min.z).sub(c);const px=v3.dot(x),py=v3.dot(y);x0=Math.min(x0,px);x1=Math.max(x1,px);y0=Math.min(y0,py);y1=Math.max(y1,py)}
    x0-=.5;x1+=.5;y0-=.45;y1+=.6;
    const t=c.clone().addScaledVector(x,(x0+x1)/2).addScaledVector(y,(y0+y1)/2),a=S.W&&S.H?S.W/S.H:1.6;
    return {p:t.clone().addScaledVector(z,80),t,z:1/(Math.max((y1-y0)/2,(x1-x0)/2/a,1.2)*k)};
  };
  S.fitAll=(k=1.04)=>S.fit(Object.keys(S.boxes),S.ODIR,k);
  S.fly=(f,dur=1.1)=>{S.tw={p0:cam.position.clone(),t0:controls.target.clone(),z0:cam.zoom,p1:f.p,t1:f.t,z1:f.z,s:MV.clock(),d:MV.RM?0:dur};S.moved=false};
  controls.addEventListener('start',()=>{S.tw=null;S.moved=true});

  /* 标签：HTML 投影到 3D 位置。o：group、cls（sm ac）、minPPU（每世界单位至少多少像素才显示）、title、href、when() */
  S.label=(html,pos,lo={})=>{
    const e=document.createElement(lo.href?'a':'div');e.className='mv-lb '+(lo.cls||'');e.innerHTML=html;e.hidden=true;
    if(lo.href){e.href=lo.href;if(lo.target)e.target=lo.target}
    lb.appendChild(e);
    const Lb={el:e,p:V3(pos),group:lo.group,minPPU:lo.minPPU||0,title:!!lo.title,when:lo.when||null,on:false,far:false};
    S.labels.push(Lb);return Lb;
  };
  function placeLabels(now){
    const w=S.W,h=S.H,ppu=h/2*cam.zoom;
    for(const Lb of S.labels){
      let show=true;
      if(Lb.group){const g=S.groups[Lb.group];show=!!g&&g.vis&&now>=g.at+.2}
      if(show&&Lb.when)show=Lb.when();
      if(show){v3.copy(Lb.p).project(cam);if(v3.z>1||v3.z<-1||Math.abs(v3.x)>1.15||Math.abs(v3.y)>1.15)show=false}
      if(show)show=ppu>=Lb.minPPU;
      if(show&&Lb.title){const far=ppu<60;if(far!==Lb.far){Lb.el.classList.toggle('far',far);Lb.far=far}}
      if(show!==Lb.on){Lb.el.hidden=!show;Lb.on=show}
      if(show)Lb.el.style.transform=`translate(${((v3.x+1)/2*w).toFixed(1)}px,${((1-v3.y)/2*h).toFixed(1)}px) translate(-50%,-50%)`;
    }
  }

  /* 飞行粒子：小实心球沿弧线从 a 飞到 b */
  S.spark=(a,b,so={})=>{
    if(S.parts.length>=cap||MV.RM)return;
    const d=a.distanceTo(b),m=a.clone().add(b).multiplyScalar(.5);m.y+=.3+d*.15;
    S.parts.push({a:a.clone(),b:b.clone(),m,col:so.color||C.fwd,s:MV.clock()+(so.delay||0),d:so.dur||.85+Math.random()*.35});
  };
  S.clearSparks=()=>{S.parts.length=0};
  function updParts(now){
    const Pt=S.parts;let k=0;
    for(let i=0;i<Pt.length;i++){
      const p=Pt[i],u=(now-p.s)/p.d;if(u>1)continue;Pt[k++]=p;
      if(u<0)M4.makeScale(1e-4,1e-4,1e-4);
      else{const a=1-u,s=.75+.45*Math.sin(Math.PI*u);pa.copy(p.a).multiplyScalar(a*a).addScaledVector(p.m,2*a*u).addScaledVector(p.b,u*u);M4.makeScale(s,s,s).setPosition(pa)}
      pm.setMatrixAt(k-1,M4);pm.setColorAt(k-1,p.col);
    }
    Pt.length=k;pm.count=k;pm.instanceMatrix.needsUpdate=true;pm.instanceColor.needsUpdate=true;
  }

  /* 悬停提示 */
  const ray=new THREE.Raycaster(),mp=new THREE.Vector2();let hov=null,hoverFn=null;
  S.pick=(ev,meshes)=>{const r=el.getBoundingClientRect();mp.set((ev.clientX-r.left)/r.width*2-1,-(ev.clientY-r.top)/r.height*2+1);ray.setFromCamera(mp,cam);return ray.intersectObjects(meshes.filter(m=>m.visible))[0]||null};
  S.hover=fn=>{hoverFn=fn};
  renderer.domElement.addEventListener('pointermove',e=>{if(e.pointerType==='mouse')hov=e});
  renderer.domElement.addEventListener('pointerleave',()=>{hov=null;tip.hidden=true});
  function doHover(){
    if(!hov||!hoverFn)return;const e=hov;hov=null;const r=hoverFn(e);
    if(!r){tip.hidden=true;return}
    const b=el.getBoundingClientRect();tip.innerHTML=r.html;tip.hidden=false;
    const x=Math.min(e.clientX-b.left+14,b.width-tip.offsetWidth-6),y=Math.max(6,e.clientY-b.top-tip.offsetHeight-10);
    tip.style.transform=`translate(${x}px,${y}px)`;
  }

  S.onFrame=f=>{S.frames.push(f);return f};
  function resize(){
    const w=el.clientWidth,h=el.clientHeight;if(!w||!h||(w===S.W&&h===S.H))return;
    S.W=w;S.H=h;renderer.setSize(w,h,false);const a=w/h;cam.left=-a;cam.right=a;cam.top=1;cam.bottom=-1;cam.updateProjectionMatrix();
    if(!S.moved&&S.refit)S.fly(S.refit(),0);
  }
  S.resize=resize;
  if(root.ResizeObserver)new ResizeObserver(resize).observe(el);

  let last=MV.clock();
  function frame(){
    requestAnimationFrame(frame);
    const now=MV.clock(),dt=Math.min(.1,now-last);last=now;
    resize();
    for(const f of S.frames)f(now,dt);
    const tw=S.tw;
    if(tw){let k=tw.d?Math.min(1,(now-tw.s)/tw.d):1;k=k<.5?4*k**3:1-(-2*k+2)**3/2;
      cam.position.lerpVectors(tw.p0,tw.p1,k);controls.target.lerpVectors(tw.t0,tw.t1,k);cam.zoom=tw.z0*Math.pow(tw.z1/tw.z0,k);cam.updateProjectionMatrix();if(k>=1)S.tw=null}
    controls.update();
    for(const id in S.groups){const g=S.groups[id],on=g.vis&&now>=g.at;for(const ob of g.objs)if(!ob.userData.nvManual)ob.visible=on}
    if(S.parts.length||pm.count)updParts(now);
    placeLabels(now);doHover();
    if(stars&&!MV.RM)el.style.backgroundPosition=`${(-now*4%1200).toFixed(1)}px 0, 0 0`;
    renderer.render(scene,cam);
  }
  requestAnimationFrame(frame);
  return S;
};

/* ---------- 分步控制：圆点、上一步/下一步、自动播放、← → 键、#sN 直达（和 NV.steps 一样） ---------- */
// o：{steps:[{t:'标题',...}], dots, prev, next, play, onGo(i,{anim,prev}), dwell:4.8, hash:true, playText, pauseText}
MV.steps=function(o){
  const N=o.steps.length,ctl={cur:0,playing:false};let lastT=MV.clock();
  if(o.dots)o.dots.innerHTML=o.steps.map((s,i)=>`<button type="button" data-i="${i}" aria-label="${i?'第 '+i+' 步：':''}${MV.esc(s.t)}" title="${MV.esc(s.t)}"></button>`).join('');
  ctl.go=(i,anim=true)=>{
    i=Math.max(0,Math.min(N-1,i));const prev=ctl.cur;ctl.cur=i;lastT=MV.clock();
    if(o.dots)[...o.dots.children].forEach((b,k)=>{b.className=k===i?'cur':k<i?'on':'';b.setAttribute('aria-current',k===i?'step':'false')});
    if(o.prev)o.prev.disabled=i===0;if(o.next)o.next.disabled=i===N-1;
    o.onGo(i,{anim:anim&&!MV.RM,prev});
  };
  ctl.setPlay=p=>{ctl.playing=p;if(o.play)o.play.textContent=p?(o.pauseText||'暂停讲解'):(o.playText||'播放讲解');if(p)ctl.go(ctl.cur>=N-1?1:ctl.cur+1)};
  if(o.dots)o.dots.addEventListener('click',e=>{const b=e.target.closest('button');if(b){ctl.setPlay(false);ctl.go(+b.dataset.i)}});
  if(o.prev)o.prev.addEventListener('click',()=>{ctl.setPlay(false);ctl.go(ctl.cur-1)});
  if(o.next)o.next.addEventListener('click',()=>{ctl.setPlay(false);ctl.go(ctl.cur+1)});
  if(o.play)o.play.addEventListener('click',()=>ctl.setPlay(!ctl.playing));
  document.addEventListener('keydown',e=>{
    if(e.target.closest&&e.target.closest('input,textarea,select,[contenteditable]'))return;
    if(e.key==='ArrowRight'){ctl.setPlay(false);ctl.go(ctl.cur+1)}else if(e.key==='ArrowLeft'){ctl.setPlay(false);ctl.go(ctl.cur-1)}
  });
  const dwell=o.dwell||4.8;
  (function tk(){requestAnimationFrame(tk);if(ctl.playing&&MV.clock()-lastT>dwell){if(ctl.cur<N-1)ctl.go(ctl.cur+1);else ctl.setPlay(false)}})();
  const fromHash=()=>{const m=/^#s(\d+)$/.exec(location.hash);return m?+m[1]:null};
  if(o.hash!==false)addEventListener('hashchange',()=>{const h=fromHash();if(h!==null)ctl.go(h,false)});
  ctl.start=()=>{const h=o.hash!==false?fromHash():null;ctl.go(h===null?0:h,false)};
  return ctl;
};

/* ---------- 共享的单位方块：部件都用它缩放出来 ---------- */
const UNIT=new THREE.BoxGeometry(1,1,1),COLUMN=new THREE.BoxGeometry(1,1,1);COLUMN.translate(0,.5,0);
const box=(w,h,d,m,x,y,z)=>{const o=new THREE.Mesh(UNIT,m);o.scale.set(w,h,d);o.position.set(x,y,z);return o};
MV.boxMesh=box;

/* ---------- 每个舞台一个帧循环，所有 MV 部件的动画都挂在这里 ---------- */
function st(S){
  if(!S._mv){S._mv={items:[]};S.onFrame((now,dt)=>{for(const f of S._mv.items)f(now,dt)})}
  return S._mv;
}
const tick=(S,f)=>{st(S).items.push(f);return f};
const grp=(S,id)=>S.group(id);
// obj 归到分组，但显示由 MV 自己管（出场有延迟）
function own(S,id,obj){S.add(id,obj);obj.userData.nvManual=true;obj.visible=false;return obj}
// 出场：分组显示后 delay 秒，从下方 dist 处升上来
MV.rise=(S,id,obj,delay=0,dist=1.6,dur=.6)=>{
  own(S,id,obj);const base=obj.position.y,g=grp(S,id);obj.userData.mvBase=base;
  tick(S,now=>{const t=now-g.at-delay,on=g.vis&&t>=0;obj.visible=on;obj.position.y=obj.userData.mvBase-(on?(1-ease(t/dur))*dist:dist)});
  return obj;
};

/* ---------- 视角 ---------- */
// iso：真等距方向 (1,1,1)，纪念碑谷的样子；raised：抬高一点，方块墙和环境都好读，和 nnviz 混用时的默认；front：nnviz 默认。
// MV 自己的舞台是正交相机，只改方向；nnviz 的舞台是透视相机，iso 用很窄的视场角近似正交。
MV.VIEWS={
  front:{dir:[.2,.16,1],odir:[-.12,.5,1],fov:40},
  raised:{dir:[.3,.4,1],odir:[-.06,.62,1],fov:40},
  iso:{dir:[1,1,1],odir:[1,1,1],fov:16}
};
MV.view=(S,name='raised',o={})=>{
  const v=Object.assign({},MV.VIEWS[name]||MV.VIEWS.raised,o);
  S.DIR=new THREE.Vector3(...v.dir).normalize();S.ODIR=new THREE.Vector3(...v.odir).normalize();S.view=name;
  if(!S.isMV){S.camera.fov=v.fov;S.camera.updateProjectionMatrix();if(S._mvStars)MV.stars(S,S._mvStars)}
  return S;
};
// 星空：MV 自己的舞台由主题决定（深色主题自带星空背景），这里什么都不做。
// nnviz 的舞台：代替 NV.stars，视场角越窄镜头越远，星空跟着放大，不会跑到镜头和部件之间
MV.stars=(S,o={})=>{
  if(S.isMV)return null;
  const NV=root.NV;if(!NV)return null;
  S._mvStars=o;
  if(S.stars){S.scene.remove(S.stars);S.stars.geometry.dispose();S.stars.material.dispose();S.stars=null}
  let x0=1e9,x1=-1e9;Object.values(S.boxes).forEach(t=>{x0=Math.min(x0,t.x-t.w/2);x1=Math.max(x1,t.x+t.w/2)});
  const f=Math.max(1,40/S.camera.fov),k=Math.max(1,(x1-x0)/33)*f*1.2;
  return NV.stars(S,Object.assign({k,count:Math.round(1400*Math.min(3,f))},o));
};
// 取景外框：用部件的三维外框。MV 的舞台按镜头方向投影取景；nnviz 的取景只看 xy 平面，躺在 xz 平面上的环境按深度补一点宽高。
// pad 四周放宽；up 往上多留的高度（石柱在建场景时还没长出来，按最高的柱子留，比如 maxH）
MV.box=(S,id,objs,pad=0,up=0)=>{
  const b=new THREE.Box3(),t=new THREE.Box3();
  objs.forEach(o=>(o.objs||[o.g||o.mesh||o]).forEach(ob=>{ob.updateMatrixWorld(true);t.setFromObject(ob);b.union(t)}));
  b.max.y+=up;
  if(S.isMV){if(pad)b.expandByScalar(pad/2);return S.box(id,b)}
  const dz=b.max.z-b.min.z;
  return S.box(id,{x:(b.min.x+b.max.x)/2,y:(b.min.y+b.max.y)/2+dz*.12,w:b.max.x-b.min.x+dz*.35+pad,h:b.max.y-b.min.y+dz*.45+pad});
};

/* ---------- 悬浮石岛：浅色顶板 + 深一档的岩体 + 再小一圈的底座 ---------- */
MV.island=(S,o)=>{
  const w=o.w||1.25,d=o.d||1.05,x=o.x||0,y=o.y||0,z=o.z||0;
  const g=new THREE.Group();g.position.set(x,y,z);
  const top=box(w,.16,d,MV.mat(o.top||'top'),0,-.08,0);
  g.add(top,box(w*.88,.38,d*.88,MV.mat('body'),0,-.35,0),box(w*.52,.28,d*.52,MV.mat('foot'),0,-.68,0));
  MV.rise(S,o.group,g,o.delay||0);
  const I={g,x,y,z,w,d,top:y,meshes:[top]};top.userData.mv={type:'island',i:o.i};
  I.at=(dx=0,dz=0,dy=0)=>new THREE.Vector3(x+dx,y+dy,z+dz);    // 岛面上的一点
  I.pos=()=>I.at();
  return I;
};

/* ---------- 台阶：两点之间一段悬空的阶梯 ---------- */
MV.stairs=(S,o)=>{
  const a=V3(o.from),b=V3(o.to),n=o.n||6,wd=o.width||.4,g=new THREE.Group();
  const len=Math.hypot(b.x-a.x,b.z-a.z),ang=-Math.atan2(b.z-a.z,b.x-a.x);
  const pts=[];
  for(let i=0;i<n;i++){
    const u=(i+.5)/n,yy=a.y+(b.y-a.y)*(i+1)/n;
    const s=box(len/n+.03,.1,wd,MV.mat(i%2?'top':'step'),a.x+(b.x-a.x)*u,yy-.05,a.z+(b.z-a.z)*u);s.rotation.y=ang;g.add(s);
    pts.push(new THREE.Vector3(s.position.x,yy,s.position.z));
  }
  MV.rise(S,o.group,g,o.delay||0,1.2);
  return {g,pts};    // pts：每级台阶面上的点，智能体沿它走
};

/* ---------- 石板网格世界：rows 沿 z（第 0 行在最里面），cols 沿 x ---------- */
// block:[[r,c]] 立一块石墩，走不进去；holes:[[r,c]] 缺一块石板
MV.grid=(S,o)=>{
  const R=o.rows||1,Cn=o.cols||1,cell=o.cell||1,x=o.x||0,y=o.y||0,z=o.z||0,id=o.group;
  const key=(r,c)=>r+','+c,blk=new Set((o.block||[]).map(p=>key(...p))),hol=new Set((o.holes||[]).map(p=>key(...p)));
  const G={rows:R,cols:Cn,cell,x,y,z,w:Cn*cell,d:R*cell,top:y,tiles:[],meshes:[],objs:[]};
  G.px=c=>x+(c-(Cn-1)/2)*cell;G.pz=r=>z+(r-(R-1)/2)*cell;
  G.pos=(r,c=0,dy=0)=>new THREE.Vector3(G.px(c),y+dy,G.pz(r));     // 格子顶面中心；可直接当 NV.links 的端点
  G.blocked=(r,c)=>blk.has(key(r,c));G.hole=(r,c)=>hol.has(key(r,c));
  const base=new THREE.Group();base.position.set(x,y,z);
  base.add(box(G.w*.96,.42,G.d*.96,MV.mat('body'),0,-.37,0),box(G.w*.6,.3,G.d*.6,MV.mat('foot'),0,-.73,0));
  MV.rise(S,id,base,o.delay||0);G.objs.push(base);
  for(let r=0;r<R;r++)for(let c=0;c<Cn;c++){
    if(G.hole(r,c)){G.tiles.push(null);continue}
    const t=new THREE.Group();t.position.set(G.px(c),y,G.pz(r));
    const slab=box(cell*.94,.16,cell*.94,MV.mat((r+c)%2?'top2':'top'),0,-.08,0);slab.userData.mv={type:'tile',r,c};t.add(slab);
    if(G.blocked(r,c)){const b=box(cell*.72,.55,cell*.72,MV.mat('body'),0,.275,0);b.userData.mv={type:'block',r,c};t.add(b);t.add(box(cell*.78,.08,cell*.78,MV.mat('top'),0,.59,0))}
    MV.rise(S,id,t,(o.delay||0)+.15+(r+c)*.035,1.1,.5);
    G.tiles.push(t);G.meshes.push(slab);G.objs.push(t);
  }
  return G;
};

/* ---------- 石柱：高度看 |值|，颜色看正负（主题的数值配色，深色主题和 nnviz 方块墙一样）；ghost 半透明表示“智能体看不到” ---------- */
MV.pillar=(S,o)=>{
  const ghost=!!o.ghost,size=o.size||.28;
  const m=new THREE.MeshLambertMaterial({color:0xffffff,transparent:true,opacity:ghost?.6:1,depthWrite:!ghost});
  const mesh=new THREE.Mesh(COLUMN,m);mesh.position.copy(V3(o.at));mesh.scale.set(size,1e-3,size);if(ghost)mesh.renderOrder=2;
  own(S,o.group,mesh);
  const P={mesh,meshes:[mesh],v:0,h:0,ht:0,scale:o.scale||1,maxH:o.maxH||1.4,min:o.min===undefined?.06:o.min,kind:o.kind||'sign',ghost,dim:false,base:mesh.position.clone()};
  const tc=new THREE.Color(),g=grp(S,o.group),delay=o.delay||0;
  P.color=()=>{if(P.kind==='mag')MV.magColor(P.v,P.scale,tc);else MV.signColor(P.v,P.scale,tc);m.color.copy(tc);m.emissive.copy(tc).multiplyScalar(ghost?.25:.38);m.opacity=(ghost?.6:1)*(P.dim?.2:1)};
  P.set=v=>{P.v=v;P.ht=P.min+P.maxH*Math.min(1.25,Math.abs(v)/P.scale);P.color();return P};
  P.focus=on=>{P.dim=!on;m.transparent=true;P.color()};
  P.pos=()=>P.base.clone().setY(P.base.y+P.h);    // 柱顶，连线和粒子用
  tick(S,(now,dt)=>{
    const t=now-g.at-delay,on=g.vis&&t>=0;mesh.visible=on;if(!on){P.h=0;return}
    P.h=MV.RM?P.ht:P.h+(P.ht-P.h)*Math.min(1,dt*7);
    mesh.scale.y=Math.max(1e-3,P.h*ease(t/.5));
  });
  if(o.value!==undefined)P.set(o.value);
  return P;
};

/* ---------- 一片石柱：网格每格一根（mode 'v'），或每格四根小柱表示四个动作（mode 'q'：上右下左） ---------- */
MV.DIRS=[[-1,0],[0,1],[1,0],[0,-1]];   // 上 右 下 左（上 = 往里，−z）
MV.field=(S,o)=>{
  const G=o.grid,q=o.mode==='q',cell=G.cell,ps=[],F={grid:G,mode:q?'q':'v',ps,meshes:[]};
  const skip=o.skip||((r,c)=>G.blocked(r,c)||G.hole(r,c));
  for(let r=0;r<G.rows;r++)for(let c=0;c<G.cols;c++){
    const row=[];ps.push(row);if(skip(r,c))continue;
    (q?[0,1,2,3]:[-1]).forEach(a=>{
      const off=a<0?[0,0]:MV.DIRS[a],p=G.pos(r,c).add(new THREE.Vector3(off[1]*cell*.26,0,off[0]*cell*.26));
      const P=MV.pillar(S,{group:o.group,at:p,size:(q?.15:o.size||.3)*cell,scale:o.scale,maxH:o.maxH,ghost:o.ghost,kind:o.kind,delay:(o.delay||0)+(r+c)*.04});
      P.mesh.userData.mv={type:'pillar',r,c,a};row[a<0?0:a]=P;F.meshes.push(P.mesh);
    });
  }
  F.at=(r,c,a=0)=>ps[r*G.cols+c][a]||null;
  F.set=vals=>{for(let r=0;r<G.rows;r++)for(let c=0;c<G.cols;c++){const v=vals[r][c],row=ps[r*G.cols+c];row.forEach((P,a)=>P&&P.set(Array.isArray(v)?v[a]:v))}return F};
  F.focus=(r,c)=>{ps.forEach((row,i)=>row.forEach(P=>P&&P.focus(r==null||(Math.floor(i/G.cols)===r&&(c==null||i%G.cols===c)))))};
  F.pos=(r,c=0,a)=>{const P=F.at(r,c,q&&Number.isInteger(a)?a:0);return P?P.pos():G.pos(r,c)};   // 和 NV.links 的 pos(r,c,z) 兼容
  return F;
};

/* ---------- 策略箭头：每格最多四个扁平箭头，颜色是主题的 ice（深色冰白、粉彩淡紫），深浅和大小看概率 ---------- */
MV.policy=(S,o)=>{
  const G=o.grid,cell=G.cell,id=o.group,g=grp(S,id),geo=new THREE.ConeGeometry(.09*cell,.26*cell,4);geo.rotateX(Math.PI/2);
  const C=MV.colors(),ar=[],tc=new THREE.Color();
  for(let r=0;r<G.rows;r++)for(let c=0;c<G.cols;c++){
    const row=[];ar.push(row);
    for(let a=0;a<4;a++){
      const m=new THREE.MeshBasicMaterial({color:C.ice,transparent:true,opacity:0,depthWrite:false});
      const ms=new THREE.Mesh(geo,m),d=MV.DIRS[a];
      ms.position.copy(G.pos(r,c,.05)).add(new THREE.Vector3(d[1]*cell*(o.off||.34),0,d[0]*cell*(o.off||.34)));
      ms.rotation.y=[Math.PI,Math.PI/2,0,-Math.PI/2][a];own(S,id,ms);ms.userData.p=0;row.push(ms);
    }
  }
  // P[r][c]：一个方向编号 0..3，或四个概率 [上,右,下,左]，或 null（不画）
  const Pl={set:P=>{for(let r=0;r<G.rows;r++)for(let c=0;c<G.cols;c++){const v=P[r][c];ar[r*G.cols+c].forEach((m,a)=>{m.userData.p=v==null||v<0?0:Array.isArray(v)?v[a]:(v===a?1:0)})}return Pl}};
  tick(S,now=>{const t=now-g.at,on=g.vis&&t>=0,k=ease(t/.4);
    for(const row of ar)for(const m of row){const p=m.userData.p;m.visible=on&&p>.01;if(m.visible){MV.magColor(p,1,tc);m.material.color.copy(tc);m.material.opacity=Math.min(1,.35+p)*k;const s=(.55+.45*Math.sqrt(p))*k;m.scale.set(s,s,s)}}});
  return Pl;
};

/* ---------- 智能体：低多边形小球，可以跳一下或沿一串点走 ---------- */
MV.agent=(S,o)=>{
  const C=MV.colors(),col=o.color!==undefined?new THREE.Color(o.color):C.acc;
  const mesh=new THREE.Mesh(new THREE.IcosahedronGeometry(o.size||.13,0),new THREE.MeshLambertMaterial({color:col,emissive:col,emissiveIntensity:.35,flatShading:true}));
  const lift=(o.size||.13);
  own(S,o.group,mesh);mesh.position.copy(V3(o.at)).setY(V3(o.at).y+lift);
  const g=grp(S,o.group),A={mesh,meshes:[mesh],q:[],lift};
  const up=p=>V3(p).setY(V3(p).y+lift);
  A.place=p=>{if(!A.q.length)mesh.position.copy(up(p));return A};
  // 跳到 p：delay 秒后开始，用 dur 秒；起点是开始那一刻小球所在的位置。默认取消还没跳完的，queue:true 排在后面
  A.hop=(p,ho={})=>{if(!ho.queue)A.q.length=0;const s=MV.clock()+(ho.delay||0);A.q.push({p1:up(p),s,d:MV.RM?0:(ho.dur||.45),h:ho.h,p0:null});A.q.sort((a,b)=>a.s-b.s);return A};
  A.path=(pts,ho={})=>{A.q.length=0;let t=ho.delay||0;const d=ho.dur||.32;pts.forEach(p=>{A.hop(p,{delay:t,dur:d,h:ho.h||.28,queue:true});t+=d+(ho.gap||.04)});return t};   // 返回走完要多少秒
  A.stop=()=>{A.q.length=0;return A};
  A.busy=()=>A.q.length>0;
  tick(S,now=>{
    mesh.visible=g.vis&&now>=g.at+(o.appear===undefined?.7:o.appear);
    const h=A.q[0];if(!h||now<h.s)return;
    if(!h.p0)h.p0=mesh.position.clone();
    const u=h.d?Math.min(1,(now-h.s)/h.d):1,dist=h.p0.distanceTo(h.p1);
    mesh.position.lerpVectors(h.p0,h.p1,u);mesh.position.y+=Math.sin(Math.PI*u)*(h.h!==undefined?h.h:.25+dist*.18);
    mesh.rotation.y=h.s*3+u*Math.PI*2;
    if(u>=1)A.q.shift();
  });
  return A;
};

/* ---------- 道具 ---------- */
// 终点门：两根柱子加横梁，正奖励的颜色（深色冰蓝、粉彩青绿）
MV.gate=(S,o)=>{
  const C=MV.colors(),s=o.size||.8,m=new THREE.MeshLambertMaterial({color:C.pos,emissive:C.pos,emissiveIntensity:.35}),g=new THREE.Group();
  g.position.copy(V3(o.at));
  g.add(box(s*.14,s*.85,s*.14,m,-s*.36,s*.425,0),box(s*.14,s*.85,s*.14,m,s*.36,s*.425,0),box(s*.92,s*.14,s*.24,m,0,s*.9,0));
  MV.rise(S,o.group,g,o.delay||0,.8,.5);
  return {g,pos:()=>V3(o.at).setY(V3(o.at).y+s*.5),meshes:g.children};
};
// 陷阱：下陷一截、发光的石板，负奖励的颜色（深色琥珀橙、粉彩玫瑰红）
MV.pit=(S,o)=>{
  const C=MV.colors(),s=o.size||.94,m=new THREE.MeshLambertMaterial({color:C.neg,emissive:C.neg,emissiveIntensity:.45}),g=new THREE.Group();
  g.position.copy(V3(o.at));
  g.add(box(s*.9,.06,s*.9,m,0,-.12,0),box(s,.04,s*.08,MV.mat('dark'),0,.005,-s*.46),box(s,.04,s*.08,MV.mat('dark'),0,.005,s*.46));
  MV.rise(S,o.group,g,o.delay||0,.6,.5);
  return {g,pos:()=>V3(o.at),meshes:[g.children[0]]};
};
// 老虎机：pull({delay, value, scale}) 扳下拉杆，屏幕按 value 的正负亮一下
MV.machine=(S,o)=>{
  const g=new THREE.Group();g.position.copy(V3(o.at));
  const body=box(.38,.48,.3,MV.mat('prop'),0,.24,0),sm=new THREE.MeshBasicMaterial({color:MV.palette.dark});
  const piv=new THREE.Group();piv.position.set(.22,.22,0);
  const kn=new THREE.Mesh(new THREE.SphereGeometry(.055,12,8),MV.mat('knob'));kn.position.y=.32;
  piv.add(box(.035,.3,.035,MV.mat('stick'),0,.15,0),kn);
  g.add(body,box(.26,.15,.02,sm,0,.33,.16),box(.42,.06,.34,MV.mat('stick'),0,.51,0),piv);
  if(o.parent)o.parent.add(g);else MV.rise(S,o.group,g,o.delay||0);
  const M={g,body,meshes:[body],lev:-9,levD:.3,fl:null};
  // 机器正面。按静止位置算（不受出场动画影响），连线在建场景时就能用；假定没有旋转
  const baseOf=ob=>new THREE.Vector3(ob.position.x,ob.userData.mvBase!==undefined?ob.userData.mvBase:ob.position.y,ob.position.z);
  M.pos=()=>{const p=baseOf(g).add(new THREE.Vector3(0,.3,.16));if(o.parent)p.add(baseOf(o.parent));return p};
  M.pull=(po={})=>{const s=MV.clock()+(po.delay||0);M.lev=s;M.levD=po.dur||.3;M.fl={s:s+.1,col:MV.signColor(po.value||0,po.scale||2,new THREE.Color())};return M};
  tick(S,now=>{
    const u=(now-M.lev)/M.levD;piv.rotation.x=u>0&&u<1?Math.sin(Math.PI*u):0;
    const f=M.fl,v=f?(now-f.s)/.8:2;if(v>=0&&v<1)sm.color.setHex(MV.palette.dark).lerp(f.col,1-v*v);else sm.color.setHex(MV.palette.dark);
  });
  return M;
};
// 点缀：几块慢慢上下浮动、转动的小石块。spots:[[x,y,z,边长,配色键], ...]
MV.deco=(S,o)=>{
  const ms=(o.spots||[]).map(([x,y,z,s,c],i)=>{const m=box(s,s,s,MV.mat(c||'top'),x,y,z);m.userData.ph=i*1.7;MV.rise(S,o.group,m,(o.delay||0)+i*.06,.8);return m});
  if(!MV.RM)tick(S,now=>{for(const m of ms){m.position.y=m.userData.mvBase+Math.sin(now*.6+m.userData.ph)*(o.bob||.12);m.rotation.y=now*.2+m.userData.ph}});
  return {meshes:ms};
};

/* ---------- 小工具 ---------- */
// 任意函数变成 NV.links 能用的端点：MV.endpoint((r,c)=>Vector3)
MV.endpoint=fn=>({pos:(r,c)=>fn(r,c)});
// 收集几个部件的可拾取网格，配合 S.pick；命中物体的 userData.mv 里有 {type, r, c, a, i}
MV.meshes=(...cs)=>cs.flatMap(c=>c&&c.meshes||[]);

root.MV=MV;
})(typeof window!=='undefined'?window:this);
