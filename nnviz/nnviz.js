/* nnviz.js v1.1 — 深色科幻风 three.js 交互教学页组件
 * 来自「从 y = kx + b 到 Transformer」系列页面的公共部分。
 * 依赖：three.js r128 + examples/js/controls/OrbitControls.js（必需），KaTeX 0.16.9（可选，用于公式）。
 * 不需要构建：先加载依赖，再加载本文件，得到全局对象 NV。
 *
 *   const S = NV.stage(document.querySelector('.stage'));     // 舞台：星空、网格地面、雾、相机、标签层
 *   const X = NV.wall(S, {id:'X', x:-4, y:0, rows:6, cols:3, label:'X', sub:'输入'});
 *   X.set(data); S.show('X', true);                            // 方块墙：正数冰蓝、负数琥珀橙，越大越亮越厚
 *   const L = NV.links(S, {from:X, to:Y, pairs, mode:'fwd'});  // 连线：半透明叠加发光的贝塞尔曲线
 *   L.weights(ws); L.spark();                                  // 按权重着色；沿连线放一批飞行粒子
 *   S.fly(S.fit(['X','Y']));                                   // 镜头飞到这几个部件
 *   NV.steps({...}); NV.code(el, lines, hl); NV.formulas(el, texList);
 */
(function(root){
'use strict';
const NV={version:'1.1.0'};

/* ---------- 配色：与 nnviz.css 的令牌一一对应 ---------- */
const P=NV.palette={
  bg:0x060A14,zero:0x0E1729,mask:0x0A1120,line:0x1E293B,
  pos:0x38BDF8,neg:0xF97316,posC:0xE0F2FE,negC:0xFFEDD5,   // 数值：正冰蓝、负琥珀橙，最大处偏白
  ice:0xF0F9FF,fwd:0x7DD3FC,                               // 冰白、前向粒子
  cP:0x3B9ED8,cN:0xE69156,                                 // 连线：柔和天青蓝、柔和暖橙
  gP:0xF43F5E,gN:0xC084FC,                                 // 反向梯度：品红、电光紫
  res:0x34D399,acc:0x00F2A9,e2:0xA78BFA                    // 更新青绿、强调薄荷绿、第二组紫
};
let CC=null;
NV.colors=()=>{if(!CC){CC={};for(const k in P)CC[k]=new THREE.Color(P[k])}return CC};

/* ---------- 小工具 ---------- */
NV.RM=typeof matchMedia!=='undefined'&&matchMedia('(prefers-reduced-motion: reduce)').matches;
NV.clock=()=>performance.now()/1000;
NV.rng=s=>()=>{s|=0;s=s+0x6D2B79F5|0;let t=Math.imul(s^s>>>15,1|s);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296};
NV.gauss=r=>{let u=0;while(!u)u=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*r())};
NV.esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
NV.fmt=(v,d=2)=>{if(!isFinite(v))return '∞';const a=Math.abs(v),s=a>=1e5?a.toExponential(1):a.toFixed(d);return(v<0&&+s!==0?'−':'')+s};
NV.tx=(v,d=2)=>{const t=NV.fmt(v,d);return t[0]==='−'?`{-${t.slice(1)}}`:t};            // 数字写进 TeX
NV.live=(v,d=2)=>`\\textcolor{#00F2A9}{${NV.tx(v,d)}}`;                                 // TeX 里的实时数值（薄荷绿）
const SUBS='₀₁₂₃₄₅₆₇₈₉';NV.sub=n=>String(n).split('').map(c=>SUBS[c]||c).join('');
const ease=k=>k<=0?0:k>=1?1:1-(1-k)**3;

/* ---------- 颜色映射 ---------- */
// 有正负的数：接近 0 隐入背景，越大越亮，最大处偏白
NV.signColor=(v,scale,out)=>{
  const c=NV.colors();if(!isFinite(v))return out.copy(c.neg);
  const a=Math.max(-1,Math.min(1,v/scale)),m=Math.abs(a);
  out.copy(c.zero).lerp(a<0?c.neg:c.pos,Math.min(1,Math.pow(m,.7)*1.12));
  if(m>.64)out.lerp(a<0?c.negC:c.posC,(m-.64)/.36*.5);
  return out;
};
// 只有大小的数（平方、损失、概率）：冰白，越大越亮
NV.magColor=(v,scale,out)=>out.copy(NV.colors().ice).multiplyScalar(.18+.82*Math.sqrt(Math.min(1,Math.abs(v)/scale)));
// 连线和粒子：fwd 前向（蓝/橙），grad 反向梯度（品红/紫），upd 参数更新（青绿）
NV.flowColor=(w,mode)=>{const c=NV.colors();return mode==='grad'?(w>=0?c.gP:c.gN):mode==='upd'?c.res:(w>=0?c.cP:c.cN)};

/* ---------- 材质 ---------- */
// 方块墙：Lambert 加一点自发光，正面暗处也看得清颜色
NV.litMat=()=>{const m=new THREE.MeshLambertMaterial({color:0xffffff});m.onBeforeCompile=sh=>{sh.fragmentShader=sh.fragmentShader.replace('#include <emissivemap_fragment>','#include <emissivemap_fragment>\n\ttotalEmissiveRadiance += diffuseColor.rgb * 0.6;')};return m};
// 磨砂半透明立方体：不发光，按视角明暗，适合矩阵、平方、损失
NV.voxMat=(alpha=.75)=>new THREE.ShaderMaterial({
  uniforms:{uAlpha:{value:alpha}},
  vertexShader:`varying vec3 vCol;varying vec3 vN;varying vec3 vV;
void main(){
  vCol=vec3(1.0);
  #ifdef USE_INSTANCING_COLOR
  vCol=instanceColor;
  #endif
  vec4 p=vec4(position,1.0);vec3 n=normal;
  #ifdef USE_INSTANCING
  p=instanceMatrix*p;n=mat3(instanceMatrix)*n;
  #endif
  vec4 mv=modelViewMatrix*p;vN=normalize(normalMatrix*n);vV=normalize(-mv.xyz);
  gl_Position=projectionMatrix*mv;
}`,
  fragmentShader:`uniform float uAlpha;varying vec3 vCol;varying vec3 vN;varying vec3 vV;
void main(){float ndv=abs(dot(normalize(vN),normalize(vV)));gl_FragColor=vec4(vCol*(0.68+0.27*ndv),uAlpha);}`,
  transparent:true,depthWrite:false
});
// 柔和径向光点贴图
NV.softTex=(mid=.62,size=64)=>{
  const cv=document.createElement('canvas');cv.width=cv.height=size;const x=cv.getContext('2d'),h=size/2,g=x.createRadialGradient(h,h,0,h,h,h);
  g.addColorStop(0,'rgba(255,255,255,1)');g.addColorStop(.32,`rgba(255,255,255,${mid})`);g.addColorStop(1,'rgba(255,255,255,0)');
  x.fillStyle=g;x.fillRect(0,0,size,size);return new THREE.CanvasTexture(cv);
};

/* ---------- 舞台 ---------- */
NV.stage=function(wrap,o={}){
  const C=NV.colors();
  const renderer=new THREE.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  wrap.insertBefore(renderer.domElement,wrap.firstChild);
  const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(o.fov||40,1,.1,1000);
  camera.position.set(0,6,30);
  const controls=new THREE.OrbitControls(camera,renderer.domElement);
  controls.enableDamping=true;controls.dampingFactor=.09;controls.screenSpacePanning=true;controls.maxDistance=400;controls.minDistance=1.5;
  scene.add(new THREE.HemisphereLight(0xdbeafe,0x1e293b,.6));
  const dl=new THREE.DirectionalLight(0xffffff,.5);dl.position.set(3,8,8);scene.add(dl);
  scene.background=C.bg.clone();scene.fog=new THREE.Fog(P.bg,30,100);
  const grid=new THREE.GridHelper(400,400);grid.material.vertexColors=false;grid.material.transparent=true;grid.material.opacity=.45;grid.material.color.copy(C.line);
  grid.position.y=o.floor===undefined?-6:o.floor;scene.add(grid);
  const lb=document.createElement('div');lb.className='nv-labels';wrap.appendChild(lb);
  const tip=document.createElement('div');tip.className='nv-tip';tip.hidden=true;wrap.appendChild(tip);
  const cap=o.maxParticles||1500;
  const pm=new THREE.InstancedMesh(new THREE.SphereGeometry(o.particleSize||.035,12,8),new THREE.MeshBasicMaterial({color:0xffffff}),cap);
  for(let i=0;i<cap;i++)pm.setColorAt(i,C.ice);   // r128：instanceColor 按第一次 setColorAt 时的 count 分配，必须先填满容量再改 count
  pm.frustumCulled=false;pm.count=0;scene.add(pm);
  const S={wrap,renderer,scene,camera,controls,grid,C,tipEl:tip,
    boxes:{},groups:{},labels:[],frames:[],parts:[],stars:null,W:0,H:0,tw:null,moved:false,refit:null,
    DIR:new THREE.Vector3(.2,.16,1).normalize(),     // 单个步骤：稍微从右上方看
    ODIR:new THREE.Vector3(-.12,.5,1).normalize()};  // 总览：更高一点
  const v3=new THREE.Vector3(),M4=new THREE.Matrix4(),pa=new THREE.Vector3();

  /* 部件分组：同一个 id 下的物体、标签一起显示和隐藏；at 是出现的时刻，用于依次出场 */
  S.group=id=>S.groups[id]||(S.groups[id]={id,vis:false,at:0,objs:[],anim:[]});
  S.add=(id,...objs)=>{const g=S.group(id);objs.forEach(ob=>{ob.visible=false;scene.add(ob);g.objs.push(ob)});return g};
  S.show=(id,on=true,delay=0)=>{const g=S.group(id),now=NV.clock();if(on&&(!g.vis||delay))g.at=now+delay;if(on&&delay<0)g.at=now-9;g.vis=on;g.anim.forEach(f=>f())};
  S.visible=id=>{const g=S.groups[id];return !!g&&g.vis&&NV.clock()>=g.at};
  S.box=(id,b)=>{S.boxes[id]=b;return b};

  /* 镜头：把几个部件的外框装进画面 */
  S.fit=(ids,dir=S.DIR,k=1.05)=>{
    let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
    ids.forEach(id=>{const t=S.boxes[id];if(!t)return;x0=Math.min(x0,t.x-t.w/2);x1=Math.max(x1,t.x+t.w/2);y0=Math.min(y0,t.y-t.h/2);y1=Math.max(y1,t.y+t.h/2)});
    x0-=.9;x1+=1.3;y0-=.7;y1+=.8;
    const tg=new THREE.Vector3((x0+x1)/2,(y0+y1)/2,0),tn=Math.tan(camera.fov*Math.PI/360);
    const d=Math.max((y1-y0)/2/tn,(x1-x0)/2/tn/camera.aspect,3.4)*k;
    return {p:tg.clone().addScaledVector(dir,d),t:tg};
  };
  S.fitAll=(k=1.04)=>S.fit(Object.keys(S.boxes),S.ODIR,k);
  S.fly=(f,dur=1.1)=>{S.tw={p0:camera.position.clone(),t0:controls.target.clone(),p1:f.p,t1:f.t,s:NV.clock(),d:NV.RM?0:dur};S.moved=false};
  controls.addEventListener('start',()=>{S.tw=null;S.moved=true});

  /* 标签：HTML 投影到 3D 位置。group 决定何时显示；minPPU 是该处每个世界单位至少多少像素才显示（镜头远时自动隐藏小标签） */
  S.label=(html,pos,lo={})=>{
    const el=document.createElement(lo.href?'a':'div');el.className='lb '+(lo.cls||'');el.innerHTML=html;el.hidden=true;
    if(lo.href){el.href=lo.href;if(lo.target)el.target=lo.target}
    lb.appendChild(el);
    const L={el,p:Array.isArray(pos)?new THREE.Vector3(...pos):pos.clone(),group:lo.group,minPPU:lo.minPPU||0,maxDist:lo.maxDist||1e9,title:!!lo.title,when:lo.when||null,on:false,far:false};
    S.labels.push(L);return L;
  };
  function placeLabels(now){
    const w=S.W,h=S.H,cp=camera.position,ppu=h/(2*Math.tan(camera.fov*Math.PI/360));
    for(const L of S.labels){
      let show=true;
      if(L.group){const g=S.groups[L.group];show=!!g&&g.vis&&now>=g.at+.2}
      if(show&&L.when)show=L.when();
      if(show){v3.copy(L.p).project(camera);if(v3.z>1||Math.abs(v3.x)>1.15||Math.abs(v3.y)>1.15)show=false}
      let ds=0;if(show){ds=cp.distanceTo(L.p);show=ppu/ds>=L.minPPU&&ds<L.maxDist}
      if(show&&L.title){const far=ppu*2/ds<120;if(far!==L.far){L.el.classList.toggle('far',far);L.far=far}}
      if(show!==L.on){L.el.hidden=!show;L.on=show}
      if(show)L.el.style.transform=`translate(${((v3.x+1)/2*w).toFixed(1)}px,${((1-v3.y)/2*h).toFixed(1)}px) translate(-50%,-50%)`;
    }
  }

  /* 飞行粒子：小实心球沿二次贝塞尔曲线从 a 飞到 b */
  S.spark=(a,b,so={})=>{
    if(S.parts.length>=cap||NV.RM)return;
    const d=a.distanceTo(b),m=a.clone().add(b).multiplyScalar(.5);m.y+=.25+d*.1;m.z+=.9+d*.04;
    S.parts.push({a,b,m,col:so.color||C.fwd,s:NV.clock()+(so.delay||0),d:so.dur||.85+Math.random()*.35});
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
  S.pick=(ev,meshes)=>{const r=wrap.getBoundingClientRect();mp.set((ev.clientX-r.left)/r.width*2-1,-(ev.clientY-r.top)/r.height*2+1);ray.setFromCamera(mp,camera);return ray.intersectObjects(meshes)[0]||null};
  S.hover=fn=>{hoverFn=fn};   // fn(event) → {html, x, y} 或 null
  renderer.domElement.addEventListener('pointermove',e=>{if(e.pointerType==='mouse')hov=e});
  renderer.domElement.addEventListener('pointerleave',()=>{hov=null;tip.hidden=true});
  function doHover(){
    if(!hov||!hoverFn)return;const e=hov;hov=null;const r=hoverFn(e);
    if(!r){tip.hidden=true;return}
    const b=wrap.getBoundingClientRect();tip.innerHTML=r.html;tip.hidden=false;
    const x=Math.min(e.clientX-b.left+14,b.width-tip.offsetWidth-6),y=Math.max(6,e.clientY-b.top-tip.offsetHeight-10);
    tip.style.transform=`translate(${x}px,${y}px)`;
  }

  /* 每帧回调 */
  S.onFrame=f=>{S.frames.push(f);return f};

  /* 尺寸 */
  function resize(){
    const w=wrap.clientWidth,h=wrap.clientHeight;if(!w||!h||(w===S.W&&h===S.H))return;
    S.W=w;S.H=h;renderer.setSize(w,h);camera.aspect=w/h;camera.updateProjectionMatrix();
    NV.starsSize(S.stars,h,renderer.getPixelRatio());
    if(!S.moved&&S.refit)S.fly(S.refit(),0);
  }
  S.resize=resize;
  new ResizeObserver(resize).observe(wrap);

  /* 主循环 */
  let last=NV.clock();
  function frame(){
    requestAnimationFrame(frame);
    const now=NV.clock(),dt=Math.min(.1,now-last);last=now;
    resize();
    for(const f of S.frames)f(now,dt);
    const tw=S.tw;
    if(tw){let k=tw.d?Math.min(1,(now-tw.s)/tw.d):1;k=k<.5?4*k**3:1-(-2*k+2)**3/2;camera.position.lerpVectors(tw.p0,tw.p1,k);controls.target.lerpVectors(tw.t0,tw.t1,k);if(k>=1)S.tw=null}
    controls.update();
    const dd=camera.position.distanceTo(controls.target);scene.fog.near=dd*.85;scene.fog.far=dd*3;   // 雾跟着镜头距离走：近处清楚，远处隐入背景
    for(const id in S.groups){const g=S.groups[id],on=g.vis&&now>=g.at;for(const ob of g.objs)if(!ob.userData.nvManual)ob.visible=on}
    if(S.parts.length||pm.count)updParts(now);
    placeLabels(now);doHover();
    if(S.stars&&!NV.RM)S.stars.rotation.y=now*.012;
    renderer.render(scene,camera);
  }
  requestAnimationFrame(frame);
  return S;
};

/* ---------- 星空背景：很小的冰蓝、暖橙光点，绕场景中心缓慢转动 ---------- */
// 底层版本：给自己写场景代码的页面用。boxes 是部件外框 [{x,y,w,h}]；场景越宽，星空按比例放大，屏幕上的密度和大小不变。
// o.center [x,y,z] 和 o.k（放大倍数）可以直接指定；o.count、o.seed、o.opacity 可调。
// 返回 THREE.Points；每帧设 points.rotation.y = 秒数 * 0.012；画布尺寸变化时调用 NV.starsSize。
NV.starsFor=function(scene,boxes,o={}){
  let x0=1e9,x1=-1e9,y0=1e9,y1=-1e9;
  boxes.forEach(t=>{x0=Math.min(x0,t.x-t.w/2);x1=Math.max(x1,t.x+t.w/2);y0=Math.min(y0,t.y-t.h/2);y1=Math.max(y1,t.y+t.h/2)});
  if(x0>x1){x0=-16;x1=16;y0=-4;y1=4}
  const k=o.k||Math.max(1,(x1-x0)/33),n=o.count||1400,pos=new Float32Array(n*3),col=new Float32Array(n*3),sz=new Float32Array(n),r=NV.rng(o.seed||9527);
  const cB=new THREE.Color(0x3B9ED8),cO=new THREE.Color(0xE69156);
  for(let i=0;i<n;i++){
    pos[i*3]=(r()-.5)*92*k;pos[i*3+1]=(r()-.5)*58*k;pos[i*3+2]=(r()-.5)*84*k;
    const c=r()>.38?cB:cO,b=.25+r()*.45;
    col[i*3]=c.r*b;col[i*3+1]=c.g*b;col[i*3+2]=c.b*b;sz[i]=.6+r()*.8;
  }
  const g=new THREE.BufferGeometry();
  g.setAttribute('position',new THREE.BufferAttribute(pos,3));g.setAttribute('aCol',new THREE.BufferAttribute(col,3));g.setAttribute('aSz',new THREE.BufferAttribute(sz,1));
  const pr=o.pr||1;
  const mat=new THREE.ShaderMaterial({
    uniforms:{uTex:{value:NV.softTex(.62)},uSize:{value:.45*k},uScale:{value:(o.h||600)/2*pr},uMin:{value:pr},uMax:{value:7*pr},uOp:{value:o.opacity||.8},uFar:{value:140*k}},
    vertexShader:`attribute vec3 aCol;attribute float aSz;uniform float uSize,uScale,uMin,uMax,uFar;varying vec3 vC;varying float vF;
void main(){vec4 mv=modelViewMatrix*vec4(position,1.0);float d=-mv.z;gl_PointSize=clamp(uSize*aSz*uScale/d,uMin,uMax);vC=aCol;vF=smoothstep(1.0,5.0,d)*clamp(1.35-d/uFar,.35,1.0);gl_Position=projectionMatrix*mv;}`,
    fragmentShader:`uniform sampler2D uTex;uniform float uOp;varying vec3 vC;varying float vF;
void main(){gl_FragColor=vec4(vC,texture2D(uTex,gl_PointCoord).a*uOp*vF);}`,
    transparent:true,depthWrite:false,blending:THREE.AdditiveBlending});
  const p=new THREE.Points(g,mat);if(o.center)p.position.set(...o.center);else p.position.set((x0+x1)/2,(y0+y1)/2,0);p.frustumCulled=false;p.renderOrder=-1;scene.add(p);
  return p;
};
// 画布高度 h（CSS 像素）或像素比变化时调用
NV.starsSize=(points,h,pr=1)=>{if(!points)return;const u=points.material.uniforms;u.uScale.value=h/2*pr;u.uMin.value=pr;u.uMax.value=7*pr};
// 配合 NV.stage：在所有部件 S.box 注册完之后调用
NV.stars=function(S,o={}){
  S.stars=NV.starsFor(S.scene,Object.values(S.boxes),Object.assign({pr:S.renderer.getPixelRatio(),h:S.H||600},o));
  return S.stars;
};

/* ---------- 方块墙 / 矩阵立方体 ---------- */
// rows×cols 个方块排在 xy 平面上，向 z 方向长出厚度。
// kind: 'sign' 正负配色（默认）| 'mag' 冰白按大小 | 'ice' 固定冰白；mat: 'lit'（默认）| 'vox' 磨砂半透明
// depth: [最薄, 最厚]，厚度随 |值|/scale 变化；fixedDepth 固定厚度
NV.wall=function(S,o){
  const C=S.C,rows=o.rows||1,cols=o.cols||1,cell=o.cell||.3,bx=cell*.9,n=rows*cols;
  if(!NV._geo){NV._geo=new THREE.BoxGeometry(1,1,1);NV._geo.translate(0,0,.5)}
  const mat=o.mat==='vox'?(S._vox||(S._vox=NV.voxMat())):(S._lit||(S._lit=NV.litMat()));
  const mesh=new THREE.InstancedMesh(NV._geo,mat,n);mesh.frustumCulled=false;
  for(let i=0;i<n;i++)mesh.setColorAt(i,C.zero);
  const W={id:o.id,S,rows,cols,n,cell,x:o.x,y:o.y,w:cols*cell,h:rows*cell,kind:o.kind||'sign',scale:o.scale||1,
    data:new Float32Array(n),dep:new Float32Array(n).fill(.4),mesh,depth:o.depth||[.1,.95],fixedDepth:o.fixedDepth||0,
    focusRow:null,flashAt:0,anim:true,cascade:o.cascade===undefined?.03:o.cascade};
  mesh.userData.wall=W;
  const tc=new THREE.Color(),M4=new THREE.Matrix4();
  W.px=c=>W.x+(c-(cols-1)/2)*cell;
  W.py=r=>W.y+((rows-1)/2-r)*cell;
  W.pos=(r,c=0,z)=>new THREE.Vector3(W.px(c),W.py(r),z===undefined?(W.fixedDepth?W.fixedDepth/2:.12):z);
  W.get=(r,c=0)=>W.data[r*cols+c];
  S.add(o.id,mesh);mesh.userData.nvManual=true;
  S.box(o.id,{x:W.x,y:W.y,w:W.w,h:W.h});
  const g=S.group(o.id);g.anim.push(()=>{W.anim=true});
  if(o.label)W.title=S.label(`<b>${o.label}</b>${o.sub?`<span> ${o.sub}</span>`:''}`,[W.x,W.y+W.h/2+.28,0],{group:o.id,title:true});
  if(o.rowLabels)for(let r=0;r<rows;r++)S.label(String(r+1),[W.x-W.w/2-.22,W.py(r),0],{group:o.id,cls:'sm',minPPU:45});
  W.recolor=()=>{
    const now=NV.clock(),fl=W.flashAt?1-(now-W.flashAt)/.9:0;
    for(let i=0;i<n;i++){
      const v=W.data[i],r=Math.floor(i/cols);
      if(W.kind==='mag')NV.magColor(v,W.scale,tc);else if(W.kind==='ice')tc.copy(C.ice);else NV.signColor(v,W.scale,tc);
      if(fl>0)tc.lerp(C.res,fl*.85);
      if(W.focusRow!==null&&rows>1&&r!==W.focusRow){if(W.kind==='mag')tc.multiplyScalar(.2);else tc.lerp(C.bg,.8)}
      mesh.setColorAt(i,tc);
    }
    mesh.instanceColor.needsUpdate=true;
  };
  W.set=vals=>{
    const flat=Array.isArray(vals[0])||ArrayBuffer.isView(vals[0])?[].concat(...vals.map(a=>Array.from(a))):Array.from(vals);
    for(let i=0;i<n;i++){const v=flat[i]===undefined?0:flat[i];W.data[i]=v;W.dep[i]=W.fixedDepth||W.depth[0]+(W.depth[1]-W.depth[0])*Math.min(1,(isFinite(v)?Math.abs(v):W.scale)/W.scale)}
    W.recolor();W.anim=true;return W;
  };
  W.focus=r=>{W.focusRow=r;W.recolor()};
  W.flash=()=>{W.flashAt=NV.clock()};
  S.onFrame(now=>{
    if(W.flashAt){W.recolor();if(now-W.flashAt>.9){W.flashAt=0;W.recolor()}}
    if(!W.anim)return;
    const gg=S.groups[o.id];mesh.visible=gg.vis;let done=true;
    for(let i=0;i<n;i++){
      let s=0;if(gg.vis){const k=(now-gg.at-i*W.cascade)/.35;s=ease(k);if(k<1)done=false}
      const z=Math.max(s,1e-4);M4.makeScale(z*bx,z*bx,z*W.dep[i]);M4.setPosition(W.px(i%cols),W.py(Math.floor(i/cols)),0);mesh.setMatrixAt(i,M4);
    }
    mesh.instanceMatrix.needsUpdate=true;if(done)W.anim=false;
  });
  if(o.values)W.set(o.values);
  return W;
};

/* ---------- 连线：半透明叠加发光的贝塞尔曲线 ---------- */
// pairs: [[r,c,r2,c2], ...] 从 from 的 (r,c) 连到 to 的 (r2,c2)；mode: 'fwd' | 'grad' | 'upd'
// group: 跟随哪个部件显示，默认是 to
NV.links=function(S,o){
  const A=o.from,B=o.to,pairs=o.pairs,SEG=o.seg||14,rr=NV.rng(o.seed||7),cq=new THREE.Vector3();
  if(!S._lnm)S._lnm=new THREE.LineBasicMaterial({vertexColors:true,transparent:true,opacity:.42,blending:THREE.AdditiveBlending,depthWrite:false});
  const pos=new Float32Array(pairs.length*SEG*6),mids=[];
  pairs.forEach(([r,c,r2,c2],i)=>{
    const p0=A.pos(r,c,.06),p2=B.pos(r2,c2,.06),m=p0.clone().add(p2).multiplyScalar(.5);
    m.y+=(rr()-.5)*.6;m.z+=.15+(rr()-.5)*.5;mids.push(m);
    for(let s=0;s<SEG;s++)for(let e=0;e<2;e++){const u=(s+e)/SEG,k=1-u;cq.copy(p0).multiplyScalar(k*k).addScaledVector(m,2*k*u).addScaledVector(p2,u*u);pos.set([cq.x,cq.y,cq.z],(i*SEG*2+s*2+e)*3)}
  });
  const ge=new THREE.BufferGeometry();ge.setAttribute('position',new THREE.BufferAttribute(pos,3));ge.setAttribute('color',new THREE.BufferAttribute(new Float32Array(pos.length),3));
  const ls=new THREE.LineSegments(ge,S._lnm);ls.frustumCulled=false;
  const grp=o.group||B.id;S.add(grp,ls);
  const L={ls,pairs,mode:o.mode||'fwd',ws:pairs.map(()=>1),dim:null};
  const tc=new THREE.Color();
  // 按权重着色：颜色看正负，亮度看 |w|/最大值；dim(i) 返回 true 的连线压暗（聚焦某一行时用）
  L.weights=(ws,dim)=>{
    if(ws)L.ws=ws;if(dim!==undefined)L.dim=dim;
    const mx=Math.max(...L.ws.map(Math.abs))||1,ca=ge.attributes.color,per=SEG*2;
    L.ws.forEach((w,i)=>{
      tc.copy(NV.flowColor(w,L.mode)).multiplyScalar((.18+.82*Math.pow(Math.min(1,Math.abs(w)/mx),.8))*(L.dim&&L.dim(i)?.06:1));
      for(let v=0;v<per;v++)ca.setXYZ(i*per+v,tc.r,tc.g,tc.b);
    });
    ca.needsUpdate=true;return L;
  };
  // 沿每条连线放 per 个粒子；only(i) 过滤（例如只放聚焦行）
  L.spark=(delay=0,per=2,only)=>{
    pairs.forEach(([r,c,r2,c2],i)=>{if(only&&!only(i))return;for(let k=0;k<per;k++)S.spark(A.pos(r,c),B.pos(r2,c2),{delay:delay+Math.random()*.55,color:NV.flowColor(L.ws[i],L.mode)})});
  };
  L.weights();
  return L;
};

/* ---------- 残差弧线：从一个部件上方绕到另一个部件，带箭头 ---------- */
NV.arc=function(S,o){
  const a=new THREE.Vector3(o.from[0],o.from[1],0),b=new THREE.Vector3(o.to[0],o.to[1],0),peak=o.peak||2;
  const cu=new THREE.CubicBezierCurve3(a,new THREE.Vector3(a.x,peak,0),new THREE.Vector3(b.x,peak,0),b);
  const m=new THREE.MeshBasicMaterial({color:o.color||P.res,transparent:true,opacity:.85});
  const tb=new THREE.Mesh(new THREE.TubeGeometry(cu,90,.035,8,false),m);
  const cn=new THREE.Mesh(new THREE.ConeGeometry(.12,.28,16),m);cn.rotation.x=Math.PI;cn.position.copy(b);
  S.add(o.group,tb,cn);
  if(o.label)S.label(o.label,[(a.x+b.x)/2,peak*.75+Math.max(a.y,b.y)*.25+.22,0],{group:o.group,cls:'res'});
  return {tube:tb,cone:cn};
};

/* ---------- 步骤控制：圆点、上一步/下一步、自动播放、键盘、#sN 直达 ---------- */
// o: {steps:[{t:'标题',...}], dots, prev, next, play, onGo(i,{anim,prev}), dwell:4.8, hash:true}
NV.steps=function(o){
  const N=o.steps.length,ctl={cur:0,playing:false};let lastT=NV.clock();
  if(o.dots)o.dots.innerHTML=o.steps.map((s,i)=>`<button type="button" data-i="${i}" aria-label="${i?'第 '+i+' 步：':''}${NV.esc(s.t)}" title="${NV.esc(s.t)}"></button>`).join('');
  ctl.go=(i,anim=true)=>{
    i=Math.max(0,Math.min(N-1,i));const prev=ctl.cur;ctl.cur=i;lastT=NV.clock();
    if(o.dots)[...o.dots.children].forEach((b,k)=>{b.className=k===i?'cur':k<i?'on':'';b.setAttribute('aria-current',k===i?'step':'false')});
    if(o.prev)o.prev.disabled=i===0;if(o.next)o.next.disabled=i===N-1;
    o.onGo(i,{anim:anim&&!NV.RM,prev});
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
  (function tick(){requestAnimationFrame(tick);if(ctl.playing&&NV.clock()-lastT>dwell){if(ctl.cur<N-1)ctl.go(ctl.cur+1);else ctl.setPlay(false)}})();
  const fromHash=()=>{const m=/^#s(\d+)$/.exec(location.hash);return m?+m[1]:null};
  if(o.hash!==false)addEventListener('hashchange',()=>{const h=fromHash();if(h!==null)ctl.go(h,false)});
  ctl.start=()=>{const h=o.hash!==false?fromHash():null;ctl.go(h===null?0:h,false)};
  return ctl;
};

/* ---------- 公式面板（KaTeX → MathML） ---------- */
NV.tex=t=>{if(root.katex){try{return root.katex.renderToString('\\displaystyle '+t,{output:'mathml',throwOnError:false})}catch(e){}}return NV.esc(t)};
NV.formulas=(el,list)=>{el.innerHTML=list.map(t=>`<div>${NV.tex(t)}</div>`).join('')};

/* ---------- 代码面板：Python 风格，注释对齐，实时数值高亮，当前步骤对应的行高亮 ---------- */
// lines: [[代码, 注释?, 是否实时数值?], ...]；以 # 开头的整行代码显示成注释色。hl: 要高亮的行号数组。
// o.kw 关键字正则；o.alignTo 'all'（默认，按所有行对齐注释）| 'commented'（只按带注释的行）；o.maxCol 注释最多从第几列开始；
// o.minPad 代码和注释之间最少几个空格（默认 1）；o.cmCls(i) 给第 i 行整行注释额外加的 class（例如 ' lv'）
NV.KW=/\b(import|from|as|def|return|for|in|range|zip|if|else|elif|while|class|lambda|None|True|False|and|or|not)\b/g;
NV.code=(el,lines,hl=[],o={})=>{
  const kw=o.kw||NV.KW,src=o.alignTo==='commented'?lines.filter(l=>l[1]):lines;
  const w=Math.min(o.maxCol||1e9,Math.max(0,...src.map(l=>l[0].length)))+2,minPad=o.minPad||1;
  el.innerHTML=lines.map(([c,cm,live],i)=>{
    const iscm=c.trim().startsWith('#'),pad=cm?' '.repeat(Math.max(minPad,w-c.length)):'';
    const code=iscm?`<span class="cm${o.cmCls?o.cmCls(i):''}">${NV.esc(c)}</span>`:NV.esc(c).replace(kw,'<span class="kw">$1</span>');
    return `<span class="ln${hl.includes(i)?' hl':''}">${code}${pad}${cm?`<span class="${live?'lv':'cm'}">${NV.esc(cm)}</span>`:''}</span>`;
  }).join('');
};

/* ---------- 零件回扣：右侧面板里的“这些零件在哪一层学过” ---------- */
// items: [{href, title, why}]
NV.backHTML=(items,head='用到的旧零件')=>items&&items.length?`<div class="back"><p class="bh">${NV.esc(head)}</p>${items.map(b=>`<p class="bi"><a href="${NV.esc(b.href)}">${NV.esc(b.title)} →</a><span>${NV.esc(b.why||'')}</span></p>`).join('')}</div>`:'';

root.NV=NV;
})(typeof window!=='undefined'?window:this);
