import {RobotScene} from './scene.js';

const $=id=>document.getElementById(id);
const poses={x90:'向 −Y 侧倒','x-90':'向 +Y 侧倒',y90:'向 +X 侧倒','y-90':'向 −X 侧倒'};
const parts={toe:'杆端',base_link:'底座',link1:'下杆',link2:'上杆'};
const teal='#008b79',orange='#e37030';
const labels={ppo_imu_attitude500:'IMU 姿态',ppo_imu_response500:'基础 IMU'};
let scene,runs,stats,clip,index=0,method='ppo',mode='angle',request=0,playing=false,lastTick,playMs;
const query=async url=>{
  const res=await fetch(url);
  if(!res.ok) throw Error(`${res.status} · 数据暂不可用`);
  return url==='/mesh'?res.arrayBuffer():res.json();
};
function report(err) {
  $('error').textContent=`加载失败：${err.message}`;
  $('error').hidden=false;
  $('loading').hidden=true;
}
window.addEventListener('unhandledrejection',e=>report(e.reason));
function icon(name){return `<i data-lucide="${name}"></i>`;}
function icons(){lucide.createIcons();}
function choose(el,values,current) {
  el.replaceChildren(...values.map(([key,title])=>new Option(title,key)));
  if(values.some(([key])=>key===current)) el.value=current;
}
function updateSeeds(preferred) {
  const samples=stats.samples.filter(s=>s.pose===$('pose').value);
  const options=samples.map(s=>[s.seed,s.seed+(!runs[$('run').value].historical&&s.success==='1'?' · 成功':'')]);
  if(!options.length) options.push(['10046','10046']);
  choose($('seed'),options,preferred||samples.find(s=>s.success==='1')?.seed);
}
async function listRuns(){
  runs=await query('/runs');
  const available=Object.entries(runs).filter(([,r])=>r.ready||!$('analysis').hidden);
  const preferred=available.find(([,r])=>!r.historical)?.[0]||'ppo_imu_attitude500';
  choose($('run'),available.map(([id,r])=>[id,`${labels[id]||id} · ${r.inputs} 维${r.ready?'':' · 训练中'}`]),$('run').value||preferred);
  if(!available.length) throw Error('没有可用的策略');
}
async function changeRun(){
  const run=$('run').value;
  const data=await query(`/metrics?run=${encodeURIComponent(run)}`);
  if(run!==$('run').value) return;
  stats=data;
  if(!$('analysis').hidden) return analytics();
  updateSeeds($('seed').value);
  await load();
}
async function load(){
  pause();
  const id=++request;
  $('loading').hidden=false;
  $('error').hidden=true;
  $('player').classList.add('busy');
  const params=new URLSearchParams({run:$('run').value,pose:$('pose').value,seed:$('seed').value,method});
  try {
    const next=await query(`/replay?${params}`);
    if(id!==request) return;
    clip=next;
    scene.trajectory(clip.frames);
    $('time').max=clip.frames.length-1;
    $('poseTitle').textContent=poses[$('pose').value];
    $('result').textContent=clip.success?'翻身成功':'未站稳';
    $('result').classList.toggle('ok',clip.success);
    $('best').textContent=`最小倾角 ${clip.best.toFixed(2)}°`;
    events();
    seek(0);
  } finally {
    if(id===request){$('loading').hidden=true;$('player').classList.remove('busy');}
  }
}
function events(){
  const el=$('events');
  el.replaceChildren();
  const entries=[];
  for(const [name,title] of Object.entries(parts)) {
    const i=clip.frames.findIndex(f=>f.hits.some(h=>h[0]===name));
    if(i>=0) entries.push([i,title+'接地']);
  }
  const cross=clip.frames.findIndex(f=>f.tilt<90);
  if(cross>=0) entries.push([cross,'越过水平']);
  if(clip.success) entries.push([clip.frames.length-1,'站稳判定']);
  for(const [i,title] of entries.sort((a,b)=>a[0]-b[0])) {
    const b=document.createElement('button');
    b.innerHTML=`<b>${(clip.frames[i].ms/1000).toFixed(2)}s</b>${title}`;
    b.onclick=()=>seek(i); el.append(b);
  }
}

function plot(canvas,series,min,max,cursor,labels=false){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!h) return;
  const ratio=window.devicePixelRatio||1;
  canvas.width=w*ratio; canvas.height=h*ratio;
  const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);
  const left=labels?42:3,right=w-5,top=8,bottom=h-(labels?23:7);
  const x=i=>left+(right-left)*i/Math.max(1,series[0].data.length-1);
  const y=v=>bottom-(bottom-top)*(v-min)/(max-min||1);
  ctx.font='11px Arial';ctx.fillStyle='#617485';
  for(let n=0;n<=4;n++) {
    const val=min+(max-min)*n/4;
    ctx.fillStyle='#e6ebee'; ctx.fillRect(left,y(val),right-left,1);
    if(labels){ctx.fillStyle='#627282';ctx.fillText(val.toFixed(1),1,y(val)+3);}
  }
  if(canvas.id==='tiltPlot') {
    ctx.fillStyle='#dbf3ec';ctx.fillRect(left,y(15),right-left,bottom-y(15));
  }
  for(const {data,color,dash} of series){
    ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=1.8;ctx.setLineDash(dash?[4,3]:[]);
    data.forEach((v,i)=>ctx.lineTo(x(i),y(v)));ctx.stroke();
  }
  if(cursor!==null){
    ctx.fillStyle='#243e50';ctx.fillRect(x(cursor),top,1,bottom-top);
    ctx.beginPath();ctx.arc(x(cursor),y(series[0].data[cursor]),3.5,0,Math.PI*2);ctx.fill();
    canvas.onclick=event=>seek(Math.round((event.offsetX-left)/(right-left)*(clip.frames.length-1)));
  }else if(stats.steps.length){
    ctx.fillText(stats.steps[0],left,h-3);
    ctx.textAlign='right';ctx.fillText(stats.steps.at(-1)+' steps',right,h-3);
  }
}
function traces(){
  if(!clip||$('player').hidden)return;
  const frames=clip.frames;
  plot($('tiltPlot'),[{data:frames.map(f=>f.tilt),color:teal}],0,180,index);
  const angle=mode==='angle';
  const bound=angle?125:clip.torque_limit_nm*1.08;
  for(const axis of [0,1]){
    const lines=[{data:frames.map(f=>f[mode][axis]),color:axis?orange:teal}];
    if(angle)lines.push({data:frames.map(f=>f.target[axis]),color:'#8a99aa',dash:true});
    plot($('axis'+axis),lines,-bound,bound,index);
    const f=frames[index];
    $('read'+axis).textContent=angle?`${f.angle[axis].toFixed(1)}° / ${f.target[axis].toFixed(1)}°`:`${f.torque[axis].toFixed(4)} N·m`;
  }
  $('legend').textContent=angle?'实线为当前位置，虚线为目标位置':`力矩上限 ±${clip.torque_limit_nm.toFixed(3)} N·m`;
}
function show(i){
  index=i;
  const f=clip.frames[index];
  scene.show(f);
  $('time').value=index;
  $('clock').textContent=`${(f.ms/1000).toFixed(2)} / ${(clip.frames.at(-1).ms/1000).toFixed(2)} s`;
  $('frameNo').textContent=`FRAME  ${String(index+1).padStart(3,'0')} / ${clip.frames.length}`;
  $('tilt').textContent=f.tilt.toFixed(2)+'°';
  const names=[...new Set(f.hits.map(hit=>parts[hit[0]]))];
  $('contact').textContent=names.length?`${names.join('、')}接地 · ${f.hits.reduce((s,h)=>s+h[4],0).toFixed(2)} N`:'无接触';
  $('imu').innerHTML=[['欧拉角','°','rpy'],['比力','m/s²','accel'],['角速度','rad/s','gyro']].map(([title,unit,key])=>
    `<tr><td>${title} <small>${unit}</small></td>${f[key].map(n=>`<td>${n.toFixed(2)}</td>`).join('')}</tr>`).join('');
  traces();
}
function pause(){
  if(!playing)return;
  cancelAnimationFrame(playing); playing=false; $('play').innerHTML=icon('play');icons();
}
function seek(i){
  pause();if(clip)show(Math.max(0,Math.min(clip.frames.length-1,i)));
}
function tick(now){
  playMs+=(now-lastTick)*Number($('speed').value);lastTick=now;
  const end=clip.frames.at(-1).ms;
  if(playMs>=end){
    if(!$('loop').classList.contains('active'))return seek(clip.frames.length-1);
    playMs%=end;
  }
  const i=Math.floor(playMs/clip.frames[1].ms);
  if(i!==index) show(i);
  playing=requestAnimationFrame(tick);
}
function toggle(){
  if(!clip||!$('loading').hidden)return;
  if(playing)return pause();
  if(index===clip.frames.length-1)show(0);
  playMs=clip.frames[index].ms;lastTick=performance.now();
  $('play').innerHTML=icon('pause');icons();playing=requestAnimationFrame(tick);
}

function analytics(){
  const s=stats;
  const hits=s.samples.filter(r=>r.success==='1').length;
  const scope=runs[$('run').value].historical?'历史侧放':'受推侧倒';
  $('testScore').textContent=s.samples.length?`${scope} · ${hits} / ${s.samples.length} 成功`:'等待评估';
  $('totals').innerHTML=[['训练步数',(s.steps.at(-1)||0).toLocaleString()],['训练回合',s.episodes],
    ['平均奖励',s.rewards.at(-1)?.toFixed(3)??'—'],['采样速度',s.fps+' fps']].map(([k,v])=>`<div>${k}<strong>${v}</strong></div>`).join('');
  plot($('rewardPlot'),[{data:s.rewards,color:teal}],Math.floor(Math.min(...s.rewards,0)),Math.ceil(Math.max(...s.rewards,0)),null,true);
  plot($('successPlot'),[{data:s.success,color:orange}],0,100,null,true);
  $('matrix').replaceChildren();
  for(const [key,title] of Object.entries(poses)){
    const row=document.createElement('div');
    const label=document.createElement('span');label.textContent=title;row.append(label);
    for(const sample of s.samples.filter(r=>r.pose===key)){
      const b=document.createElement('button');
      b.className=sample.success==='1'?'ok':'';
      b.textContent=sample.seed+(sample.success==='1'?' · 成功':' · 未站稳');
      b.onclick=async()=>{ $('pose').value=key; updateSeeds(sample.seed); selectMethod('ppo');await switchTab(false); };
      row.append(b);
    }
    if(row.children.length>1)$('matrix').append(row);
  }
}
function selectMethod(name){
  method=name;
  for(const id of ['ppo','hold'])$(id).classList.toggle('active',id===method);
}
async function switchTab(analysis){
  pause();
  $('player').hidden=analysis;$('analysis').hidden=!analysis;
  document.body.classList.toggle('analyzing',analysis);
  $('trainingTab').classList.toggle('active',analysis);$('replayTab').classList.toggle('active',!analysis);
  await listRuns();await changeRun();
}
async function start(){
  choose($('pose'),Object.entries(poses),'x90');
  $('motors').innerHTML=[0,1].map(n=>`<div class="row motor"><b>A${n}</b><strong id="read${n}"></strong></div><canvas class="plot" id="axis${n}" aria-label="电机 A${n}"></canvas>`).join('');
  icons();
  await listRuns();
  scene=new RobotScene($('world'),await query('/mesh'));
  $('run').onchange=changeRun;
  $('pose').onchange=()=>{updateSeeds();load();};$('seed').onchange=load;
  $('refresh').onclick=async()=>{await listRuns();await changeRun();};
  $('trainingTab').onclick=()=>switchTab(true);$('replayTab').onclick=()=>switchTab(false);
  for(const id of ['ppo','hold'])$(id).onclick=()=>{selectMethod(id);load();};
  for(const id of ['angles','torques'])$(id).onclick=()=>{
    mode=id==='angles'?'angle':'torque';$('angles').classList.toggle('active',id==='angles');
    $('torques').classList.toggle('active',id==='torques'); traces();
  };
  $('play').onclick=toggle;$('restart').onclick=()=>seek(0);
  $('next').onclick=()=>seek(index+1);$('prev').onclick=()=>seek(index-1);
  $('time').oninput=()=>seek(Number($('time').value));
  $('loop').onclick=()=>$('loop').classList.toggle('active');
  $('home').onclick=()=>scene.home();
  $('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():document.querySelector('.viewer').requestFullscreen();
  if(!document.fullscreenEnabled)$('expand').hidden=true;
  for(const [id,key] of [['grid','grid'],['markers','hits'],['track','path']]){
    $(id).onclick=()=>{scene[key].visible=$(id).classList.toggle('active');scene.draw();};
  }
  window.onkeydown=e=>{
    if($('player').hidden||['SELECT','INPUT','BUTTON'].includes(e.target.tagName))return;
    if(e.code==='Space'){e.preventDefault();toggle();}
    if(e.code==='ArrowLeft')seek(index-1);
    if(e.code==='ArrowRight')seek(index+1);
  };
  window.onresize=()=>{if(!stats)return;if($('analysis').hidden)traces();else analytics();};
  await changeRun();
  setInterval(async()=>{if(!$('analysis').hidden){await listRuns();await changeRun();}},5000);
}
start().catch(report);
