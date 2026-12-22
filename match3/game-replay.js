'use strict';
const $=id=>document.getElementById(id);
const node=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=String(text);if(cls)e.className=cls;return e;};
const svg=(tag,attrs)=>{const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);return e;};
const names={'baseline':'Mechanics-only baseline','v2.24':'V2.24 · Strategy memory + tools','action-only':'Action only','action-plus-rationale':'Action + rationale'};
let current=null,position=0,timer=null,request=0;
async function get(url){const r=await fetch(url);const d=await r.json();if(!r.ok)throw Error(d.message||'Request failed');return d;}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play';}
function maximum(){return current?Math.max(...current.games.map(g=>g.moves)):0;}
function jump(n){position=Math.max(0,Math.min(maximum(),n));render();}
function asset(c){if(c.special)return c.special;if(c.item)return c.item;if(c.obstacle==='stone')return c.layers>=3?'stone':c.layers===2?'stone-cracked':'stone-broken';if(c.obstacle==='crate')return c.layers>=2?'crate':'crate-damaged';return c.obstacle||c.tile;}
function board(o,action){
 const h=o.grid.length,w=o.grid[0].length,b=node('div',undefined,'hd-board game-board');b.style.aspectRatio=w+'/'+h;
 const pct=(n,total)=>100*n/total+'%', ice=o.overlayType==='ice';
 const cabinets=o.cabinets||{}, cells=new Set(Object.values(cabinets).flat().map(p=>p.join(',')));
 const rect=(e,r,c,rs=1,cs=1)=>Object.assign(e.style,{top:pct(r,h),left:pct(c,w),height:pct(rs,h),width:pct(cs,w)});
 o.grid.forEach((row,r)=>row.forEach((c,x)=>{
  const el=node('div',undefined,'hd-cell'+((r+x)%2?' alt':'')),inner=node('div',undefined,'in');el.append(inner);rect(el,r,x);el.title='r'+r+' c'+x;
  if(o.absent?.[r]?.[x])el.classList.add('hole');
  else if(c.covered)el.classList.add('curtain');
  else{
   if(c.grass){el.classList.add(ice?'ice':'grass');if(c.grass===1)el.classList.add('g1');}
   if(c.chain)el.classList.add('chain');
   if(c.obstacle)el.classList.add('obstacle');
   if(c.obstacle==='cabinet'&&cells.has(r+','+x))inner.style.background='transparent';
   else {const a=asset(c);if(a){const i=node('img');i.src='assets/'+a+'.svg';i.alt=a;inner.append(i);}
    if(c.layers>1)inner.append(node('span',c.layers,'layers'));}
  } b.append(el);
 }));
 for(const coords of Object.values(cabinets)){
  if(!coords.length)continue;const rs=coords.map(p=>p[0]),cs=coords.map(p=>p[1]),r=Math.min(...rs),c=Math.min(...cs),layers=o.grid[r][c].layers;
  if(o.grid[r][c].obstacle!=='cabinet'||!layers)continue;
  const box=node('div',undefined,'hd-cabinet'),inside=node('div',undefined,'in');rect(box,r,c,Math.max(...rs)-r+1,Math.max(...cs)-c+1);inside.append(node('span',layers,'count'));box.append(inside);b.append(box);
 }
 if(action){const overlay=svg('svg',{class:'hd-overlay',viewBox:'0 0 '+w+' '+h,preserveAspectRatio:'none'}),color='#ffda48';
  const pts=action.type==='activate'?[action.at]:[action.from,action.to];
  for(const [r,c] of pts)overlay.append(svg('rect',{x:c+.05,y:r+.05,width:.9,height:.9,rx:.12,fill:'none',stroke:color,'stroke-width':.09}));
  if(pts.length===2){const [a,z]=pts;overlay.append(svg('line',{x1:a[1]+.5,y1:a[0]+.5,x2:z[1]+.5,y2:z[0]+.5,stroke:color,'stroke-width':.1}));}
  b.append(overlay);}
 return b;
}
function actionText(a){if(!a)return '';return a.type==='activate'?'Activate ('+a.at.join(', ')+')':'Swap ('+a.from.join(', ')+') ↔ ('+a.to.join(', ')+')';}
function render(){
 if(!current)return;$('step').max=maximum();$('step').value=position;$('position').textContent='After move '+position+' / '+maximum();$('prev').disabled=position===0;$('next').disabled=position===maximum();
 const host=$('games');host.replaceChildren();
 for(const g of current.games){
  const count=Math.min(position,g.moves),frame=g.frames[count-1],next=g.frames[count],o=frame?frame.after:g.initial;
  const card=node('section',undefined,'panel'),head=node('div',undefined,'game-head');head.append(node('h2',names[g.arm]||g.arm),node('span','✓ Replay verified','verified'));card.append(head);
  card.append(node('div',count+' / '+g.moves+' moves · '+o.moves+' left · '+(count===g.moves?g.status:'playing'),'game-stats'));
  const goals=node('div',undefined,'game-goals');
  for(const goal of o.goals){const el=node('span',undefined,'game-goal'+(goal.cleared===goal.target?' done':'')),im=node('img');im.src='assets/'+goal.type+'.svg';im.alt=goal.type;el.append(im,node('b',goal.cleared+'/'+goal.target));goals.append(el);}card.append(goals,board(o,next?.action));
  card.append(node('p',next?'Next move: '+actionText(next.action):'Final board · '+g.status,'move-line'));
  card.append(node('p',next?.rationale||'','game-reason'));host.append(card);
 }
 if(position===maximum())stop();
}
async function select(){stop();const id=++request;$('status').textContent='Replaying recorded moves in engine…';try{const d=await get('/api/llm-game-replay?pair='+encodeURIComponent($('pair').value));if(id!==request)return;current=d;position=0;$('status').textContent='All recorded actions, intermediate boards and final outcomes match the current engine.';render();}catch(e){if(id===request){current=null;$('games').replaceChildren();$('status').textContent=e.message;}}}
$('prev').onclick=()=>{stop();jump(position-1);};$('next').onclick=()=>{stop();jump(position+1);};$('end').onclick=()=>jump(maximum());$('step').oninput=()=>{stop();jump(Number($('step').value));};$('play').onclick=()=>{if(timer){stop();return;}if(position===maximum())jump(0);$('play').textContent='Pause';timer=setInterval(()=>jump(position+1),900);};$('pair').onchange=select;
get('/api/llm-game-replay').then(d=>{for(const p of d.pairs){const o=node('option',p.level+' · '+p.seed+' · '+p.games.map(g=>g.moves??'—').join(' vs ')+' moves');o.value=p.id;$('pair').append(o);}if(d.pairs.length)select();}).catch(e=>$('status').textContent=e.message);
