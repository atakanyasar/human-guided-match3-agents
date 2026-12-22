// Read-only Human Data browser. Every value from the API is written with textContent or as an
// attribute of created elements; no HTML is built from data.
const $=id=>document.getElementById(id);
const node=(tag,text,cls)=>{const e=document.createElement(tag);if(text!==undefined&&text!==null)e.textContent=String(text);if(cls)e.className=cls;return e;};
const SVG='http://www.w3.org/2000/svg';
const svg=(tag,attrs)=>{const e=document.createElementNS(SVG,tag);for(const[k,v]of Object.entries(attrs||{}))e.setAttribute(k,String(v));return e;};
const ASSETS=new Set(['birdhouse','blue','bomb','cabinet','chalice','color','coral','crate','gold','ice','ivy','lantern','mint','magic-orb','owl','propeller','purple','rocket-h','rocket-v','stone','turtle','vase','column']);
const TAG_TEXT={'case':'dataset case','duplicate':'duplicate','unmeasured':'unmeasured','excluded':'excluded level','no-reason':'no reason','not-in-dataset':'not in dataset','strategic-observation':'strategic observation','actionless':'no preferred move','old-schema':'old schema'};
const COLOR={human:'#ff8a1f',model:'#19c3d8',focus:'#b44dff'};
let index=null,filtered=[],current=null,detail=null,focus=null;

async function get(url){const r=await fetch(url);const v=await r.json();if(!r.ok||v.ok===false)throw Error(v.message||'Request failed');return v;}
const pt=p=>`r${p[0]} c${p[1]}`;
const actionText=a=>!a?'—':a.type==='activate'?`Activate ${pt(a.at)}`:`Swap ${pt(a.from)} ↔ ${pt(a.to)}`;
const same=(a,b)=>!!a&&!!b&&JSON.stringify(a)===JSON.stringify(b);
const roundLabel=n=>index?.rounds.find(r=>r.round===n)?.label||`Round ${n??"—"}`;
const roundValue=()=>$('f-round').value===''?null:Number($('f-round').value);

function modelOf(rec){const r=rec.rounds&&rec.rounds[String(roundValue())];return r||null;}
function modelClass(rec){if(!rec.caseId)return null;const m=modelOf(rec);if(!m||m.status!=='answered')return'noanswer';return m.selected?'selected':m.considered?'considered':'missed';}

function readHash(){const p=new URLSearchParams(location.hash.slice(1));return{id:p.get('id'),round:p.get('round')};}
function writeHash(){const p=new URLSearchParams();if(current)p.set('id',current);if(roundValue()!==null)p.set('round',roundValue());history.replaceState(null,'','#'+p.toString());}

async function load(){
  $('message').textContent='Loading saved human records…';
  try{
    index=await get('/api/human-data');
    const level=$('f-level'),keep=level.value;level.replaceChildren(node('option','All levels'));level.firstChild.value='';
    for(const l of index.levels){const o=node('option',l);o.value=l;level.append(o);}level.value=keep;
    const hash=readHash(),round=$('f-round');round.replaceChildren();
    for(const r of index.rounds){const o=node('option',`${roundLabel(r.round)}${r.round===index.bestRound?' (best)':''}${r.total?` · ${r.answered??r.total}/${r.total} answered · selected ${r.selected}, strong ${r.strongSelected}/${r.strongTotal}`:''}`);o.value=r.round;round.append(o);}
    if(!index.rounds.length){const o=node('option','No saved rounds');o.value='';round.append(o);}
    round.value=hash.round!==null&&index.rounds.some(r=>String(r.round)===hash.round)?hash.round:(index.bestRound??'');
    const cases=index.records.filter(r=>r.caseId).length;
    $('message').textContent=`${index.records.length} records (${cases} dataset cases). Manifest: ${index.manifest||'missing'} · Rounds: ${index.iteration||'missing'}.`;
    applyFilters(hash.id);
  }catch(e){$('message').textContent=e.message;}
}

function applyFilters(prefer){
  if(!index)return;
  const level=$('f-level').value,q=$('f-search').value.trim().toLowerCase(),tag=$('f-tag').value,model=$('f-model').value,strong=$('f-strong').checked;
  filtered=index.records.filter(r=>(!level||r.level===level)&&(!tag||r.tags.includes(tag))&&(!strong||r.strong)&&(!q||(r.preview||'').toLowerCase().includes(q)||(r.id||'').includes(q))&&(!model||modelClass(r)===model));
  renderList();
  const target=prefer&&filtered.some(r=>r.id===prefer)?prefer:filtered.some(r=>r.id===current)?current:filtered[0]?.id;
  if(target)select(target);else{current=null;$('detail').hidden=true;$('empty').hidden=false;$('empty').textContent='No record matches these filters.';}
}

function badge(text,cls){return node('span',text,'badge '+cls);}
function renderList(){
  const list=$('list');list.replaceChildren();
  for(const r of filtered){
    const li=node('li');li.dataset.id=r.id;li.setAttribute('role','option');li.setAttribute('aria-selected',String(r.id===current));li.tabIndex=-1;
    const row=node('div',undefined,'row1');row.append(node('span',`${r.level||'unknown level'} · step ${r.step??'—'}`),node('span',r.caseId||(r.kind==='observation'?'obs':''),'muted'));
    const tags=node('div');if(r.strong)tags.append(badge('strong','strong'));for(const t of r.tags)if(t!=='case')tags.append(badge(TAG_TEXT[t]||t,t));
    const m=modelClass(r);if(m)tags.append(badge(m==='selected'?'model selected':m==='considered'?'model considered':m==='missed'?'model missed':'no answer',m==='selected'?'sel':m==='noanswer'?'no-reason':m==='missed'?'miss':'case'));
    li.append(row,tags,node('div',r.preview||'(no reason saved)','preview'));li.onclick=()=>select(r.id);list.append(li);
  }
  const strongN=filtered.filter(r=>r.strong).length;$('count').textContent=`${filtered.length} shown · ${strongN} strong`;
}

async function select(id){
  current=id;focus=null;writeHash();
  for(const li of $('list').children)li.setAttribute('aria-selected',String(li.dataset.id===id));
  $('list').querySelector('[aria-selected=true]')?.scrollIntoView({block:'nearest'});
  const round=roundValue();
  try{
    const value=await get(`/api/human-data?id=${encodeURIComponent(id)}${round!==null?`&round=${round}`:''}`);
    if(current!==id)return;detail=value;renderDetail();
  }catch(e){$('message').textContent=e.message;}
}

function move(delta){const i=filtered.findIndex(r=>r.id===current);const next=filtered[i+delta];if(next)select(next.id);}

function kv(dl,pairs){dl.replaceChildren();for(const[k,v]of pairs){if(v===undefined||v===null||v==='')continue;const d=node('div');d.append(node('dt',k),node('dd',v));dl.append(d);}}

function renderDetail(){
  const d=detail;$('empty').hidden=true;$('detail').hidden=false;
  $('d-title').textContent=d.kind==='observation'?`Strategic observation · ${d.level||''} · step ${d.step??'—'}`:`${d.levelName||d.level||'Unknown level'} · decision before step ${d.step}`;
  const tags=$('d-tags');tags.replaceChildren();if(d.strong)tags.append(badge('strong opportunity','strong'));for(const t of d.tags)tags.append(badge(TAG_TEXT[t]||t,t));
  kv($('d-meta'),[['Level',d.level],['Seed',d.seed],['Step (zero-based)',d.step],['Episode',d.episode],['Record id',d.id],['Dataset case',d.caseId],['Reason type',d.reasonType],['Strong evidence',d.strongEvidence],['Legal actions saved',d.legalActionCount||null],['Dataset note',d.datasetError],['Source',d.source||d.context?.initiatedBy],['Game log',d.gameLog||d.context?.sourceGameLog],['Board taken from',d.observationFrom]]);
  $('d-action').textContent=d.action?`Human move: ${actionText(d.action)}`:'No preferred move recorded';
  $('d-original').textContent=d.humanOriginal||'(No reason saved.)';
  const expanded=d.rationale&&d.rationale!==d.humanOriginal;$('d-expanded-wrap').hidden=!expanded;$('d-expanded').textContent=expanded?d.rationale:'';
  $('d-strategy-wrap').hidden=!d.strategy;$('d-strategy').textContent=d.strategy||'';
  const reasons=d.selectedReasons||[];$('d-reasons-wrap').hidden=!reasons.length;$('d-reasons').replaceChildren(...reasons.map(r=>node('li',r)));
  renderGoals();renderModel();renderBoard();
}

function renderGoals(){
  const o=detail.observation,box=$('d-goals');box.replaceChildren();
  $('d-moves').textContent=o&&o.moves!==undefined?`${o.moves} moves left`:'';
  if(!o||!Array.isArray(o.goals)||!o.goals.length){box.append(node('p','No goals saved.','muted'));return;}
  for(const g of o.goals){
    const left=Math.max(0,(g.target||0)-(g.cleared||0)),row=node('div',undefined,'hd-goal'+(left===0?' done':''));
    const img=node('img');if(ASSETS.has(g.type)){img.src=`assets/${g.type}.svg`;img.alt='';}else img.hidden=true;
    row.append(img,node('span',g.type),node('b',left===0?'done':`${left} left`));row.title=`${g.cleared}/${g.target} cleared`;box.append(row);
  }
}

function renderModel(){
  const d=detail,panel=$('model-panel');panel.hidden=!d.caseId;if(!d.caseId)return;
  const m=d.model;$('m-candidates').replaceChildren();$('m-checks').replaceChildren();
  if(!m){$('m-status').textContent=`${roundLabel(d.round)}`;$('m-summary').textContent=d.modelMissing||'No saved answer.';$('m-rationale').hidden=true;$('m-checks-wrap').hidden=true;return;}
  $('m-status').textContent=`${roundLabel(m.round)} · ${m.status||'unknown'}`;
  if(m.status!=='answered'){$('m-summary').textContent=`No model answer in this round${m.error?`: ${m.error}`:''}.`;$('m-rationale').hidden=true;$('m-checks-wrap').hidden=true;return;}
  $('m-summary').textContent=`Selected ${actionText(m.chosenAction)}${m.chosenActionId!==null?` (action ${m.chosenActionId})`:''}. ${m.selected?'Same as the human move.':m.considered?'The human move was considered but not selected.':'The human move was not among the considered candidates.'}${m.legalActionCount?` ${m.legalActionCount} legal actions in the prompt.`:''}`;
  $('m-rationale').hidden=!m.rationale;$('m-rationale').textContent=m.rationale||'';
  for(const c of m.candidates){
    const li=node('li');li.setAttribute('aria-pressed','false');li.tabIndex=0;
    const head=node('div',undefined,'head');head.append(node('span',`#${c.actionId}`),node('span',actionText(c.action)));
    if(c.chosen)head.append(badge('model selected','sel'));if(c.human)head.append(badge('human move','strong'));
    li.append(head,node('div',c.reason||'(no reason)','reason'));
    const toggle=()=>{focus=focus===c?null:c;for(const x of $('m-candidates').children)x.setAttribute('aria-pressed','false');if(focus)li.setAttribute('aria-pressed','true');renderBoard();};
    li.onclick=toggle;li.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();toggle();}};
    $('m-candidates').append(li);
  }
  if(!m.candidates.length)$('m-candidates').append(node('li','No candidates saved in this round file.','muted'));
  $('m-checks-wrap').hidden=!m.strategyChecks.length;
  for(const c of m.strategyChecks){const tr=node('tr');for(const v of [c.id,c.fit,c.actionId,c.alternativeId,c.evidence])tr.append(node('td',v??'—'));$('m-checks').append(tr);}
}

function cellAsset(cell,o){
  if(cell.special)return cell.special;
  if(cell.item==='turtle')return'turtle';
  if(cell.obstacle){const k=cell.obstacle,n=cell.layers;
    if(k==='stone')return n>=3?'stone':n===2?'stone-cracked':'stone-broken';
    if(k==='crate')return n>=2?'crate':'crate-damaged';
    if(k==='magic-orb')return n>=2?'orb-curtain':'magic-orb';if(k==='magic-orb-empty')return'orb-empty';
    if(['vase','lantern','birdhouse','column'].includes(k))return k;return null;}
  if(cell.tile)return cell.tile;return null;
}

function renderBoard(){
  const wrap=$('board-wrap'),o=detail.observation;wrap.replaceChildren();
  if(!o||!Array.isArray(o.grid)||!o.grid.length){wrap.append(node('p','No saved board for this record.','muted'));$('board-note').textContent='';return;}
  const H=o.grid.length,W=Math.max(...o.grid.map(r=>r.length));
  const pct=(v,n)=>`${v/n*100}%`;
  const top=node('div',undefined,'hd-axis');const left=node('div',undefined,'hd-axis');
  for(let c=0;c<W;c++){const s=node('span',c);Object.assign(s.style,{left:pct(c,W),width:pct(1,W),top:'0',bottom:'0'});top.append(s);}
  for(let r=0;r<H;r++){const s=node('span',r);Object.assign(s.style,{top:pct(r,H),height:pct(1,H),left:'0',right:'0'});left.append(s);}
  const board=node('div',undefined,'hd-board');board.style.aspectRatio=`${W}/${H}`;
  const cabinetCells=new Set(),ice=o.overlayType==='ice',ivy=(o.goals||[]).some(g=>g.type==='ivy');
  for(const cells of Object.values(o.cabinets||{}))if(Array.isArray(cells))for(const p of cells)cabinetCells.add(`${p[0]},${p[1]}`);
  o.grid.forEach((row,r)=>row.forEach((cell,c)=>{
    const el=node('div',undefined,'hd-cell'),inner=node('div',undefined,'in');el.append(inner);
    Object.assign(el.style,{left:pct(c,W),top:pct(r,H),width:pct(1,W),height:pct(1,H)});
    if((r+c)%2)el.classList.add('alt');
    let label=`r${r} c${c}`;
    if(o.absent?.[r]?.[c]){el.classList.add('hole');label+=': hole';}
    else if(!cell||cell.covered){el.classList.add('curtain');label+=': covered';}
    else{
      if(cell.grass){el.classList.add(ice?'ice':'grass');if(cell.grass===1)el.classList.add('g1');label+=`, ${ice?'ice':ivy?'ivy':'grass'} ${cell.grass}`;}
      if(cell.obstacle){el.classList.add('obstacle');label=`r${r} c${c}: ${cell.obstacle} ${cell.layers}${label.slice(`r${r} c${c}`.length)}`;}
      if(cell.obstacle==='cabinet'&&cabinetCells.has(`${r},${c}`)){inner.style.background='transparent';}
      else{const a=cellAsset(cell,o);
        if(a){const img=node('img');img.src=`assets/${a}.svg`;img.alt='';inner.append(img);if(!cell.obstacle)label=`r${r} c${c}: ${a}${label.slice(`r${r} c${c}`.length)}`;}
        else if(cell.obstacle)inner.append(node('span',cell.obstacle,'unknown'));
        if(cell.obstacle&&cell.layers>1&&!['stone','crate','magic-orb'].includes(cell.obstacle))inner.append(node('span',cell.layers,'layers'));}
      if(cell.chain){el.classList.add('chain');label+=`, chain ${cell.chain}`;}
    }
    el.title=label;board.append(el);
  }));
  for(const[id,cells]of Object.entries(o.cabinets||{})){
    if(!Array.isArray(cells)||!cells.length)continue;
    const rs=cells.map(p=>p[0]),cs=cells.map(p=>p[1]),r0=Math.min(...rs),c0=Math.min(...cs),r1=Math.max(...rs),c1=Math.max(...cs);
    const layers=o.grid[r0]?.[c0]?.layers;if(!layers)continue;  // removed cabinet: nothing left to draw
    const el=node('div',undefined,'hd-cabinet');Object.assign(el.style,{left:pct(c0,W),top:pct(r0,H),width:pct(c1-c0+1,W),height:pct(r1-r0+1,H)});
    const inner=node('div',undefined,'in');inner.append(node('span',layers,'count'));el.append(inner);el.title=`${id}: ${layers} hits left`;board.append(el);
  }
  const overlay=svg('svg',{class:'hd-overlay',viewBox:`0 0 ${W} ${H}`,preserveAspectRatio:'none'});
  const defs=svg('defs');for(const[k,col]of Object.entries(COLOR)){const m=svg('marker',{id:`arrow-${k}`,viewBox:'0 0 10 10',refX:8,refY:5,markerWidth:4,markerHeight:4,orient:'auto-start-reverse'});m.append(svg('path',{d:'M0,0 L10,5 L0,10 z',fill:col}));defs.append(m);}overlay.append(defs);
  const draw=(a,kind,offset)=>{if(!a)return;const col=COLOR[kind],dash=kind==='focus'?'0.12 0.08':'';
    if(a.type==='activate'){const[r,c]=a.at;overlay.append(svg('circle',{cx:c+.5,cy:r+.5,r:.36-offset*.4,fill:'none',stroke:col,'stroke-width':.09,'stroke-dasharray':dash}));return;}
    const[r0,c0]=a.from,[r1,c1]=a.to,dx=c1-c0,dy=r1-r0,nx=-dy*offset,ny=dx*offset;
    overlay.append(svg('rect',{x:Math.min(c0,c1)+.06,y:Math.min(r0,r1)+.06,width:Math.abs(dx)+.88,height:Math.abs(dy)+.88,rx:.18,fill:'none',stroke:col,'stroke-width':.06,'stroke-dasharray':dash,opacity:.9}));
    overlay.append(svg('line',{x1:c0+.5+dx*.18+nx,y1:r0+.5+dy*.18+ny,x2:c1+.5-dx*.18+nx,y2:r1+.5-dy*.18+ny,stroke:col,'stroke-width':.11,'stroke-linecap':'round','stroke-dasharray':dash,'marker-start':`url(#arrow-${kind})`,'marker-end':`url(#arrow-${kind})`}));};
  const m=detail.model&&detail.model.status==='answered'?detail.model:null;
  draw(detail.action,'human',m&&same(m.chosenAction,detail.action)?-.12:0);
  if(m)draw(m.chosenAction,'model',same(m.chosenAction,detail.action)?.12:0);
  if(focus)draw(focus.action,'focus',.0);
  board.append(overlay);
  wrap.append(node('div'),top,left,board);
  const notes=[];if(!detail.action)notes.push('No human move recorded for this observation.');if(detail.caseId&&!m)notes.push('No saved model answer for this round.');if(focus&&!focus.action)notes.push('The highlighted candidate has no saved action.');
  $('board-note').textContent=notes.join(' ')+(notes.length?' ':'')+'Drawn from the saved compact observation (no engine replay).';
}

for(const id of ['f-level','f-tag','f-model','f-strong'])$(id).addEventListener('change',()=>applyFilters());
$('f-round').addEventListener('change',()=>{writeHash();applyFilters();if(current)select(current);});
let searchTimer;$('f-search').addEventListener('input',()=>{clearTimeout(searchTimer);searchTimer=setTimeout(()=>applyFilters(),150);});
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);$('refresh').onclick=load;
document.addEventListener('keydown',e=>{if(['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;if(e.key==='ArrowDown'||e.key==='j'){e.preventDefault();move(1);}if(e.key==='ArrowUp'||e.key==='k'){e.preventDefault();move(-1);}});
load();
