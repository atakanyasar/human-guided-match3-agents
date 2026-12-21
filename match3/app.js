const colors=['#ff8f8c','#f2ce6b','#86d9bd','#bfabf0','#83c4f3'];
const $=id=>document.getElementById(id);
let game,sessionId,selected=null,hinted=[],pending=null,hintUsed=false,busy=false,selectedAt;
async function api(path,body){const res=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});const data=await res.json();if(!res.ok)throw Error(data.message||'Server error');return data;}
async function refreshRecords(){try{const data=await api('/api/summary');$('record-count').textContent=`${data.decisions} decisions · ${data.episodes} episodes`;$('storage-status').textContent='Records are saved as JSON files in data/episodes.';}catch(e){$('storage-status').textContent=e.message;}}
let previewIndex=0,agentPlayRoot=null,agentPlayBranch=[];
let reasonOptions=[],rejectionOptions=[],alternativeInputs=[],reasonAnchor=null,reasonLoadId=0;
function renderReasons(){const container=$('reason-options');container.replaceChildren();if(!reasonOptions.length){const empty=document.createElement('p');empty.textContent='Your explanations will appear here after you save a move.';empty.className='small';container.append(empty);}for(const option of reasonOptions){const label=document.createElement('label');label.className='reason-option';const check=document.createElement('input');check.type='checkbox';check.value=option.id;const text=document.createElement('span');text.textContent=option.text;label.append(check,text);container.append(label);}updateReasonChips();}
function updateReasonChips(){const chosen=chosenReasons();const selected=new Set(chosen.map(o=>o.id));$('reason-chips').replaceChildren();$('reason-trigger').firstChild.textContent=`Choose saved reasons (${reasonOptions.length}) `;for(const option of reasonOptions){const chip=document.createElement('button');chip.type='button';chip.className='reason-chip';chip.textContent=(selected.has(option.id)?'✓ ':'')+option.text;chip.setAttribute('aria-pressed',String(selected.has(option.id)));chip.onclick=()=>{const input=[...$('reason-options').querySelectorAll('input')].find(el=>el.value===option.id);if(input)input.checked=!input.checked;updateReasonChips();};$('reason-chips').append(chip);}}

function setReasonMenu(open){$('reason-menu').hidden=!open;$('reason-trigger').setAttribute('aria-expanded',String(open));if(open){const anchor=reasonAnchor||$('reason-trigger').getBoundingClientRect();const menu=$('reason-menu');const width=Math.min(350,window.innerWidth-24);menu.style.width=width+'px';menu.style.left=Math.max(12,Math.min(anchor.left,window.innerWidth-width-12))+'px';menu.style.top=Math.max(12,Math.min(anchor.bottom+5,window.innerHeight-menu.offsetHeight-12))+'px';const input=$('reason-options').querySelector('input');if(input)input.focus({preventScroll:true});}}
$('reason-trigger').onclick=async()=>{reasonAnchor=null;const open=$('reason-menu').hidden;if(open)await loadReasons();if(pending)setReasonMenu(open);};
$('reason-done').onclick=()=>{setReasonMenu(false);$('reason-trigger').focus();};
$('reason-options').onchange=updateReasonChips;
document.addEventListener('pointerdown',e=>{if(!$('reason-picker').contains(e.target))setReasonMenu(false);});
window.addEventListener('resize',()=>setReasonMenu(false));
window.addEventListener('scroll',()=>setReasonMenu(false),true);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&(selected||pending)){e.preventDefault();cancelDecision();}else if(e.key==='Escape'&&!$('reason-menu').hidden){setReasonMenu(false);$('reason-trigger').focus();}});
async function loadReasons(){const request=++reasonLoadId;const selected=new Set(chosenReasons().map(o=>o.id));$('reason-status').textContent='Loading saved reasons…';try{const data=await api('/api/reasons');if(request!==reasonLoadId)return false;reasonOptions=data.options;rejectionOptions=data.rejectionOptions||[];renderReasons();for(const input of $('reason-options').querySelectorAll('input'))input.checked=selected.has(input.value);updateReasonChips();$('reason-status').textContent=`${reasonOptions.length} saved reasons available.`;return true;}catch(e){if(request===reasonLoadId)$('reason-status').textContent='Could not refresh saved reasons. Your existing options remain available; reopen this menu to retry.';return false;}}

function chosenReasons(){const ids=new Set([...$('reason-options').querySelectorAll('input:checked')].map(el=>el.value));return reasonOptions.filter(o=>ids.has(o.id));}
$('save-reason').onclick=async()=>{if(busy)return;const text=$('rationale').value.trim();$('save-reason').disabled=true;try{const result=await api('/api/reasons',{text});const selected=new Set(chosenReasons().map(o=>o.id));if(!reasonOptions.some(o=>o.id===result.option.id))reasonOptions.push(result.option);renderReasons();for(const input of $('reason-options').querySelectorAll('input'))input.checked=selected.has(input.value);updateReasonChips();$('reason-status').textContent='Saved to data/reasons.json. Select this option to use it for the current move.';$('save-confirmation').textContent='Reusable explanation saved to data/reasons.json.';}catch(e){$('reason-status').textContent=e.message;}finally{$('save-reason').disabled=false;}};
const currentState=()=>({...game.observation,...game.outcome,seed:game.seed});
function render(){
 $('agent-back').disabled=busy||!game?.canUndo;
 $('agent-forward').disabled=busy||!!pending||game?.outcome.status!=='playing';
 updateLlmControls();
 $('undo').disabled=busy||!!pending||!!agentPlayBranch.length||!game?.canUndo;
 $('cancel-selection').hidden=!selected&&!pending;$('cancel-selection').disabled=busy;
 const s=currentState();
 if(game.outcome.terminated){
  $('save-confirmation').textContent='Game finished · All confirmed moves saved to data/episodes/'+sessionId+'.json';
 }
$('curtain-progress').hidden=!s.curtain;if(s.curtain){$('curtain-progress').textContent=s.curtain.open?'Stage 2 · Curtain open — clear the revealed obstacles':`Stage 1 · Collect ${s.curtain.required} ${['coral','gold','mint','purple','blue'][s.curtain.color]} tiles to open the curtain · ${s.curtain.collected} / ${s.curtain.required}`;}$('agent-choice').textContent=game.agent?.preferredAction?'Agent suggestion: '+actionLabel(game.agent.preferredAction)+' · score '+game.agent.ranking[0].score+(game.agent.selectionId==='random'?' · Random baseline':'')+(game.agent.decisionSource==='llm'?' · LLM decision':game.agent.decisionSource==='evidence-fallback'?' · evidence fallback (no model call)':''):'';$('activate').disabled=busy||pending!==null||!selected||!s.specials[selected[0]][selected[1]]; $('moves').textContent=s.moves;$('status').textContent={playing:'In progress',won:'Objectives complete!',lost:'No moves left'}[s.status];
 $('board').style.gridTemplateColumns=`repeat(${s.width},minmax(0,1fr))`;$('board').setAttribute('aria-label',`${s.width} by ${s.height} game board`);$('level-description').textContent=game.environment.levelId==='royal-kingdom-64'?'Kingdom 64: shrink 3 columns, clear 34 lanterns and bring 4 turtles to the bottom. 50 moves.':game.environment.levelId==='candy-46-royal'?'Break the 9 chains at the center with power-ups. Open the crate diamond to reach them. Historical Level 46 layout, Royal-style mechanics.':game.environment.levelId==='royal-kingdom-69'?'Kingdom 69 adaptation: clear lanterns, boxes and ivy; release 40 owls. Prototype power-ups and refill apply.':game.environment.levelId==='double-passage'?'Double Passage: open the ivy on both sides, then break 10 vases and 4 two-layer crates. 32 moves.':game.environment.levelId==='chalice-terrace'?'Chalice Terrace: collect 70 chalices from seven 2x2 cabinets (one per hit), break 10 crates and 10 metal boxes (blasts only), then clear the two-layer ice beneath the boxes. 25 moves.':'Clear all obstacle targets. Curtain levels require the displayed color quota first.';
 $('board').replaceChildren();
 s.board.forEach((row,r)=>row.forEach((v,c)=>{const b=document.createElement('button');b.className='tile';if(s.absent?.[r][c]){b.style.visibility='hidden';b.disabled=true;$('board').append(b);return;}if(s.covered?.[r][c]){b.classList.add('curtain-cell');b.disabled=true;b.setAttribute('aria-label',`${r+1}. row, ${c+1}. column, covered by curtain`);$('board').append(b);return;}const special=s.specials[r][c],crate=s.obstacles[r][c],kind=s.obstacleTypes[r][c]||'crate',grass=s.grass[r][c],chain=s.chains[r][c];const art=document.createElement('img');art.src=`assets/${crate?(kind==='stone'?(crate===3?'stone':crate===2?'stone-cracked':'stone-broken'):crate===2?'crate':'crate-damaged'):special||['coral','gold','mint','purple','blue'][v]}.svg`;art.alt='';art.draggable=false;if(crate&&kind==='vase')art.src='assets/vase.svg';if(crate&&kind==='magic-orb-empty')art.src='assets/orb-empty.svg';if(crate&&kind==='magic-orb'){art.src=crate===2?'assets/orb-curtain.svg':'assets/magic-orb.svg';if(crate===1)b.style.background=['#f77','#fd5','#5d8','#b7f','#69f'][(game.environment.tileColors||[0,1,2,3,4])[(r+c)%(game.environment.tileColors||[0,1,2,3,4]).length]];}if(crate&&['lantern','birdhouse'].includes(kind))art.src=`assets/${kind}.svg`;if(s.goals.some(g=>g.type==='ivy')&&grass)art.src='assets/ivy.svg';if(kind==='column'&&crate){const top=r===0||s.obstacleTypes[r-1][c]!=='column';art.src=`assets/${top?'column-top':r===s.height-1?'column-base':'column'}.svg`;b.classList.add('column-cell');}if(s.turtles?.[r][c])art.src='assets/turtle.svg';const cabinet=kind==='cabinet'&&crate?Object.values(s.cabinets||{}).find(cells=>cells.some(p=>p[0]===r&&p[1]===c)):null;if(cabinet){const top=cabinet.reduce((a,p)=>p[0]<a[0]||(p[0]===a[0]&&p[1]<a[1])?p:a);b.classList.add('cabinet-cell',`cab-r${r-top[0]}`,`cab-c${c-top[1]}`);if(r===top[0]&&c===top[1]){art.src='assets/cabinet.svg';art.className='cabinet-art';const count=document.createElement('span');count.className='cabinet-count';count.textContent=crate;b.append(count);}else art.removeAttribute('src');}const floor=s.overlayType&&grass?grass:0;if(art.hasAttribute('src'))b.append(art);if(crate)b.classList.add('crate');if(grass&&!floor){b.classList.add('grass-cell');b.dataset.grass=grass;}if(floor){b.classList.add('floor-cell');b.dataset.floor=floor;}if(chain)b.classList.add('chained');if(crate)b.title=cabinet?`cabinet: ${crate} chalices left`:`${kind}: ${crate} layers${floor?`, ${s.overlayType} ${floor} layers beneath`:''}`;if(!crate&&floor)b.title=`${s.overlayType}: ${floor} layers`;if(special)b.title=special;b.setAttribute('aria-label',`${r+1}. row, ${c+1}. column, ${crate?(cabinet?'cabinet, '+crate+' chalices left':kind+' '+crate+' layers'):(chain?'chained ':'')+(s.turtles?.[r][c]?'turtle':special||['coral','gold','mint','purple','blue'][v])}${grass&&(!crate||floor)?`, ${s.overlayType||'grass'} ${grass} layers${crate?' beneath':''}`:''}`);b.setAttribute('aria-pressed',String(selected?.[0]===r&&selected?.[1]===c));if(selected?.[0]===r&&selected?.[1]===c)b.classList.add('selected');if(hinted.some(p=>p[0]===r&&p[1]===c))b.classList.add('hint');b.disabled=!!agentPlayBranch.length||s.status!=='playing'||pending!==null||Boolean(crate)||Boolean(chain)||(s.goals.some(g=>g.type==='ivy')&&Boolean(grass))||busy;b.onclick=()=>choose(r,c);$('board').append(b);}));
 $('goals').replaceChildren();for(const goal of s.goals){const card=document.createElement('div');card.className='goal';const icon=document.createElement('img');icon.src=`assets/${goal.type}.svg`;icon.alt=goal.type;const label=document.createElement('span');label.textContent=goal.type[0].toUpperCase()+goal.type.slice(1);const progress=document.createElement('span');progress.textContent=`${goal.cleared} / ${goal.target}${goal.cleared>=goal.target?' ✓':''}`;card.append(icon,label,progress);$('goals').append(card);}
 renderAgentChoices();renderLiveWeights();
}
function visualCandidates(){if(pending)return alternativeInputs.map(x=>x.item);const seen=new Set();return (game.agent?.ranking||[]).filter(item=>{const a=item.action;const key=a.type==='swap'?JSON.stringify([a.from,a.to].sort()):JSON.stringify(a);if(seen.has(key))return false;seen.add(key);return true;}).slice(0,3);}
function paintAgentPreview(index=0){const items=visualCandidates();previewIndex=Math.min(index,Math.max(0,items.length-1));const palette=['#73f6ff','#ffb3f2','#ffe17b'];const svg=$('agent-overlay');svg.replaceChildren();document.querySelectorAll('.agent-badge').forEach(el=>el.remove());for(const tile of $('board').children){tile.classList.remove('agent-preview');tile.style.removeProperty('--agent-color');}if($('hide-agent')?.checked)return;const boardRect=$('board').getBoundingClientRect();svg.setAttribute('viewBox',`0 0 ${boardRect.width} ${boardRect.height}`);const ns='http://www.w3.org/2000/svg';const shape=(tag,attrs)=>{const el=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))el.setAttribute(k,v);return el;};const center=p=>{const r=$('board').children[p[0]*game.observation.width+p[1]].getBoundingClientRect();return {x:r.left-boardRect.left+r.width/2,y:r.top-boardRect.top+r.height/2};};items.forEach((item,i)=>{const action=item.action,points=action.type==='activate'?[action.at]:[action.from,action.to];const start=points[0];const badge=document.createElement('span');badge.className='agent-badge';badge.textContent=String(i+1);badge.style.background=palette[i];badge.style.left=(i*14+1)+'px';$('board').children[start[0]*game.observation.width+start[1]].append(badge);if(i!==previewIndex)return;for(const p of points){const tile=$('board').children[p[0]*game.observation.width+p[1]];tile.classList.add('agent-preview');tile.style.setProperty('--agent-color',palette[i]);}const a=center(start);if(action.type==='activate'){svg.append(shape('circle',{cx:a.x,cy:a.y,r:16,fill:'none',stroke:'#112b53','stroke-width':7}),shape('circle',{cx:a.x,cy:a.y,r:16,fill:'none',stroke:palette[i],'stroke-width':3}));}else{const b=center(action.to);const angle=Math.atan2(b.y-a.y,b.x-a.x),end={x:b.x-Math.cos(angle)*8,y:b.y-Math.sin(angle)*8};const path=`M ${a.x} ${a.y} L ${end.x} ${end.y} M ${end.x-12*Math.cos(angle-.5)} ${end.y-12*Math.sin(angle-.5)} L ${end.x} ${end.y} L ${end.x-12*Math.cos(angle+.5)} ${end.y-12*Math.sin(angle+.5)}`;svg.append(shape('path',{d:path,fill:'none',stroke:'#112b53','stroke-width':8,'stroke-linecap':'round','stroke-linejoin':'round'}),shape('path',{d:path,fill:'none',stroke:palette[i],'stroke-width':4,'stroke-linecap':'round','stroke-linejoin':'round'}));}});[...$('agent-visual-choices').children].forEach((button,i)=>button.setAttribute('aria-pressed',String(i===previewIndex)));}
function agentReasonList(item){const box=document.createElement('span');box.className='agent-reasons';const label=document.createElement('span');label.className='agent-reasons-label';label.textContent='Agent reasons';box.append(label);for(const reason of item.agentReasons||[]){const line=document.createElement('span');line.textContent=reason.text+(Number.isFinite(reason.score)?` (+${reason.score.toFixed(2)})`:'');box.append(line);}if(!item.agentReasons?.length){const line=document.createElement('span');line.textContent='Reason breakdown unavailable.';box.append(line);}return box;}
function renderAgentChoices(){const container=$('agent-visual-choices');container.replaceChildren();visualCandidates().forEach((item,i)=>{const button=document.createElement('button');button.type='button';button.className='agent-choice';const heading=document.createElement('span');heading.textContent=`${i+1}. ${actionLabel(item.action)} · score ${Number(item.score.toFixed(3))}`;button.append(heading,agentReasonList(item));button.title=(item.contributions||[]).map(x=>`${x.id}: ${x.value} × ${x.weight} = ${x.score}`).join('\n')||'No strategy contributions';button.onclick=()=>paintAgentPreview(i);button.onmouseenter=()=>paintAgentPreview(i);button.onfocus=()=>paintAgentPreview(i);container.append(button);});paintAgentPreview(previewIndex);}
window.addEventListener('resize',()=>{if(game)paintAgentPreview(previewIndex);});
function choose(r,c){if(busy||!game)return;reasonAnchor=$('board').children[r*game.observation.width+c].getBoundingClientRect();hinted=[];if(!selected){selected=[r,c];render();return;}const a=selected;selected=null;if(a[0]===r&&a[1]===c){if(game.observation.specials[r][c])prepareDecision({type:'activate',at:a});else render();return;}if(Math.abs(a[0]-r)+Math.abs(a[1]-c)!==1){selected=[r,c];render();return;}
prepareDecision({type:'swap',from:a,to:[r,c]});}
function actionLabel(action){const point=p=>`(${p[0]+1}, ${p[1]+1})`;return action.type==='activate'?`Activate ${point(action.at)}`:`${point(action.from)} ↔ ${point(action.to)}`;}
function renderAlternatives(action){alternativeInputs=[];$('alternatives').replaceChildren();const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);const seen=new Set();for(const item of game.agent?.ranking||[]){if(same(item.action,action))continue;const key=item.action.type==='swap'?item.action.type+JSON.stringify([item.action.from,item.action.to].sort()):JSON.stringify(item.action);const selectedKey=action.type==='swap'?action.type+JSON.stringify([action.from,action.to].sort()):JSON.stringify(action);if(key===selectedKey||seen.has(key))continue;seen.add(key);const box=document.createElement('div');box.className='alternative-card';const title=document.createElement('strong');title.textContent=`${actionLabel(item.action)} · ${item.score} score · ${item.features?.immediateClearCount??item.score} tiles (immediate estimate)`;const show=document.createElement('button');show.type='button';show.className='show-alternative';const visualIndex=alternativeInputs.length;show.textContent=`${visualIndex+1} · Show on board`;show.onclick=()=>paintAgentPreview(visualIndex);show.onmouseenter=()=>paintAgentPreview(visualIndex);show.onfocus=()=>paintAgentPreview(visualIndex);box.append(show,title,agentReasonList(item));const select=document.createElement('select');select.setAttribute('aria-label',actionLabel(item.action)+' why was it not chosen?');const empty=document.createElement('option');empty.value='';empty.textContent='Why not choose this? (optional)';select.append(empty);for(const label of rejectionOptions){const option=document.createElement('option');option.value=label;option.textContent=label;select.append(option);}const note=document.createElement('input');note.placeholder='Additional explanation (optional)';note.setAttribute('aria-label','Additional explanation for the alternative');box.append(select,note);$('alternatives').append(box);alternativeInputs.push({action:item.action,select,note,item});if(alternativeInputs.length===3)break;}$('alternative-details').open=false;}
function rejectedAlternatives(){return alternativeInputs.filter(x=>x.select.value||x.note.value.trim()).map(x=>({action:x.action,reasons:x.select.value?[x.select.value]:[],note:x.note.value.trim()}));}
function canonicalAction(action){if(action.type!=='swap')return action;const [from,to]=[action.from,action.to].sort((a,b)=>a[0]-b[0]||a[1]-b[1]);return {...action,from,to};}
async function quickMove(action){
 busy=true;selected=null;hinted=[];render();
 try{
  const result=await api('/api/step',{sessionId,expectedStep:game.step,action,quickPlay:true});
  if(!result.ok){$('message').textContent=result.message;return;}
  game=result.snapshot;previewIndex=0;hintUsed=false;
  $('message').textContent=game.observation.status==='won'?'Level complete!':'Move saved without explanation.';
  $('save-confirmation').textContent='Quick-play move saved without rationale.';
  await refreshRecords();
 }catch(e){$('message').textContent=e.message;}finally{busy=false;render();}
}
async function prepareDecision(action){if($('quick-play').checked){await quickMove(canonicalAction(action));return;}action=canonicalAction(action);previewIndex=0;renderAlternatives(action);pending=action;selected=null;selectedAt=new Date().toISOString();$('decision').hidden=false;$('rationale').value='';$('reason-status').textContent='';renderReasons();setReasonMenu(false);const points=action.type==='activate'?[action.at]:[action.from,action.to];$('pending-label').textContent=(action.type==='activate'?'Activate power-up: ':'Swap: ')+points.map(p=>`(${p[0]+1}, ${p[1]+1})`).join(' ↔ ')+'. The outcome has not been revealed.';$('message').textContent='Choose a reason or write an explanation, then confirm. The move has not been applied.';hinted=points;render();await loadReasons();if(pending!==action)return;if(action.type==='activate'){$('decision').scrollIntoView({block:'nearest'});reasonAnchor=$('reason-trigger').getBoundingClientRect();}setReasonMenu(true);}
$('activate').onclick=()=>{if(!busy&&selected&&game.observation.specials[selected[0]][selected[1]])prepareDecision({type:'activate',at:selected});};
function cancelDecision(){if(busy||!game)return;setReasonMenu(false);pending=null;selected=null;selectedAt=null;hinted=[];alternativeInputs=[];previewIndex=0;$('alternatives').replaceChildren();$('rationale').value='';$('reason-status').textContent='';$('decision').hidden=true;$('message').textContent='Selection cancelled. Choose another move.';render();}
$('cancel-selection').onclick=cancelDecision;
$('cancel').onclick=cancelDecision;
$('confirm').onclick=async()=>{if(busy||!pending)return;busy=true;$('confirm').disabled=true;$('cancel').disabled=true;render();try{const result=await api('/api/step',{sessionId,expectedStep:game.step,action:pending,rationale:$('rationale').value,selectedReasons:chosenReasons(),rejectedAlternatives:rejectedAlternatives(),context:{hintUsed},selectedAt});if(!result.ok){$('message').textContent=result.message;return;}game=result.snapshot;$('save-confirmation').textContent=result.reasonWarning?'Decision saved; reusable reasons could not be saved.':`Saved · ${game.step} moves recorded · reasons saved to data/reasons.json.`;previewIndex=0;await refreshRecords();if(result.reasonOptions){reasonOptions=result.reasonOptions;rejectionOptions=reasonOptions.map(o=>o.text);renderReasons();}else await loadReasons();pending=null;hinted=[];hintUsed=false;$('decision').hidden=true;$('message').textContent=`${result.cleared} tiles collected · ${result.cascades} match waves · ${result.created} power-ups created · ${result.activated} activated.${result.curtainOpened?' The curtain opened! Reach the newly revealed targets.':''}${result.reshuffled?' No legal moves remained, so the board was regenerated.':''}`;if(result.reasonWarning)$('message').textContent+=' '+result.reasonWarning;else $('message').textContent+=` Explanation saved · ${reasonOptions.length} reusable reasons.`;if(currentState().status!=='playing')$('message').textContent+=currentState().status==='won'?' Level complete!':' No moves left.';if(!result.persisted)$('message').textContent+=' Record is only in memory; download the JSON.';render();}catch(e){$('message').textContent='Connection error: '+e.message+' · If the result is unclear, export the records and restart the level.';}finally{busy=false;$('confirm').disabled=false;$('cancel').disabled=false;render();}};
$('undo').onclick=async()=>{if(busy||pending||!game?.canUndo)return;busy=true;render();try{const result=await api('/api/undo',{sessionId,expectedStep:game.step});sessionId=result.sessionId;game=result.snapshot;agentPlayRoot=null;agentPlayBranch=[];history.replaceState(null,'','/?resume='+sessionId);selected=null;pending=null;hinted=[];hintUsed=false;previewIndex=0;$('decision').hidden=true;$('save-location').textContent=`Episode: data/episodes/${sessionId}.json · Original history preserved.`;$('save-confirmation').textContent='Last saved move undone. Its original record is kept in history.';$('message').textContent=`Undo complete · ${game.observation.moves} moves left · ${game.recordedMoves} saved moves in the active history.`;await refreshRecords();}catch(e){$('message').textContent=e.message;}finally{busy=false;render();}};
$('export').onclick=async()=>{const button=$('export');button.disabled=true;$('storage-status').textContent='Exporting to output/exports/…';try{const result=await api('/api/export',{});$('storage-status').textContent=`Export saved: ${result.path} · ${result.decisions} decisions / ${result.episodes} episodes. This file is on the server computer; no browser download was started.`;}catch(e){$('storage-status').textContent=e.message;}finally{button.disabled=false;}};

async function start(seed,resumeId=null){if(busy)return;busy=true;try{const result=await api(resumeId?'/api/resume':'/api/start',resumeId?{episodeId:resumeId,levelId:$('level-select').value}:{seed,levelId:$('level-select').value,agentId:$('agent-select').value});sessionId=result.sessionId;game=result.snapshot;agentPlayRoot=null;agentPlayBranch=[];$('level-select').value=game.environment.levelId;seed=game.seed;if(resumeId)history.replaceState(null,'','/?resume='+sessionId);else if(location.search)history.replaceState(null,'','/');$('save-location').textContent=`Episode: data/episodes/${sessionId}.json · Saved reasons: data/reasons.json (inside the project folder).`;$('save-confirmation').textContent='Ready. Each confirmed move is saved automatically.';const agentSelect=$('agent-select');agentSelect.replaceChildren();for(const item of result.agents){const option=document.createElement('option');option.value=item.id;option.textContent=item.name+(item.latest?' · Latest':'');agentSelect.append(option);}agentSelect.value=game.agent.selectionId;pending=null;hintUsed=false;selected=null;hinted=[];$('decision').hidden=true;$('seed').value=seed;$('message').textContent=result.resumed?`Saved game restored · ${game.observation.moves} moves left.`+(result.migrated?' Continuing from the saved board with corrected rules; original episode preserved.':'')+(result.agentChanged?' Suggestions updated to the latest agent.':''):'Select a tile and its neighbor to begin.';await refreshRecords();await loadReasons();}catch(e){$('message').textContent=e.message||'Cannot reach the Python server.';}finally{busy=false;if(game)render();}}
$('resume').onclick=()=>start($('seed').value,'latest');
$('new').onclick=()=>start($('seed').value.trim()||'pilot-001');$('restart').onclick=()=>start(game?game.seed:$('seed').value);$('seed').onkeydown=e=>{if(e.key==='Enter')$('new').click();};$('hint').onclick=()=>{if(!game||busy||currentState().status!=='playing'||pending)return;hintUsed=true;const action=game.legalActions[0];selected=null;hinted=action.type==='activate'?[action.at]:[action.from,action.to];$('message').textContent='Outlined tiles show a legal action (one tile means activation). This is not a strategy recommendation.';render();};start('pilot-001',new URLSearchParams(location.search).get('resume'));


let liveWeightAgent=null,liveWeightSnapshot=null,liveWeightRequest=0,liveWeightTimer=null;
function renderLiveWeights(){
  if(liveWeightSnapshot===game)return;
  liveWeightSnapshot=game;liveWeightAgent=game.agent;
  liveWeightRequest++;clearTimeout(liveWeightTimer);
  const host=$('live-weight-fields');host.replaceChildren();
  const ids=new Set((game.agent?.ranking||[]).flatMap(r=>(r.contributions||[]).map(t=>t.id)));
  for(const id of ids){
    const label=document.createElement('label');label.className='live-weight-row';
    const name=document.createElement('span');name.textContent=id;
    const input=document.createElement('input');input.type='number';input.step='any';
    input.value=game.agent.parameters.weights[id];input.dataset.weight=id;
    input.setAttribute('aria-label',id+' live weight');
    input.oninput=()=>{clearTimeout(liveWeightTimer);liveWeightRequest++;liveWeightTimer=setTimeout(updateLiveWeights,300);};
    label.append(name,input);host.append(label);
  }
  $('live-weight-status').textContent='Episode weights. Edits preview this board and reset after a move.';
}
async function updateLiveWeights(){
  if(!game||busy||pending){$('live-weight-status').textContent='Cancel the selected move before changing weights.';return;}
  const weights={};
  for(const input of $('live-weight-fields').querySelectorAll('input')){
    if(input.value.trim()===''||!Number.isFinite(Number(input.value)))return;
    weights[input.dataset.weight]=Number(input.value);
  }
  const request=++liveWeightRequest,snapshot=game,id=sessionId;
  $('live-weight-status').textContent='Updating board rankings…';
  try{
    const result=await api('/api/preview-weights',{sessionId:id,step:game.step,weights,branch:agentPlayBranch});
    if(request!==liveWeightRequest||game!==snapshot||sessionId!==id)return;
    game.agent=result.agent;previewIndex=0;
    renderAgentChoices();
    $('agent-choice').textContent=result.agent.preferredAction?'Weight preview: '+actionLabel(result.agent.preferredAction)+' · score '+Number(result.agent.ranking[0].score.toFixed(3)):'No legal moves.';
    $('live-weight-status').textContent='Preview weights applied to grid ranks 1–3. Confirmed decisions use episode weights.';
  }catch(e){if(request===liveWeightRequest)$('live-weight-status').textContent=e.message;}
}
$('live-weight-reset').onclick=()=>{
  if(!liveWeightAgent)return;
  liveWeightRequest++;clearTimeout(liveWeightTimer);
  for(const input of $('live-weight-fields').querySelectorAll('input'))
    input.value=liveWeightAgent.parameters.weights[input.dataset.weight];
  updateLiveWeights();
};


async function navigateAgent(forward){
  if(busy||pending||!game)return;
  if(!forward){$('undo').click();return;}
  clearTimeout(liveWeightTimer);liveWeightRequest++;
  const weights={};
  for(const input of $('live-weight-fields').querySelectorAll('input')){
    if(input.value.trim()===''||!Number.isFinite(Number(input.value))){
      $('agent-play-status').textContent='Enter valid weights first.';return;
    }
    weights[input.dataset.weight]=Number(input.value);
  }
  busy=true;render();
  try{
    const result=await api('/api/agent-forward',{sessionId,expectedStep:game.step,weights});
    if(!result.ok)throw Error(result.message);
    game=result.snapshot;selected=null;pending=null;hinted=[];previewIndex=0;
    $('decision').hidden=true;
    $('agent-play-status').textContent='Agent move applied and saved. Select your next move to add a reason.';
    $('save-confirmation').textContent='Saved agent move · '+game.recordedMoves+' total moves.';
    await refreshRecords();
    liveWeightSnapshot=null;render();
    for(const input of $('live-weight-fields').querySelectorAll('input'))
      if(Object.hasOwn(weights,input.dataset.weight))input.value=weights[input.dataset.weight];
  }catch(e){$('agent-play-status').textContent=e.message;}
  finally{busy=false;render();}
  await updateLiveWeights();
}
$('agent-forward').onclick=()=>navigateAgent(true);
$('agent-back').onclick=()=>navigateAgent(false);

// Explicit decision endpoints per LLM agent version. Selecting an agent or
// rendering a frame never calls a model; only this button does.
const LLM_ENDPOINTS={'llm-v1':'/api/llm-decide','llm-v2':'/api/llm-v2-decide'};
function llmSelection(){const id=game?.agent?.selectionId;return LLM_ENDPOINTS[id]?id:null;}
function updateLlmControls(){
  const isLlm=!!llmSelection();
  $('llm-controls').hidden=!isLlm;
  if(!isLlm){$('llm-status').hidden=true;return;}
  $('llm-decide').disabled=busy||!!pending||game?.outcome.status!=='playing';
}
$('llm-decide').onclick=async()=>{
  const selection=llmSelection();
  if(busy||pending||!game||!selection)return;
  busy=true;$('llm-status').hidden=false;$('llm-status').textContent='Asking the LLM for one move… (CLI call; may take a few seconds).';render();
  try{
    const result=await api(LLM_ENDPOINTS[selection],{sessionId,expectedStep:game.step,commit:true});
    if(!result.ok){$('llm-status').textContent=(result.recoverable?'Model error (no move was made): ':'')+result.message;return;}
    game=result.snapshot;selected=null;pending=null;hinted=[];previewIndex=0;$('decision').hidden=true;
    const d=result.decision;
    const mechanics=Object.fromEntries((d.strategyVerification||[]).map(v=>[v.strategy,v.status]));
    const strategies=selection==='llm-v2'?((d.strategies||[]).map(s=>mechanics[s]?`${s} (mechanics ${mechanics[s]})`:s).join(', ')||'none cited'):d.strategy;
    const calls=d.modelCalls>1?` · ${d.modelCalls} model calls`:'';
    $('llm-status').textContent=`LLM move applied (${selection}): ${actionLabel(d.action)} · strategy ${strategies} · model ${d.model} · ${d.durationMs} ms${calls}.${d.explanationSource==='engine-evidence'?' '+d.rationale:`${d.goalSummary?' Measured by the engine: '+d.goalSummary.text:''} “${d.rationale}”`}`;
    $('save-confirmation').textContent='Saved LLM move · '+game.recordedMoves+' total moves.';
    await refreshRecords();
  }catch(e){$('llm-status').textContent='Connection error: '+e.message;}
  finally{busy=false;render();}
};

$('hide-agent').checked=localStorage.getItem('match3-hide-agent')==='true';
function updateAgentVisibility(){
 const hidden=$('hide-agent').checked;
 document.body.classList.toggle('hide-agent',hidden);
 localStorage.setItem('match3-hide-agent',String(hidden));
 if(game)paintAgentPreview(previewIndex);
}
$('hide-agent').onchange=updateAgentVisibility;
updateAgentVisibility();
