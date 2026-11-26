'use strict';
let humanEpisode=null,tuningEpisode=null,weightOverrides={};
let replayEpisode=null,replayStep=0,replayBranch=[],replayData=null,replayBusy=false;
async function openReplay(index){weightOverrides={};tuningEpisode=null;humanEpisode=null;replayEpisode=index;replayStep=0;replayBranch=[];$('replay-panel').hidden=false;await loadReplay();$('replay-panel').scrollIntoView({block:'start'});}
async function loadReplay(){if(replayBusy)return;replayBusy=true;$('replay-status').textContent='Replaying and computing scores...';for(const id of ['replay-prev','replay-next','replay-jump','replay-apply','replay-agent','replay-reset'])$(id).disabled=true;try{const response=await fetch(tuningEpisode?'/api/tuning-replay':'/api/replay',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(tuningEpisode?{...tuningEpisode,step:replayStep,branch:replayBranch,weights:weightOverrides}:humanEpisode?{humanEpisode,step:replayStep,weights:weightOverrides}:{run:data.id,episode:replayEpisode,step:replayStep,branch:replayBranch,weights:weightOverrides})});const value=await response.json();if(!response.ok||!value.ok)throw Error(value.message||'Replay failed');replayData=value;renderReplay();$('replay-status').textContent=value.note;}catch(e){replayData=null;$('replay-status').textContent=e.message;}finally{replayBusy=false;for(const id of ['replay-prev','replay-next','replay-jump','replay-apply','replay-agent','replay-reset'])$(id).disabled=!replayData;for(const id of ['replay-apply','replay-agent','replay-reset'])$(id).disabled=!replayData||!!humanEpisode;}}
const actionText=a=>a.type==='activate'?`Activate (${a.at.map(x=>x+1).join(', ')})`:`(${a.from.map(x=>x+1).join(', ')}) ↔ (${a.to.map(x=>x+1).join(', ')})`;
function renderReplay(){const d=replayData,s=d.observation;$('replay-info').textContent=`${names[d.agent]||d.agent} | ${d.seed} | before move ${d.step+1} / ${d.totalSteps} | branch +${d.branchLength} | ${s.moves} moves left | ${d.status}`;$('replay-step').value=d.step+1;$('replay-step').max=d.totalSteps+1;const select=$('replay-candidate');select.replaceChildren();d.ranking.forEach((r,i)=>{const a=r.action;const o=node('option',`${i+1}. ${actionText(a)} | ${r.score.toFixed(3)}`);o.value=i;select.append(o);});$('replay-goals').textContent=s.goals.map(g=>`${g.type}: ${g.cleared}/${g.target}`).join(' | ');renderHumanComparison();renderReplayCandidate();renderWeights();}
function renderReplayCandidate(){const d=replayData,s=d.observation,r=d.ranking[Number($('replay-candidate').value)]||null,board=$('replay-board');board.replaceChildren();board.style.gridTemplateColumns=`repeat(${s.width},1fr)`;const points=a=>!a?[]:a.type==='activate'?[a.at]:[a.from,a.to];const selected=points(r?.action),recorded=points(d.recordedAction);s.board.forEach((row,y)=>row.forEach((v,x)=>{const cell=node('div',undefined,'replay-cell');if(s.absent?.[y][x])cell.style.visibility='hidden';else{let asset;if(s.covered[y][x]){cell.textContent='?';}else{const kind=s.obstacleTypes[y][x];asset=s.obstacles[y][x]?(['lantern','birdhouse','column'].includes(kind)?kind:kind==='stone'?'stone':'crate'):s.grass[y][x]&&s.goals.some(g=>g.type==='ivy')?'ivy':s.turtles?.[y][x]?'turtle':s.specials[y][x]||['coral','gold','mint','purple','blue'][v];if(asset){const img=node('img');img.src=`assets/${asset}.svg`;img.alt=asset;cell.append(img);}if(kind==='lantern')cell.append(node('small',String(s.obstacles[y][x])));if(s.chains[y][x])cell.append(node('small','chain'));}cell.title=`(${y+1}, ${x+1})`;if(recorded.some(p=>p[0]===y&&p[1]===x))cell.classList.add('recorded');const n=selected.findIndex(p=>p[0]===y&&p[1]===x);if(n>=0){cell.classList.add('preview');cell.append(node('b',r.action.type==='activate'?'activate':n===0?'A':'B'));}}board.append(cell);}));$('replay-terms').replaceChildren();for(const term of r?.contributions||[]){const tr=node('tr');for(const v of [term.id,term.value.toFixed(3),term.weight,term.score.toFixed(3)])tr.append(node('td',String(v)));$('replay-terms').append(tr);}$('replay-features').textContent=JSON.stringify(r?.features||{},null,2);const reasons=$('replay-agent-reasons');reasons.replaceChildren();reasons.append(node('strong','Agent reasons'));for(const reason of r?.agentReasons||[])reasons.append(node('span',reason.text+(Number.isFinite(reason.score)?` (+${reason.score.toFixed(2)})`:'')));}
$('replay-candidate').onchange=renderReplayCandidate;
$('replay-prev').onclick=()=>{if(replayBranch.length)replayBranch.pop();else replayStep=Math.max(0,replayStep-1);loadReplay();};
$('replay-next').onclick=()=>{replayBranch=[];replayStep=Math.min(replayData.totalSteps-(humanEpisode?1:0),replayStep+1);loadReplay();};
$('replay-reset').onclick=()=>{replayBranch=[];loadReplay();};
$('replay-jump').onclick=()=>{const n=Number($('replay-step').value);if(!Number.isInteger(n)||n<1||n>replayData.totalSteps+(humanEpisode?0:1))return;replayStep=n-1;replayBranch=[];loadReplay();};
$('replay-apply').onclick=()=>{const row=replayData.ranking[Number($('replay-candidate').value)];if(row){replayBranch.push(row.action);loadReplay();}};
$('replay-agent').onclick=()=>{if(replayData.ranking.length){replayBranch.push(replayData.ranking[0].action);loadReplay();}};

function renderHumanComparison(){const h=replayData.humanReview;$('human-comparison').hidden=!h;if(!h)return;$('human-reason').textContent=h.reason||'(No explanation)';$('human-score').textContent=`Your choice: ${actionText(h.humanAction)} | score ${h.humanScore.toFixed(3)} | rank ${h.rank}. V2: ${actionText(h.agentAction)} | score ${h.agentScore.toFixed(3)}. ${h.agreement?'Same action.':h.humanScore===h.agentScore?'Equal scores; seeded tie-breaking selected V2 action.':'Score gap: '+(h.agentScore-h.humanScore).toFixed(3)}`;$('human-score').textContent+=` | Sampled setup evaluated: your move ${Object.hasOwn(h.humanFeatures,'nextCreationValue')?'yes':'no'}, V2 move ${Object.hasOwn(h.agentFeatures,'nextCreationValue')?'yes':'no'}.`;$('human-differences').replaceChildren();for(const t of [...h.terms].sort((a,b)=>a.difference-b.difference)){const tr=node('tr');for(const v of [t.id,t.humanValue.toFixed(3),t.agentValue.toFixed(3),t.weight,t.human.toFixed(3),t.agent.toFixed(3),t.difference.toFixed(3)])tr.append(node('td',String(v)));$('human-differences').append(tr);}$('human-rejections').textContent=JSON.stringify(h.rejectedAlternatives,null,2);}
$('preview-human').onclick=()=>{const i=replayData.ranking.findIndex(r=>JSON.stringify(r.action)===JSON.stringify(replayData.humanReview.humanAction));$('replay-candidate').value=i;renderReplayCandidate();};
$('preview-agent').onclick=()=>{$('replay-candidate').value=0;renderReplayCandidate();};
$('human-open').onclick=()=>{if(replayBusy)return;weightOverrides={};tuningEpisode=null;humanEpisode=$('human-episode').value;if(!humanEpisode)return;replayStep=0;replayBranch=[];$('replay-panel').hidden=false;loadReplay().then(()=>$('replay-panel').scrollIntoView({block:'start'}));};
async function loadHumanEpisodes(){try{const value=await get('/api/human-episodes');for(const e of value.episodes){const o=node('option',`${e.level} | ${e.seed} | ${e.decisions} decisions | ${e.id.slice(0,8)}`);o.value=e.id;$('human-episode').append(o);}$('human-open').disabled=!value.episodes.length;}catch(e){$('human-message').textContent=e.message;}}
loadHumanEpisodes();

let tuningGames=[];
async function loadTuningGames(){
  try{
    const value=await get('/api/tuning-episodes');
    tuningGames=value.episodes;
    const select=$('tuning-episode'),previous=select.selectedOptions[0]?.textContent;
    select.replaceChildren();
    for(const [i,e] of tuningGames.entries()){
      const option=node('option',e.trial+' | '+e.level+' | '+e.seed+' | '+e.moves+' moves | '+e.status);
      option.value=i;select.append(option);
      if(option.textContent===previous)select.value=i;
    }
    $('tuning-open').disabled=!tuningGames.length;
    $('tuning-message').textContent=tuningGames.length+' completed games available.';
  }catch(e){$('tuning-message').textContent=e.message;}
}
$('tuning-refresh').onclick=loadTuningGames;
$('tuning-open').onclick=()=>{
  if(replayBusy)return;
  const game=tuningGames[Number($('tuning-episode').value)];
  if(!game)return;
  weightOverrides={};tuningEpisode={...game};humanEpisode=null;replayStep=0;replayBranch=[];
  $('content').hidden=false;$('replay-panel').hidden=false;
  loadReplay().then(()=>$('replay-panel').scrollIntoView({block:'start'}));
};
loadTuningGames();


function renderWeights(){
  const host=$('weight-fields');host.replaceChildren();
  const parameters=replayData.parameters;
  $('weight-editor').hidden=!parameters;
  if(!parameters)return;
  const ids=new Set(replayData.ranking.flatMap(r=>r.contributions.map(t=>t.id)));
  for(const id of ids){
    const label=node('label',id),input=node('input');
    input.type='number';input.step='any';input.value=parameters.weights[id];
    input.dataset.weight=id;input.setAttribute('aria-label',id+' weight');
    label.append(input);host.append(label);
  }
  $('weights-status').textContent=Object.keys(weightOverrides).length?'Custom weights applied.':'Recorded weights.';
}
$('weights-apply').onclick=async()=>{
  if(replayBusy)return;
  const next={};
  for(const input of $('weight-fields').querySelectorAll('input')){
    if(input.value.trim()===''||!Number.isFinite(Number(input.value))){
      $('weights-status').textContent='Enter a finite number for each weight.';return;
    }
    const value=Number(input.value);
    if(value!==replayData.originalParameters.weights[input.dataset.weight])next[input.dataset.weight]=value;
  }
  weightOverrides=next;await loadReplay();
};
$('weights-reset').onclick=async()=>{
  if(replayBusy)return;
  weightOverrides={};await loadReplay();
};
