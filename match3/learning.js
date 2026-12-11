'use strict';
// Read-only browser for V2 learning runs (GET /api/llm-v2-learning).
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const js = value => esc(JSON.stringify(value));
const STAGES = ['source', 'select', 'review', 'candidates', 'validate', 'activate'];
let timer = null;

function action(a) {
  if (!a) return '—';
  if (a.type === 'activate') return `activate [${a.at}]`;
  return `swap [${a.from}]↔[${a.to}]`;
}

function kv(target, rows) {
  $(target).innerHTML = rows.filter(r => r[1] !== undefined && r[1] !== null && r[1] !== '')
    .map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join('') || '<dd class="muted">Not yet available.</dd>';
}

function signals(list) {
  return (list || []).map(s => `<span class="signal"><b>${esc(s.kind)}</b> (${esc(s.severity)}) ${esc(s.detail)}</span>`).join('') || '<span class="muted">none</span>';
}

function diffBlock(diff) {
  return (diff || []).map(d => {
    const lines = (d.unifiedDiff || '').split('\n').map(line => {
      const cls = line.startsWith('+') && !line.startsWith('+++') ? 'diff-add' : line.startsWith('-') && !line.startsWith('---') ? 'diff-del' : '';
      return `<span class="${cls}">${esc(line)}</span>`;
    }).join('\n');
    const fields = (d.changedFields || []).map(f => `<tr><td>${esc(f)}</td><td>${js(d.before[f])}</td><td>${js(d.after[f])}</td></tr>`).join('');
    const refs = (d.addedCaseRefs || []).map(r => `${esc(r.id)} (${esc(r.tag)})`).join(', ');
    return `<div class="case"><strong>${esc(d.id)}</strong> v${esc(d.oldVersion ?? '—')} → v${esc(d.newVersion)}
      ${refs ? `<p>Added case refs: ${refs}</p>` : ''}
      ${fields ? `<div class="scroll"><table><thead><tr><th>Field</th><th>Before</th><th>After</th></tr></thead><tbody>${fields}</tbody></table></div>` : ''}
      <p class="muted">Change log: ${esc(d.changeLog && d.changeLog.rationale)}</p>
      <details><summary>Unified diff</summary><pre>${lines}</pre></details></div>`;
  }).join('') || '<p class="muted">No strategy change.</p>';
}

function render(data) {
  const run = data.run || {};
  const settings = run.settings || {};
  $('content').hidden = false;
  $('run-status').textContent = `${run.status || '?'}${run.currentStage ? ' · ' + run.currentStage : ''} · updated ${run.updatedUtc || ''}`;
  $('stages').innerHTML = STAGES.map(name => {
    const s = (run.stages || {})[name] || {};
    return `<span class="stage ${esc(s.status)}">${esc(name)} · ${esc(s.status)}${s.durationMs != null ? ' · ' + (s.durationMs / 1000).toFixed(1) + ' s' : ''}${s.error ? ' · ' + esc(s.error) : ''}</span>`;
  }).join('');
  const budgets = Object.entries(run.budgets || {}).map(([k, v]) => `${esc(k)} ${v.used}/${v.limit}`).join(' · ');
  const models = Object.entries(settings.models || {}).map(([k, v]) => `${esc(k)}: ${esc(v.model)} (${esc(v.effort)})`).join('<br>');
  const source = data.source || {};
  kv('overview', [
    ['Run', esc(data.runId)], ['Source game log', esc(settings.gameLog)],
    ['Game', source.level ? `${esc(source.level)} · seed ${esc(source.seed)} · ${esc(source.steps)} steps · ${esc(source.gameStatus)}` : null],
    ['Parent memory', esc(settings.parentMemory)], ['Active memory', esc(run.activeMemory)],
    ['Models', settings.fake ? 'offline fake models (no CLI)' : models], ['Call budgets (used/limit)', budgets],
    ['Cases / held-out', `${esc(settings.maxCases)} / ${esc(settings.heldOut)}`], ['Policy', esc(run.policyId)],
    ['Use this memory', `<code>python3 scripts/play_llm_v2.py --memory output/llm-v2-learning/${esc(data.runId)}</code>`],
  ]);
  const act = run.activation || {};
  kv('activation', [['Outcome', esc(act.outcome)], ['Active version', esc(act.active)], ['Reason', esc(act.reason)],
    ['Measured improvement', act.measuredImprovement ? esc(act.measuredImprovement) : null],
    ['Improvement note', esc(act.improvementNote)]]);

  const selection = data.selection || {};
  $('selection').innerHTML = (selection.steps || []).map(e => `<tr><td>${esc(e.step)}</td><td>${esc(e.status)}</td><td>${esc(e.score)}</td><td>${signals(e.signals)}${e.humanNote ? `<span class="signal"><b>human note</b> ${js(e.humanNote)}</span>` : ''}</td><td>${esc(e.reason)}<br><span class="muted">${esc(action(e.action))} · ${esc(e.route)} · goals +${esc(e.goalsClearedDelta)}</span></td></tr>`).join('');
  $('selection-note').textContent = [selection.method, ...(selection.warnings || [])].filter(Boolean).join(' ');

  $('reviews').innerHTML = (data.reviews || []).map(r => `<div class="case"><strong>Step ${esc(r.step)}</strong> · ${esc(r.status)} · ${esc(r.reviewSource)} · ${esc(r.reviewModel && r.reviewModel.model)} (${esc(r.reviewModel && r.reviewModel.effort)}) · ${esc(r.durationMs)} ms
    ${r.error ? `<p class="diff-del">${esc(r.error)}</p>` : ''}
    <p>${signals(r.signals)}</p>
    <dl class="kv"><dt>Logged (blind) move</dt><dd>${esc(action(r.blindAction))} — ${esc(r.blindRationale)}</dd>
    <dt>Revealed move</dt><dd>${esc(action(r.recordedAction))}</dd><dt>Verdict</dt><dd>${esc(r.verdict)}</dd>
    <dt>Proposal</dt><dd>${js(r.proposal)}</dd><dt>Applicability</dt><dd>${esc(r.applicability)}</dd>
    <dt>Decision impact</dt><dd>${esc(r.decisionImpact)}</dd><dt>Exceptions</dt><dd>${esc((r.exceptions || []).join(' | '))}</dd></dl>
    <details><summary>Raw review response</summary><pre>${esc(r.reviewRawText)}</pre></details></div>`).join('') || '<p class="muted">No reviews yet.</p>';

  const candidates = (data.candidates || {}).candidates || [];
  $('candidates').innerHTML = candidates.map(c => `<div class="case"><strong>${esc(c.id)}</strong> · step ${esc(c.step)} · ${esc(c.kind)} ${esc(c.strategy || '')} ${c.tag ? '(' + esc(c.tag) + ')' : ''} · <span class="badge">${esc(c.status)}</span>
    <p>${esc(c.reason)}</p>${c.revisedSummary ? `<p><em>Revised summary:</em> ${esc(c.revisedSummary)}</p>` : ''}
    <p class="muted">Evidence: ${esc(c.evidence && c.evidence.verdict)} · ${esc(c.evidence && c.evidence.decisionImpact)} · source ${js(c.evidence && c.evidence.source)}</p>
    ${c.validation ? `<ul>${c.validation.checks.map(k => `<li>${k.passed ? '✓' : '✗'} <b>${esc(k.check)}</b>${k.informational ? ' (info)' : ''}: ${esc(k.detail)}</li>`).join('')}</ul>` : ''}
    ${c.diff ? diffBlock(c.diff) : ''}</div>`).join('') || '<p class="muted">No candidates yet.</p>';

  const v = data.validation;
  if (!v) $('validation').innerHTML = '<p class="muted">Not yet validated.</p>';
  else {
    const b = v.behavioral || {};
    const arms = b.arms ? Object.entries(b.arms).map(([arm, a]) => `<tr><td>${esc(arm)}</td>${['decisions', 'failures', 'routeConfusions', 'humanAgreements', 'humanComparable', 'singleOutcomeGoalDelta'].map(k => `<td>${esc(a.totals[k])}</td>`).join('')}</tr>`).join('') : '';
    $('validation').innerHTML = `<dl class="kv"><dt>Held-out steps</dt><dd>${esc((v.heldOut || []).join(', '))}</dd>
      <dt>Baseline unchanged</dt><dd>${esc(v.baselineUnchanged)}</dd><dt>Passed candidates</dt><dd>${esc((v.passedCandidates || []).join(', ') || 'none')}</dd>
      <dt>Model comparison</dt><dd>${esc(b.status)}${b.reason ? ' — ' + esc(b.reason) : ''}</dd>
      ${b.regressions ? `<dt>Regressions</dt><dd>${esc(b.regressions.join('; ') || 'none')}</dd><dt>Improvements</dt><dd>${esc(b.improvements.join('; ') || 'none')}</dd>` : ''}
      ${b.note ? `<dt>Note</dt><dd>${esc(b.note)}</dd>` : ''}</dl>
      ${arms ? `<div class="scroll"><table><thead><tr><th>Arm</th><th>Decisions</th><th>Failures</th><th>Route confusions</th><th>Human agreements</th><th>Human-comparable</th><th>Goal delta (single outcomes)</th></tr></thead><tbody>${arms}</tbody></table></div>` : ''}`;
  }

  $('memory').innerHTML = (data.memory || []).map(m => `<div class="case"><strong>${esc(m.version)}</strong> · ${esc(m.status)} · parent ${esc(m.parent)} · ${esc(m.createdUtc)}${m.candidates ? ' · from ' + esc(m.candidates.join(', ')) : ''}${m.diff ? diffBlock(m.diff) : ''}</div>`).join('') || '<p class="muted">No memory versions yet.</p>';
  $('proposals').innerHTML = (data.detectorProposals || []).map(p => `<div class="case"><strong>${esc(p.name)}</strong> · ${esc(p.status)} · from ${esc(p.fromCandidate)} (step ${esc(p.step)})<p>${esc(p.summary)}</p><pre>${esc((p.nextSteps || []).join('\n'))}</pre></div>`).join('')
    + candidates.filter(c => c.status === 'unresolved').map(c => `<div class="case"><strong>${esc(c.id)}</strong> · unresolved · step ${esc(c.step)}<p>${esc(c.reason)}</p></div>`).join('') || '<p class="muted">Nothing retained.</p>';
  $('calls').innerHTML = (run.calls || []).map(c => `<tr><td>${esc(c.utc)}</td><td>${esc(c.pool)}</td><td>${esc(c.role)}</td><td>${esc(c.model)}</td><td>${esc(c.effort)}</td><td>${c.ok ? '✓' : '✗'}</td><td>${esc(c.durationMs)}</td><td>${esc(c.costUsd ?? '')}</td><td>${esc(c.error || '')}</td></tr>`).join('');
  $('errors').textContent = (run.errors || []).map(e => `${e.utc} [${e.stage}] ${e.error}`).join('\n') || 'No errors.';
  $('events').textContent = (data.events || []).map(e => `${e.utc} [${e.kind}] ${e.message}`).join('\n');
  clearTimeout(timer);
  if (run.status === 'running') {
    $('auto').textContent = 'Running · auto-refresh every 5 s';
    timer = setTimeout(load, 5000);
  } else $('auto').textContent = '';
}

async function load() {
  const id = $('run').value;
  if (!id) return;
  try {
    const response = await fetch('/api/llm-v2-learning?run=' + encodeURIComponent(id));
    if (!response.ok) throw new Error((await response.json()).message);
    render(await response.json());
    $('message').textContent = '';
  } catch (error) {
    $('message').textContent = 'Could not load run: ' + error.message;
  }
}

async function list() {
  try {
    const response = await fetch('/api/llm-v2-learning');
    const data = await response.json();
    const current = $('run').value || new URLSearchParams(location.search).get('run');
    $('run').innerHTML = data.runs.map(r => `<option value="${esc(r.runId)}">${esc(r.runId)} · ${esc(r.status)}${r.activation ? ' · ' + esc(r.activation) : ''}${r.fake ? ' · fake' : ''}</option>`).join('');
    if (current && data.runs.some(r => r.runId === current)) $('run').value = current;
    if (!data.runs.length) $('message').textContent = 'No learning runs yet. Start one with python3 scripts/llm_v2_learn.py --game-log <dir>.';
    else load();
  } catch (error) {
    $('message').textContent = 'Could not list learning runs: ' + error.message;
  }
}

$('run').addEventListener('change', load);
$('refresh').addEventListener('click', list);
list();
