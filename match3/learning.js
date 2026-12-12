'use strict';
// Read-only browser for V2 learning runs (GET /api/llm-v2-learning).
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const js = value => esc(JSON.stringify(value));
const STAGES = ['source', 'select', 'review', 'candidates', 'author', 'validate', 'activate'];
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
  $('stages').innerHTML = STAGES.filter(name => (run.stages || {})[name]).map(name => {
    const s = run.stages[name];
    return `<span class="stage ${esc(s.status)}">${esc(name)} · ${esc(s.status)}${s.durationMs != null ? ' · ' + (s.durationMs / 1000).toFixed(1) + ' s' : ''}${s.error ? ' · ' + esc(s.error) : ''}</span>`;
  }).join('');
  const budgets = Object.entries(run.budgets || {}).map(([k, v]) => `${esc(k)} ${v.used}/${v.limit}`).join(' · ');
  const models = Object.entries(settings.models || {}).map(([k, v]) => `${esc(k)}: ${esc(v.model)} (${esc(v.effort)})`).join('<br>');
  const source = data.source || {};
  kv('overview', [
    ['Run', esc(data.runId)], ['Source game log', esc(settings.gameLog)],
    ['Source discovery run', source.discovery ? esc(source.discovery.run) : null],
    ['Game', source.level ? `${esc(source.level)} · seed ${esc(source.seed)} · ${esc(source.steps)} steps · ${esc(source.gameStatus)}` : null],
    ['Parent memory', esc(settings.parentMemory)], ['Active memory', esc(run.activeMemory)],
    ['Models', settings.fake ? 'offline fake models (no CLI)' : models], ['Call budgets (used/limit)', budgets],
    ['Cases / held-out', `${esc(settings.maxCases)} / ${esc(settings.heldOut)}`], ['Policy', esc(run.policyId)],
    ['Use this memory', `<code>python3 scripts/play_llm_v2.py --memory output/llm-v2-learning/${esc(data.runId)}</code>`],
  ]);
  const act = run.activation || {};
  kv('activation', [['Outcome', esc(act.outcome)], ['Active version', esc(act.active)], ['Reason', esc(act.reason)],
    ['Case-only version', esc(act.caseOnlyVersion)],
    ['Registered new or refined strategies (hypotheses)', act.registeredVersion ? `${esc((act.registeredStrategies || []).join(', '))} · ${esc(act.registeredVersion)}` : null],
    ['Comparison of registered strategies (reporting only)', act.registrationComparison ? `${esc(act.registrationComparison.status)} · ${esc(act.registrationComparison.verdict || '—')} · ${esc(act.registrationComparison.why)}` : null],
    ['Rewrite version', esc(act.behavioralVersion)],
    ['Rewrite comparison', act.behavioralVersion ? `${esc(act.comparisonStatus)} · ${esc(act.comparison)}` : null],
    ['Measured improvement', act.measuredImprovement ? esc(act.measuredImprovement) : null],
    ['Improvement note', esc(act.improvementNote)]]);

  const selection = data.selection || {};
  const typeCell = e => e.decisionType ? `${esc(e.decisionType)}${e.selectionMode ? `<br><span class="badge">${esc(e.selectionMode)}</span>` : ''}${e.priorExposure != null ? `<br><span class="muted">prior ${esc(e.priorExposure)}</span>` : ''}${e.focusType ? `<br><span class="muted">focus ${esc(e.focusType)}</span>` : ''}` : '<span class="muted">—</span>';
  const stepRow = (e, prefix) => `<tr><td>${esc(prefix || '')}${esc(e.step)}</td><td>${esc(e.status)}</td><td>${typeCell(e)}</td><td>${esc(e.score)}${e.informativeness ? `<br><span class="muted">info ${esc(e.informativeness)}</span>` : ''}</td><td>${signals(e.signals)}${e.humanNote ? `<span class="signal"><b>human note</b> ${js(e.humanNote)}</span>` : ''}</td><td>${esc(e.reason)}<br><span class="muted">${esc(action(e.action))} · ${esc(e.route)} · goals +${esc(e.goalsClearedDelta)}${(e.decisionFeatures || []).length ? ' · ' + esc(e.decisionFeatures.join(', ')) : ''}</span></td></tr>`;
  $('selection').innerHTML = (selection.steps || []).map(e => stepRow(e)).join('')
    + (selection.heldOutSteps || []).filter(e => e.status === 'held-out').map(e => stepRow(e, 'held-out log ')).join('');
  $('selection-note').textContent = [selection.method, ...(selection.warnings || [])].filter(Boolean).join(' ');
  const ex = selection.exploration || {};
  const exposure = selection.priorExposure || {};
  const counts = obj => Object.entries(obj || {}).map(([k, v]) => `${esc(k)} ${esc(v)}`).join(' · ') || 'none';
  const picks = ex.selectionCounts;
  kv('exploration', selection.exploration ? [
    ...(picks ? [
      ['All moves', `${esc(picks.selected)} of ${esc(picks.logged)} logged steps selected (${esc(picks.selectedWithoutSignal)} without a signal)`],
      ['Skipped steps', counts(picks.skipped)],
    ] : [
      ['Seed / explore fraction', `${esc(ex.seed)} / ${esc(ex.exploreFraction)}`],
      ['Picks (human / exploit / explore)', `${esc(ex.humanPicks)} / ${esc(ex.exploitPicks)} / ${esc(ex.explorePicks)}`],
    ]),
    ['Trained decision types', counts(ex.pickedTypes)], ['Available decision types', counts(ex.availableTypes)],
    ['Exploration draws', (ex.draws || []).map(d => `type ${esc(d.decisionType)} (exposure ${esc(d.typeExposure)}) → step ${esc(d.chosen)} of [${esc(d.steps.join(', '))}]`).join('<br>') || 'none'],
    ['Prior runs in provenance chain', (exposure.chain || []).map(c => c.run ? `${esc(c.run)}: steps ${esc((c.trainingSteps || []).join(', '))} · ${counts(c.decisionTypes)} · ${esc(c.outcome)}` : esc(c.note)).join('<br>') || 'none (baseline parent)'],
    ['Prior exposure by type', counts(exposure.decisionTypes)], ['Strategies targeted before', counts(exposure.strategiesTargeted)],
    ['Pending changes in chain', (exposure.pendingChanges || []).map(p => `${esc(p.run)} ${esc(p.candidate)} ${esc(p.strategy)}`).join('<br>') || 'none'],
    ['Held-out source', `${esc(selection.heldOutSource)}${selection.heldOutLog ? ' · ' + esc(selection.heldOutLog) : ''}`],
    ['Coverage (training / held-out)', Object.entries(selection.coverage || {}).map(([k, v]) => `${esc(k)}: ${esc(v.training)} / ${esc(v.heldOut)}${v.sufficient ? '' : ' <b class="diff-del">insufficient</b>'}`).join('<br>')],
  ] : [['Exploration', '<span class="muted">Run made before seeded exploration.</span>']]);
  const series = data.series;
  $('series-panel').hidden = !series;
  if (series) {
    $('series-status').textContent = `${series.status} · ${series.seriesId}`;
    kv('series-overview', [['Rounds', `${(series.rounds || []).filter(r => r.status === 'completed').length} / ${esc(series.settings.rounds)} completed`],
      ['Seeds', esc((series.settings.seeds || []).join(', '))], ['Initial parent memory', esc(series.settings.initialParentMemory)],
      ['Series calls (used / cap)', `${esc(series.callsUsed)} / ${esc(series.settings.maxSeriesCalls)}`], ['Stop reason', esc(series.stopReason)],
      ['Resume', `<code>python3 scripts/llm_v2_learn.py --resume-series ${esc(series.seriesId)}</code>`]]);
    $('series-rounds').innerHTML = (series.rounds || []).map(r => `<tr><td>${esc(r.round)}</td><td>${esc(r.seed)}</td><td><a href="?run=${encodeURIComponent(r.runId)}">${esc(r.runId)}</a></td><td>${esc(r.parentMemory)}</td><td>${esc(r.status)}${r.error ? ' — ' + esc(r.error) : ''}</td><td>${esc(r.outcome)}${r.pendingVersion ? ' (pending ' + esc(r.pendingVersion) + ')' : ''}</td><td>${esc(r.activeMemoryPath)}</td><td>${counts(r.trainingTypes)}${(r.coverageGaps || []).length ? `<br><span class="muted">gaps ${esc(r.coverageGaps.join(', '))}</span>` : ''}</td><td>${counts(r.modelCalls)}</td></tr>`).join('');
  }

  const ARMS = ['no-memory', 'memory'];
  const pairedBlock = r => {
    const p = r.paired;
    if (!p) return `<dt>Logged (blind) move</dt><dd>${esc(action(r.blindAction))} — ${esc(r.blindRationale)}</dd>`;
    const arms = p.arms || {};
    const review = p.review || {};
    const assess = review.arms || {};
    const cell = (arm, f) => `<td>${f(arms[arm] || {}, assess[arm] || {})}</td>`;
    const row = (label, f) => `<tr><th>${esc(label)}</th>${ARMS.map(arm => cell(arm, f)).join('')}</tr>`;
    const table = `<div class="scroll"><table><thead><tr><th></th>${ARMS.map(a => `<th>${esc(a)} arm</th>`).join('')}</tr></thead><tbody>
      ${row('Status', a => esc(a.status) + (a.error ? ' — ' + esc(a.error) : '') + ((a.blindingProblems || []).length ? ' — ' + esc(a.blindingProblems.join('; ')) : ''))}
      ${row('Choice', a => a.action ? `#${esc(a.actionId)} ${esc(action(a.action))}${a.matchesRecorded != null ? (a.matchesRecorded ? ' · <b>matches recorded</b>' : ' · differs from recorded') : ''}` : '—')}
      ${row('Goal progress (engine)', a => esc((a.goalSummary && a.goalSummary.text) || '—'))}
      ${row('Reason', a => esc(a.rationale || '—') + (a.discardedExplanation ? `<details><summary>Refused model text (goal claims not proven)</summary>${esc(a.discardedExplanation.rationale)}<br>${esc((a.discardedExplanation.issues || []).map(i => i.detail).join(' '))}</details>` : ''))}
      ${row('Missing measurement', a => esc((a.missingMeasurement && a.missingMeasurement.need) || 'none'))}
      ${row('Expectation', a => a.expectation ? esc(a.expectation.observable) + (a.expectation.conditions ? ' (' + esc(a.expectation.conditions) + ')' : '') : '—')}
      ${row('Memory offered / cited', a => `${esc((a.strategiesOffered || []).join(', ') || 'none')} / ${esc((a.strategiesCited || []).join(', ') || 'none')}`)}
      ${row('Strategy mechanics (engine)', a => esc((a.strategyVerification || []).map(s => `${s.strategy}: ${s.status}`).join(', ') || '—'))}
      ${row('Cases offered / fetched', a => `${esc((a.caseRefsOffered || []).join(', ') || 'none')} / ${esc((a.caseRefsFetched || []).join(', ') || 'none')}`)}
      ${row('Excluded (isolation)', a => esc([...(a.excludedCaseIds || []), ...(a.excludedStrategies || [])].join(', ') || 'none'))}
      ${row('Model / calls', a => `${esc(a.model)} (${esc(a.effort)}) · ${esc(a.modelCalls ?? '—')}`)}
      ${row('Reviewer assessment', (a, s) => s.assessment ? `<b>${esc(s.assessment)}</b>${s.memoryEffect ? ' · memory ' + esc(s.memoryEffect) : ''} — ${esc(s.explanation)}` : '—')}
    </tbody></table></div>`;
    const missed = (review.missedOpportunities || []).map(m => `#${esc(m.actionId)} missed by ${esc(m.missedBy.join(', '))} — ${esc(m.why)}`).join('<br>');
    return `<dt>Paired blind arms</dt><dd>${esc(p.state)}${p.problem ? ' — ' + esc(p.problem) : ''}${table}</dd>
      ${review.arms ? `<dt>Missed opportunities</dt><dd>${missed || 'none named'}</dd>` : ''}`;
  };
  $('reviews').innerHTML = (data.reviews || []).map(r => `<div class="case"><strong>Step ${esc(r.step)}</strong>${r.decisionType ? ' · ' + esc(r.decisionType) + ' (' + esc(r.selectionMode) + ')' : ''} · ${esc(r.status)} · ${esc(r.reviewMode)} · ${esc(r.reviewSource)} · ${esc(r.reviewModel && r.reviewModel.model)} (${esc(r.reviewModel && r.reviewModel.effort)}) · ${esc(r.durationMs)} ms
    ${r.error ? `<p class="diff-del">${esc(r.error)}</p>` : ''}
    <p>${signals(r.signals)}</p>
    <dl class="kv">${pairedBlock(r)}
    <dt>Revealed move</dt><dd>${esc(action(r.recordedAction))}${r.recordedRationale && r.recordedRationale.text ? ` — “${esc(r.recordedRationale.text)}” (${esc(r.recordedRationale.author)})` : ''}</dd><dt>Verdict</dt><dd>${esc(r.verdict)}</dd>
    <dt>Proposal</dt><dd>${js(r.proposal)}</dd>${r.strategyGenerator ? `<dt>Strategy Generator</dt><dd>${js(r.strategyGenerator)}</dd>` : ''}<dt>Applicability</dt><dd>${esc(r.applicability)}</dd>
    <dt>Decision impact</dt><dd>${esc(r.decisionImpact)}</dd><dt>Exceptions</dt><dd>${esc((r.exceptions || []).join(' | '))}</dd></dl>
    <details><summary>Raw review response</summary><pre>${esc(r.reviewRawText)}</pre></details></div>`).join('') || '<p class="muted">No reviews yet.</p>';

  const candidates = (data.candidates || {}).candidates || [];
  const novelty = n => n ? `<p><em>Novelty:</em> <b>${esc(n.decision)}</b> (reviewer ${esc(n.reviewerDecision || 'not stated')}, ${esc(n.source)})${n.newClaim ? ' — claim: ' + esc(n.newClaim) : ''}${n.closestExisting ? ' · closest ' + esc(n.closestExisting) : ''}</p><ul>${(n.checks || []).map(k => `<li>${k.duplicate ? '✗ duplicate' : '✓'} <b>${esc(k.check)}</b>${k.informational ? ' (info)' : ''}: ${esc(k.detail)}</li>`).join('')}</ul>` : '';
  $('candidates').innerHTML = candidates.map(c => `<div class="case"><strong>${esc(c.id)}</strong> · step ${esc(c.step)}${c.decisionType ? ' · ' + esc(c.decisionType) : ''} · ${esc(c.kind)} ${esc(c.strategy || '')} ${c.tag ? '(' + esc(c.tag) + ')' : ''}${c.changeClass ? ' · ' + esc(c.changeClass) : ''} · <span class="badge">${esc(c.status)}</span>${c.mechanics ? ` · mechanics check: ${esc(c.mechanics)}` : ''}
    <p>${esc(c.reason)}</p>${c.revisedSummary ? `<p><em>Revised summary:</em> ${esc(c.revisedSummary)}</p>` : ''}
    ${c.downgradedFrom ? `<p class="muted">Downgraded from ${esc(c.downgradedFrom.kind)} ${esc(c.downgradedFrom.strategy || '')}${c.downgradedFrom.revisedSummary ? ': ' + esc(c.downgradedFrom.revisedSummary) : ''}</p>` : ''}${novelty(c.novelty)}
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
      ${b.note ? `<dt>Note</dt><dd>${esc(b.note)}</dd>` : ''}
      ${b.verdict ? `<dt>Verdict</dt><dd><b>${esc(b.verdict)}</b> — ${esc(b.why)}</dd>` : ''}
      ${b.coverage ? `<dt>Focused coverage</dt><dd>${esc(b.coverage.focusedStates)} of ${esc(b.coverage.heldOutStates)} held-out states match ${esc((b.coverage.focusTypes || []).join(', ') || 'any type')} (need ${esc(b.coverage.minFocused)})</dd>` : ''}
      ${b.paired ? `<dt>Paired outcome</dt><dd>${esc(b.paired.changedDecisions)} changed decisions · ${esc(b.paired.pairedWins)} wins / ${esc(b.paired.pairedLosses)} losses · mean paired goal delta ${esc(b.paired.meanPairedGoalDelta)} (threshold ${esc(b.paired.minEffect)})</dd>` : ''}
      <dt>Case-only / registered / rewrite versions</dt><dd>${esc((v.caseOnly || {}).version || '—')} / ${esc((v.registered || {}).version || '—')} /${esc((v.behavioralEdits || {}).version || '—')}</dd></dl>
      ${arms ? `<div class="scroll"><table><thead><tr><th>Arm</th><th>Decisions</th><th>Failures</th><th>Route confusions</th><th>Human agreements</th><th>Human-comparable</th><th>Goal delta (single outcomes)</th></tr></thead><tbody>${arms}</tbody></table></div>` : ''}
      ${(b.pairedStates || []).length ? `<div class="scroll"><table><thead><tr><th>Step</th><th>Type</th><th>Parent action</th><th>Candidate action</th><th>Changed</th><th>Paired deltas</th><th>Mean</th></tr></thead><tbody>${b.pairedStates.map(s => `<tr><td>${esc(s.step)}</td><td>${esc(s.decisionType)}</td><td>${esc(action(s.parentAction))}</td><td>${esc(action(s.candidateAction))}</td><td>${esc(s.changed)}</td><td>${esc(((s.paired || {}).pairedDeltas || []).join(', '))}</td><td>${esc((s.paired || {}).meanPairedDelta)}</td></tr>`).join('')}</tbody></table></div>` : ''}`;
  }

  $('memory').innerHTML = (data.memory || []).map(m => `<div class="case"><strong>${esc(m.version)}</strong> · ${esc(m.status)}${m.changeClass ? ' · ' + esc(m.changeClass) : ''} · parent ${esc(m.parent)} · ${esc(m.createdUtc)}${m.candidates ? ' · from ' + esc(m.candidates.join(', ')) : ''}${m.diff ? diffBlock(m.diff) : ''}</div>`).join('') || '<p class="muted">No memory versions yet.</p>';
  const authoring = data.toolAuthoring || [];
  const authorStage = ((run.stages || {}).author || {}).summary || {};
  $('tool-author-status').textContent = authorStage.status === 'not-configured' ? 'not configured (run predates the Tool Author)'
    : authorStage.status ? `${authoring.filter(a => a.modelCalled).length} call(s) · pool ${esc((authorStage.budget || {}).used)}/${esc((authorStage.budget || {}).limit)}${authorStage.enabled === false ? ' · disabled' : ''} · episode author: ${authorStage.episode ? esc(authorStage.episode.outcome) + (authorStage.episode.outcome === 'not-configured' ? ' (run predates it)' : '') : 'not configured (run predates it)'}` : '';
  const episodeBlock = a => a.kind !== 'episode' ? '' : `
    <p class="muted">Episode ${esc(a.episodeFingerprint)} · ${esc((a.episode || {}).gameLog)} · ${esc((a.episode || {}).steps)} steps · game ${esc((a.episode || {}).gameStatus || '—')} · reviewer hints ${esc((a.reviewerHints || {}).count ?? 0)}</p>
    ${a.evidence ? `<p>Evidence steps: ${(a.evidence.steps || []).map(s => `${esc(s.step)} (${esc(s.decisionType)}; ${esc(s.pickedBecause)})`).join(' · ')} · ${esc(a.evidence.supportedContexts)}/${esc(a.evidence.contexts)} supported contexts</p>` : ''}
    ${a.answer && a.answer.missingMeasurement ? `<p><em>Missing measurement:</em> ${esc(a.answer.missingMeasurement)} · inputs ${esc((a.answer.inputs || []).join(', '))}</p>` : ''}
    ${a.answer && (a.answer.evidenceRefs || []).length ? `<ul>${a.answer.evidenceRefs.map(r => `<li>step ${esc(r.step)}${r.contextRef ? ' · ' + esc(r.contextRef) : ''}: ${esc(r.why)}</li>`).join('')}</ul>` : ''}
    ${a.answer && (a.answer.consideredGaps || []).length ? `<ul>${a.answer.consideredGaps.map(g => `<li>${esc(g.gap)}: ${esc(g.why)}</li>`).join('')}</ul>` : ''}`;
  const authorTitle = a => a.kind === 'episode'
    ? `<strong>Episode Tool Author${['authored', 'gate-rejected'].includes(a.outcome) ? ' · ' + esc(a.name) : ''}</strong>`
    : `<strong>${esc(a.candidate)} · ${esc(a.name)}</strong> · step ${esc(a.step)}`;
  const sensors = data.missingSensors || [];
  const sensorBlock = sensors.length ? `<div class="case"><strong>Missing sensors (${sensors.length})</strong><ul>${sensors.map(s => `<li><b>${esc(s.sensor)}</b> · ${esc(s.status)}: ${esc(s.why)}<br><em>Next step:</em> ${esc(s.nextStep)}<br><span class="muted">${(s.requestedBy || []).map(r => `${esc(r.source)} (${esc(r.detail)})${(r.evidenceRefs || []).length ? ' ' + esc(r.evidenceRefs.map(e => e.contextRef || `step ${e.step}`).join(', ')) : ''}`).join(' · ')}</span></li>`).join('')}</ul></div>` : '';
  $('tool-author').innerHTML = sensorBlock + authoring.map(a => `<div class="case">${authorTitle(a)}${a.decisionType ? ' · ' + esc(a.decisionType) : ''} · <span class="badge">${esc(a.outcome)}</span>${a.modelCalled ? ` · ${esc(a.model && a.model.model)} (${esc(a.model && a.model.effort)})${a.timing ? ' · ' + esc(a.timing.wallMs) + ' ms' : ''}` : ' · no call'}
    <p>${esc(a.reason)}</p>${episodeBlock(a)}
    <p class="muted">Spec ${esc(a.specFingerprint || '—')}${a.sourceFingerprint ? ' · source ' + esc(a.sourceFingerprint) : ''} · executed ${esc(a.executed)} · promoted ${esc(a.promoted)}</p>
    ${a.spec && a.spec.toolSpec ? `<p><em>toolSpec:</em> ${js(a.spec.toolSpec)}</p>` : ''}
    ${(a.missingInputs || []).length ? `<p class="diff-del">Missing / unsupported inputs: ${a.missingInputs.map(m => esc(m.input) + (m.matched ? ' (“' + esc(m.matched) + '”)' : '') + (m.why ? ' — ' + esc(m.why) : '')).join('; ')}</p>` : ''}
    <ul>${((a.eligibility || {}).checks || []).map(k => `<li>${k.passed ? '✓' : '✗'} <b>${esc(k.check)}</b>: ${esc(k.detail)}</li>`).join('')}</ul>
    ${a.gate ? `<p>AST gate: ${a.gate.passed ? '✓ passed' : '✗ ' + esc(a.gate.reasons.join('; '))}</p>` : ''}
    ${(a.fixtures || []).length ? `<p>Fixtures: ${a.fixtures.map(f => `${esc(f.name)} (${esc(f.role)}, expect ${esc(f.expectCount)}${f.contextRef ? ', ' + esc(f.contextRef) : ', inline'})`).join(' · ')}</p>` : ''}
    ${a.runtimeDependency ? `<p class="diff-del">Runtime dependency: ${esc(a.runtimeDependency.note)}</p>` : ''}
    ${a.handoff ? `<pre>${esc([a.handoff.command, ...(a.handoff.then || [])].join('\n'))}</pre>` : ''}
    ${a.sourceText ? `<details><summary>Gated source (not executed)</summary><pre>${esc(a.sourceText)}</pre></details>` : ''}
    ${a.promptText ? `<details><summary>Prompt</summary><pre>${esc(a.promptText)}</pre></details>` : ''}
    ${a.rawResponseText ? `<details><summary>Raw response</summary><pre>${esc(a.rawResponseText)}</pre></details>` : ''}</div>`).join('') || '<p class="muted">No Tool Author records (no tool proposals and no episode call recorded).</p>';
  $('proposals').innerHTML = (data.detectorProposals || []).map(p => `<div class="case"><strong>${esc(p.name)}</strong> · ${esc(p.status)} · from ${esc(p.fromCandidate)} (step ${esc(p.step)})${p.toolAuthor ? ' · author ' + esc(p.toolAuthor.outcome) : ''}<p>${esc(p.summary)}</p><pre>${esc((p.nextSteps || []).join('\n'))}</pre></div>`).join('')
    + candidates.filter(c => ['unresolved', 'pending-comparison', 'superseded', 'retired-inconclusive'].includes(c.status)).map(c => `<div class="case"><strong>${esc(c.id)}</strong> · ${esc(c.status)} · step ${esc(c.step)}${c.strategy ? ' · ' + esc(c.strategy) : ''}<p>${esc(c.reason)}</p></div>`).join('') || '<p class="muted">Nothing retained.</p>';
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
    $('run').innerHTML = data.runs.map(r => `<option value="${esc(r.runId)}">${esc(r.runId)} · ${esc(r.status)}${r.activation ? ' · ' + esc(r.activation) : ''}${r.series ? ' · series round ' + esc(r.series.round) : ''}${r.fake ? ' · fake' : ''}</option>`).join('');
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
