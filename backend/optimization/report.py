"""Render a developer-facing audit report from a completed fitting run."""

def render(dataset,results,candidate):
    before=results['baseline'];after=results['candidate'];names=dataset['strategyIds']
    lines=[f"# {dataset.get('agentId','human-v2')} weight-fitting experiment",'',
           'This is an offline imitation experiment on recorded human states. The candidate is not installed in the live agent.',
           '',f"Policy: `{dataset['policyId']}`. Baseline hash: `{dataset['parameterHash']}`.",
           f"Candidate hash: `{results['candidateParameterHash']}`.",'',
           '| Metric | Original V2 | Fitted candidate |','|---|---:|---:|',
           f"| Exact action agreement | {before['matches']}/{before['count']} ({before['agreement']:.1%}) | {after['matches']}/{after['count']} ({after['agreement']:.1%}) |",
           f"| Mean human-action rank | {before['meanRank']:.4f} | {after['meanRank']:.4f} |",
           f"| Mean positive score deficit | {before['meanPositiveGap']:.6f} | {after['meanPositiveGap']:.6f} |",
           f"| Decisions with margin >= 1 | {before['strictMarginDecisions']} | {after['strictMarginDecisions']} |",'',
           'Score deficits use each model’s own score scale; they are optimization diagnostics, not an independent performance measure.',
           f"Selected lambda: {results['selectedRegularization']}; sweep: {results['selectedSweep']}.",
           f"All {results.get('runtimeVerifiedDecisions',0)} decisions were checked through the actual recommendation path with candidate weights.",
           f"Strict-margin feasibility: {results['strictFeasibility']}.",
           f"Feature collisions plus fixed tie-breaks bound achievable exact matches to at most {after['exactMatchUpperBound']}/{after['count']}. This is an upper bound, not an achieved optimum.",
           'Identical feature vectors prove that strict separation is impossible for those pairs. They do not prove that every exact-action match is impossible: the seeded tie-break can still favor the human action.',
           '', '## Weight changes','', '| Strategy | Original | Candidate |','|---|---:|---:|']
    for n in names:lines.append(f"| `{n}` | {dataset['parameters']['weights'][n]:.6f} | {candidate['weights'][n]:.6f} |")
    lines+=['','## Decisions','',
            'Steps below are one-based. Rank uses the actual seeded tie-break. A positive gap means an alternative has a higher score; zero gap can still lose on a tie.',
            '', '| Episode | Step | Original rank | Candidate rank | Candidate gap | Identical alternatives |',
            '|---|---:|---:|---:|---:|---:|']
    for b,a in zip(before['decisions'],after['decisions']):
        lines.append(f"| `{a['episode'][:8]}` | {a['step']+1} | {b['rank']} | {a['rank']} | {a['gap']:.6f} | {len(a['identicalFeatureAlternatives'])} |")
    lines+=['','## Unmatched decisions: scoring evidence','']
    for d,a in zip(dataset['decisions'],after['decisions']):
        if a['match']:continue
        human=d['candidates'][d['humanIndex']]
        winner=next(c for c in d['candidates'] if c['action']==a['preferredAction'])
        differences=[(n,h,v,(h-v)*candidate['weights'][n]) for n,h,v in zip(names,human['values'],winner['values'])]
        differences.sort(key=lambda x:x[3])
        lines += [f"### {a['episode'][:8]}, step {a['step']+1}",'',
                  'Recorded explanation: '+a['reason'].replace('\n',' / '),'',
                  f"Human: `{a['humanAction']}`. Agent: `{a['preferredAction']}`. Human rank: {a['rank']}.",'',
                  '| Term | Human value | Agent value | Contribution difference (human − agent) |',
                  '|---|---:|---:|---:|']
        nonzero=[x for x in differences if abs(x[3])>1e-10]
        for n,h,v,delta in nonzero:lines.append(f'| `{n}` | {h:.6f} | {v:.6f} | {delta:.6f} |')
        if not nonzero:lines.append('| Equal weighted scores; seeded tie-break decides | | | 0 |')
        lines.append('')
    lines+=['## Interpretation','',
            'All reported decisions are training data. No held-out generalization or game win-rate claim follows from these numbers. The fit adjusts only existing weights of the selected version; it does not learn new features, change thresholds, parse explanations again, or change the environment.',
            'The squared pairwise hinge objective is convex with nonnegative weights. Iterative coordinate descent minimizes that surrogate, not the discontinuous exact-agreement metric. Candidate selection prioritizes exact agreement, then mean rank, then mean positive gap, then distance from original weights across lambda settings. This is best among visited checkpoints, not a proof of maximum possible agreement.',
            'Unregularized flat coordinates keep their original values. Such values are retained defaults, not estimates supported by the demonstrations.',
            'Historical directional trajectories reconstruct the original recorded states. Actions are then canonicalized and evaluated with current unordered-swap semantics. This fits current behavior on old states; it does not recreate the human’s original directional outcome intent.',
            '', '## Artifacts','',
            '- `dataset.json`: verified state-derived candidate feature matrix, source hashes and extraction code hashes.',
            '- `results.json`: all optimization histories, chosen checkpoint and per-decision metrics.',
            '- `candidate.parameters.json`: proposed weights, with all other parameters unchanged.',
            '- `report.md`: this automatically generated audit.', '']
    return '\n'.join(lines)
