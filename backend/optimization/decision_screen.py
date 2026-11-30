"""Compare weight candidates on visible starting boards without full episodes."""
from match3 import Match3
from agents.match3.registry import IMPLEMENTATIONS


def changed_choices(agent_id, incumbent, candidate, levels, seeds):
    """Return changed top choices, scoring each board once.

    Contribution values are fixed for these additive policies. Reweight only the
    returned terms and preserve the original seeded tie breaker.
    """
    recommend, _ = IMPLEMENTATIONS[agent_id]
    changed = total = 0
    for level in levels:
        for seed in seeds:
            env = Match3(level)
            env.reset(seed)
            rows = recommend(env, incumbent)['ranking']
            if not rows:
                continue
            def key(row):
                score = sum(term['value'] * candidate['weights'][term['id']]
                            for term in row['contributions'])
                return score, row['randomScore']
            total += 1
            changed += max(rows, key=key)['action'] != rows[0]['action']
    return dict(changed=changed, total=total)
