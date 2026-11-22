# Human rationale → scoring: implementation review

Date: 2026-11-22. Policy: `human-rationale-v1`, UI selection: `human-v1`.
This describes the current executable implementation, not a proposed redesign.

## 1. What was actually learned?

There is no fitted model, rule induction algorithm, or online learning here.
The LLM-assisted development step interpreted your explanations and implemented
three additional scoring terms. Weights were chosen manually, without search.
At runtime the agent reads the board, computes features for every legal action,
and ranks actions. It does not read explanation text or query an LLM.

The architecture is additive:

    human_score(s,a) = prior_score(s,a) + rationale_delta(s,a,A(s))

Prior is preserved. The delta depends on the available action set as well as the
individual action, because one rule asks whether another productive setup exists.
This is a contextual ranking heuristic, not a standalone state-value function.

## 2. Source evidence and exact mapping

Source episode: `3e0c866a4b9642e28113d4b04e88f3c8`, environment 0.8.0,
11 decisions in one completed game. Indices below are zero-based. Repeated opening
prefixes in other recordings were excluded as duplicate evidence; pre-0.8 episodes
were excluded because rocket orientation changed.

| Your recorded rationale | Decisions | Implementation |
| --- | --- | --- |
| Clear neighbor obstacles | 0 | Existing `open_board` contribution; no new term |
| Create a rocket that will clear a lot of obstacles | 1, 3 | New `human_aimed_special`: reward goal reach of a created special |
| Clear obstacles with a special item | 2, 7, 8, 10 | Existing objective/blocker terms; no new term |
| Before activating a special item, don't miss a good opportunity | 4, 6 | New `human_defer_special`: conditional penalty on unproductive special use |
| Generate disco ball | 5 | New `human_color_ball`: explicit extra bonus for creating a color ball |
| Generate a special item | 9 | Existing `build_special` term; no new term |

“Already covered” means that Prior expresses a related preference. It does not
mean the policy reproduces your specific move or your complete intent. No rejected
alternative annotations were available in this source episode.

## From rationale to decision: explicit mapping

This section explains v1. “Your statement” is the recorded rationale; “my
interpretation” identifies choices made while implementing it. The examples are
hypothetical comparisons that isolate a mechanism, not replays of the recorded
game. Unless stated otherwise, at least five moves remain and other scores are equal.

### R1 — Clear neighbor obstacles

**Your statement and clarified intent:** “Clear neighbor obstacles.” You later
clarified: “I want to hit obstacles because I do not see a better opportunity at
that moment.” Obstacle damage is therefore a fallback when no stronger opportunity
is recognized.

**My v1 interpretation:** I added no new rule, assuming Prior's `open_board`
contribution already covered the rationale. That assumption lost the fallback condition.

**Algorithm:** Compute the first effect of every legal action. For a normal match,
include crates adjacent to affected tiles; for a special action, count obstacle
hits within its footprint. Deduplicate by obstacle type and coordinate. Call the
result `b`. This is not a full transition or an exact total of damaged layers.

**Score:** `open_board = 3 × min(1, b/3)`, added for every action.
One hit gives +1, two give +2, and three or more give +3. Hits on active goal types
also earn `objective_progress = 10 × min(1, g/3)`.

**Decision effect:** If A hits two non-goal crates and B hits one, this term gives
A +2 and B +1. A retains its +2 even when another strategy identifies a stronger
opportunity in B; the terms simply compete in the sum.

**Meaning lost:** The code says “always reward damage,” not “prefer damage when
no better opportunity exists.” Despite its name, `open_board` does not measure
whether access actually improves. For the next version, the fallback intent is
confirmed; **how to recognize a better opportunity and implement the fallback
remains undecided**. Treating all obstacle types equally is also not implied by
your clarification.

### R2 — Create a rocket that will clear a lot of obstacles

**Your statement:** Create a rocket that can clear many obstacles.

**My v1 interpretation:** I narrowed “obstacles” to active goal cells, generalized
“rocket” to every created special type, and approximated future clearing using
current-board geometry. These are additional implementation assumptions.

**Algorithm:** Ask the engine which specials the candidate's first match creates
and at which coordinates. Compute each special's effect footprint at its creation
coordinate on the current board. Count distinct visible active-goal coordinates:
`r = |union(footprint ∩ active_goal_cells)|`. Do not simulate gravity or a later turn.

**Score:** New term `human_aimed_special = 5 × min(1, r/3) × t`.
Here `t` is the remaining-move discount: 1 with at least five moves remaining,
and 0 on the last move. Prior's generic creation reward is added separately.

**Decision effect:** If A creates a rocket reaching three goal cells and B creates
one reaching one goal cell, their new bonuses are +5 and +1.667. A gains a 3.333
advantage from this term. If B reaches only non-goal crates, its new bonus is zero.

**Meaning lost:** The rocket may fall into another row or column; the code does
not check this. It does not verify future activation or actual obstacle clears.
Reach 3 and reach 8 receive the same score.

### R3 — Clear obstacles with a special item

**Your statement:** Use a special item to clear obstacles.

**My v1 interpretation:** I added no new term and relied on Prior's hit rewards.

**Algorithm:** Compute the first footprint of the activated or swapped special.
Derive obstacle hits `b` and hits on active goal types `g`. Neither includes
recursive special effects, refill or later cascades.

**Score:** `3 × min(1,b/3) + 10 × min(1,g/3)`.
Prior additionally penalizes special use by −1 when no blocker is hit. R4 can
apply another conditional penalty.

**Decision effect:** A special hitting three goal obstacles earns +3+10=+13
from these terms; one hitting three non-goal obstacles earns +3. Equal obstacle
counts therefore differ by 10 points. Other contributions still affect the total.

**Meaning lost:** A hit is not necessarily a clear. The sensor does not separately
reward finishing an obstacle: one hit on a three-layer stone can count as the same
unit as removing a one-layer obstacle. The strength of goal prioritization is not
specified by this rationale alone.

### R4 — Before activating a special item, don't miss a good opportunity

**Your statement:** Check for a good opportunity before activating a special.

**My v1 interpretation:** I defined a good opportunity as creating a goal-reaching
special or a color ball. Instead of constructing a plan, I penalized some actions
that spend existing specials.

**Algorithm:** Evaluate normalized created-special goal reach and color-ball
creation for every legal action. Find the strongest opportunity:
`B = max_a(max(min(1,r(a)/3), color(a)) × t)`.
For each candidate, check whether it uses an existing special and has fewer than
one estimated immediate goal hit.

**Score:** If that condition holds, `human_defer_special = −2 × B`; otherwise 0.
This penalizes special-use candidates rather than directly rewarding a particular
alternative move.

**Decision effect:** Suppose the setup candidate scores 4 from other terms and
activation scores 5. With `B=1` and no activation goal hit, activation falls to
5−2=3, so setup wins with 4. If activation originally scored 8, it would still
win with 6. Deferral is a soft preference, not a constraint.

**Meaning lost:** One goal hit removes the entire penalty. There is no check that
the setup preserves the existing special, survives until the next turn, or improves
a later combination. Opening access, moving a special and preparing a combo are
not recognized as opportunities unless they trigger these two creation features.

### R5 — Generate disco ball

**Your statement:** Create a disco ball.

**My v1 interpretation:** Add a fixed preference for color-ball creation on top of
the generic creation reward. I chose the bonus magnitude.

**Algorithm:** Check whether the first match creates a special with `type='color'`.
Set `d=1` if it does, otherwise 0. The board's color distribution does not change
this flag or the fixed bonus.

**Score:** New term `human_color_ball = 5 × d × t`.
Prior already gives color creation `4 × t`, yielding +9×t before any reach bonus.

**Decision effect:** If A creates a color ball and B creates a bomb, with no goal
reach or other differences, their creation-related scores are +9 and +3.2. Of the
5.8-point difference, 5 comes from the new rule and 0.8 from Prior's type values.

**Meaning lost:** A situational preference has become a general creation bonus.
Its magnitude was not fitted to demonstrations. If the color-ball reach sensor
also triggers R2, that contributes an additional reward.

### R6 — Generate a special item

**Your statement:** Create a special item.

**My v1 interpretation:** Reuse Prior's `build_special` term and its predefined
relative values for special types.

**Algorithm:** Find specials created by the first match, sum their type values,
cap the sum at 1 and apply the remaining-move discount. Values are rocket=0.6,
bomb=0.8, propeller=0.5 and color=1. You did not specify this ordering.

**Score:** `build_special = 4 × min(1, Σ special_value) × t`.

**Decision effect:** With other scores equal, a rocket-creating action receives
+2.4 and a bomb-creating action +3.2; the bomb leads by 0.8. If the rocket reaches
active goals, R2 can reverse the preference. One action can receive rewards from
multiple rationale-related terms.

**Meaning lost:** Bomb > rocket > propeller, the cap at 1, and the remaining-move
discount are inherited assumptions. V1's special preferences therefore do not
follow solely from your instruction to create a special.

### What this mapping reveals

V1 did not implement six independent strategies from six rationales. It delegated
three to Prior and introduced three new terms. Assessing how faithfully the score
represents your intent therefore requires examining Prior's assumptions too.
We agreed to build the next version without that dependency. None of the v1
formulas documented here is automatically approved for the next version.

## 3. Exact score

Let:

- `m`: remaining moves before the action.
- `g(a)`: estimated immediate hits on active goal types.
- `b(a)`: estimated immediate blocker hits.
- `c(a)`: first-effect tile clear count.
- `C(a)`: specials created by the first match.
- `u(a)`: whether the action uses an existing special, including swaps/combos.
- `r(a)`: distinct current-board goal cells in created-special footprints.
- `d(a)`: 1 if the first match creates a color ball, otherwise 0.

Define the preparation discount:

    t(m) = min(1, max(0, m-1) / 4)

It is 0 on the last move, then 0.25, 0.5, 0.75, and 1 for m ≥ 5.
The same discount already exists in Prior.

Prior's complete score with current parameters is:

    P(a) = 10 min(1, g(a)/3)
         +  3 min(1, b(a)/3)
         +  4 min(1, Σ value(x), x∈C(a)) t(m)
         +    min(1, c(a)/20)
         -    I[u(a) and b(a)=0]

Special values: rocket-h/rocket-v 0.6, bomb 0.8, propeller 0.5, color ball 1.
Goal and blocker rewards deliberately overlap. A goal hit can earn both terms.

The three new terms are:

    A(a) = min(1, r(a)/3) t(m)
    D(a) = d(a) t(m)
    B(s) = max over legal a of max(A(a), D(a))

    Δ(a) = 5 A(a) + 5 D(a)
           - 2 B(s) I[u(a) and g(a)<1]

    H(a) = P(a) + Δ(a)

The best-creation value B uses a maximum, not A+D, even though both bonuses
can be added to an action's own score. Ties use the same seeded random priority
as Prior. No action coordinates or demonstration IDs occur in the scoring code.

## 4. What the sensors really measure

### Immediate hits

`g` and `b` inspect the first match or power-up footprint, with current obstacle
layers. A hit is not necessarily a cleared obstacle: a multi-layer obstacle can
survive. Adjacent crates are included for normal matches. Covered cells are
excluded; special chains are not recursively expanded. Gravity, refill and
subsequent cascades are excluded.

### Created-special reach

For every newly created special, the helper asks the engine for its effect
footprint at the creation coordinate, on a private copy of the current board.
It counts the union of positions containing currently active goal types.

Important consequences:

- “A lot of obstacles” was narrowed to **active objective cells**, not all blockers.
  In the default level, central chains count; the surrounding non-goal crates do not.
- The rule applies to all created special types, not only rockets.
- Overlapping footprints count each coordinate once. Multiple goal layers at the
  same coordinate also count once.
- The position is the creation position before gravity. The agent does not predict
  where the special will settle, whether it survives, or whether it can be activated.
- Special effects use the engine rules. Rocket orientation is inherited from the
  engine; no separate orientation mapping was added to the policy.
- Stochastic footprints use independent deterministic policy randomness. This is
  one sampled footprint, not an expected value and not the game's future RNG.
- The color-ball footprint is evaluated on the current board, not a board with
  the hypothetical special placed and the match resolved. Its reach is a proxy.

Thus `r(a)` is geometric potential under a simplified snapshot, not expected
future objective damage. Computing it is not lookahead.

## 5. Numerical examples

Assume m ≥ 5 so t=1. These isolate the added terms; Prior still affects ranking.

| Candidate | Features | Added score Δ |
| --- | --- | --- |
| Create rocket reaching 3 goal cells | r=3, d=0, u=0 | +5 |
| Create rocket reaching 1 goal cell | r=1, d=0, u=0 | +1.667 |
| Create rocket reaching only non-goal crates | r=0, d=0, u=0 | 0 |
| Create color ball, no counted goal reach | r=0, d=1, u=0 | +5 |
| Spend special, no goal hit, B=1 | u=1, g=0 | −2 |
| Spend special, at least one goal hit, B=1 | u=1, g≥1 | 0 |
| Spend special, no productive creation available | u=1, g=0, B=0 | 0 |

A color ball already earns up to +4 from Prior's creation term. The new +5 is an
additional preference, not a replacement: total creation-related reward can be
+9, plus any reach bonus and immediate-effect terms.

The deferral rule does not ban special use or guarantee that a setup wins.
A sufficiently valuable immediate activation can still rank first. An activation
hitting non-goal blockers but no goals can receive this new penalty, even though
Prior rewards its blocker hits. Conversely, one estimated goal hit entirely
removes the penalty, irrespective of how strong the alternative setup is.

On the last move all three new terms vanish: H=P. At m=3, preparation bonuses
and B-dependent penalties are half their full magnitude.

## 6. Gaps between your explanation and my encoding

1. **Opportunity is narrowly defined.** Only goal-reaching special creation or
   color-ball creation qualifies. Opening access, moving an existing special,
   arranging a combo, or preserving a rare match does not qualify by itself.
2. **Deferral has no causal plan.** The agent never verifies that doing the setup
   first preserves the special for the next turn or improves its later activation.
3. **Target reach is before gravity.** A rocket can receive a bonus for a line
   it will leave after falling. This is the most direct sensor approximation.
4. **No calibrated trade-off.** Weights 5/5/2 and cutoffs 3/1 are hypotheses.
   Saturation discards distinctions between reach 3 and reach 8; a fixed one-hit
   threshold makes deferral discontinuous.
5. **Existing and new preferences overlap.** Color creation and goal-oriented
   special creation receive multiple bonuses. The experiment tests this complete
   extension, not three independent causal contributions.
6. **No behavioral fitting.** There is no loss enforcing the 11 chosen moves or
   their pairwise preference over rejected candidates. Rules were generalized
   from language, not inferred by solving constraints from demonstrations.

These are implementation choices made in translating your text, not additional
claims you explicitly supplied. In particular, the narrowing from obstacles to
goals and the all-or-nothing deferral exception deserve your review.

## 7. Execution cost and verification scope

For each legal action, Prior computes immediate features. The human policy then
computes human features for every action, recomputing the strategic features and
copying the environment for footprint analysis. It is not a single lightweight
arithmetic pass: repeated deep copies and engine feature extraction dominate the
cost. The cross-action maximum is O(number of legal actions); there is no search
through sequences. A reported zero full-simulation count does not imply zero
engine analysis work.

The existing human-policy unit test checks reach preference, color preference,
last-move suppression, conditional penalties, and the one-goal-hit exception.
It does not establish post-gravity reach accuracy, optimality, agreement with
your demonstrations, or the independent benefit of each new rule. No new test
run or policy change was performed for this documentation review.

## 8. How to use this report in the next iteration

First review whether the three translations match your intent. For changes,
record: original reason → intended condition → sensor definition → formula →
exceptions → parameters → evaluation result. Keep the current policy frozen as
v1. Sensor corrections and strategic changes should be distinguishable from
parameter-only tuning; otherwise a better score will be hard to attribute.

The next action-only comparison should use the same 11 demonstrated decisions
without explanation fields and without exposing this rationale-derived policy
to the synthesis context. That comparison is still a pilot from one human game.

## Source map

- `backend/agents/match3/policy.py`: `recommend_human`, `human_contributions`,
  `STRATEGIES`, and Prior's contribution functions.
- `backend/agents/match3/helpers.py`: `human_strategy_features`,
  `strategic_features`, `analyze_action`.
- `backend/agents/match3/parameters.json`: all numerical values above.
- `tests/test_human_policy.py`: current focused unit checks.
- `docs/HUMAN_AGENT_V1.md`: provenance of the original rule extension.

The implementation is authoritative if later revisions diverge from this dated
report. This document describes v1; it does not modify historical records.
