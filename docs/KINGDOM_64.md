# Royal Kingdom 64 research adaptation

Selection: `royal-kingdom-64`. Current environment version: `0.12.0`.
Other levels retain their existing version and rules.

The user's screenshot defines a 9-column, 11-row masked board with 30 moves:

- Three 11-cell columns at zero-based columns 2–4.
- 34 two-hit lanterns on the right-hand staircase.
- Four turtles at `(3,5)`, `(2,6)`, `(1,7)`, `(0,8)`.
- Six absent cells below the left two columns and six in the upper-right staircase.
- All 16 visible left-hand normal tile colors are transcribed exactly.

Reference: `levels/reference/royal-kingdom-64.json`. The top-level level goal is
three columns, not 33 separate column cells.

## Confirmed behavior and source boundaries

The [official Column description](https://dreamgames.helpshift.com/hc/en/6-royal-kingdom-1676903479/faq/196-column/)
says adjacent matches crush the column until its base is cleared. The user
confirmed that each hit shrinks it by one cell. In this adaptation the topmost
occupied cell is removed; one grouped column receives at most one hit in a
resolution wave, even if a blast touches several of its cells. Direct-blast
support and per-wave grouping are explicit prototype conventions.

The [official Turtle description](https://dreamgames.helpshift.com/hc/en/6-royal-kingdom-1676903479/faq/202-turtle/)
says turtles are collected by clearing tiles below them and bringing them to the
bottom. Turtles are represented as movable non-matching items, preserve identity
through gravity, survive blasts, and collect only at the lowest playable cell of
their column—not above a remaining lantern. Allowing their ordinary swaps when
the swap creates a valid match is a prototype convention.

Lanterns use the existing two-hit adjacent-match/direct-blast rule and fall under gravity while retaining their remaining layers. They are not solid gravity barriers; columns remain solid. Five-color
prototype refill, power-ups, independently refilled fixed-solid-separated segments,
unknown commercial spawn probabilities and dead-board regeneration remain
adaptation limitations. This is not a claim of exact official Level 64 behavior.

## Implementation and records

`backend/level_loader.py` reads layout data. Shared engine modules under
`backend/mechanics/` own grouped-column damage and item gravity/collection.
The same items behave identically on any level; there is no Level 64 mechanic module. The engine's new `damage_wave()` API deduplicates multi-cell column
hits; earlier single-cell items retain their existing damage behavior.

Only Level 64 observations add `turtles` and `columns`. Compact schema-v2 records
store a turtle as `item: turtle` inside the single grid and preserve grouped-column
state separately. Existing episode records are not rewritten. Initial colors,
source mask and goal counts are validated by tests.

Existing agents can select legal moves and their sensors recognize column and
lantern contacts. They have not learned a turtle-delivery strategy. V2.2's
structural setup projection explicitly declines this level until turtle identity
and grouped-column changes are supported by its provenance model. This avoids
silently treating a falling turtle as an empty normal-tile slot.

Play via the level selector. Optional headless evaluation retains the agreed
100-move test limit (the playable adaptation now has 50 moves):

```sh
python3 scripts/evaluate.py --agents prior human-v2.2 \
  --levels royal-kingdom-64 --split smoke --move-limit 100 --timeout 900
```

No such full benchmark is claimed by adding this level.

Historical 0.11.0 Level 64 records retain stationary lanterns when replayed; source records are not rewritten. New episodes use corrected falling lanterns. Manual lantern swaps remain disabled; the correction concerns gravity.

## Playable move-budget extension

The screenshot's original budget is 30 (`sourceMoves` in the reference). The user
requested 40 for the playable adaptation. New episodes use 40. Historical 0.11.0
and pre-extension 0.12.0 records retain their 30-move roots on replay; new metadata
records `moveLimit` explicitly. Resuming an old game creates a linked continuation
with the budget difference added to remaining moves, preserving spent moves and
RNG. The continuation stores `moveBudgetDelta`, so reload and undo do not add it
twice. This is a level-configuration change, not a scoring or item-rule change.

The user subsequently requested another 10 moves, bringing the playable limit to 50. Existing 40-move records retain their explicit budget; resuming adds only the difference to the new limit.
