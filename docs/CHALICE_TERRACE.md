# Chalice Terrace · user layout

Selection: `chalice-terrace`; level version 0.16.0 (records made under 0.15.0 replay with their own rule; see
[Historical rule set](#historical-rule-set-0150)). Definition: `levels/reference/chalice-terrace.json`,
read by the normal level loader. User-created level; the layout, goals and move count are the user's approved
design. Artwork is original to this project.

```text
...RBBYGY    C crate (1 hit, adjacent match or blast)
...BBGRGB    A cabinet cell: stationary 2x2 group of 10 chalices
...BGRGYY    D metal box (stone item, 1 hit, blasts only) over 2-layer ice
CCCCCCBRG    . absent
CAAAACRRG    R Y G B  red, yellow, green, blue
CAAAACRGY
AAAAAA...
AAAAAA...
DAAAAD...
DAAAAD...
DDDDDD...
```

9x11, 25 moves, four tile colors. Goals: 10 metal boxes (`stone`), 70 chalices, 10 crates, 10 ice.
Cabinets have their top-left cells at (4,1), (4,3), (6,0), (6,2), (6,4), (8,1) and (8,3), zero-based.

## Mechanics added for this level (reusable)

Both behave the same on any level that declares them, and neither is tied to this level's ID.

- **Cabinet** (`item: "cabinet"`, `group`, `layers` = items held; `mechanics/cabinets.py`). A stationary 2x2
  group; the loader rejects any other shape and unequal counts. Every cell shows the group's remaining count. The
  group is ONE obstacle (one distinct target for reach, contacts and remaining-work metrics), but each event hits
  every distinct cabinet cell it reaches once (`env.cabinet_hits == 'cell'`, `cabinets.wave_key`): an adjacent match
  touching two of its cells takes two items, a rocket crossing two cells takes two, a TNT covering all four takes
  four, and independent events (separate blasts, the adjacency event and a blast) count again. Each item credits the
  `chalice` goal (`item_goal`). Removals stop at the items left; the group leaves the board at 0 and its cells refill.
- **Floor overlay** (`runtime.floor: "ice"`, cell `overlay: "ice"`, `overlayLayers`; `mechanics/floors.py`).
  A layered goal in the overlay layer that lies *beneath* an item. While an item or chain covers it, it is protected,
  and the event that removes the item does not also damage it. After that, each discrete event on the cell takes one
  layer: the match on the cell, and each blast event covering it. So a later blast event in the same wave (for example
  a chained rocket) does hit the newly exposed floor. Adjacent matches never hit it.

Legacy grass and ivy are unchanged: on levels without `runtime.floor`, the engine runs its previous code path
(grass loses one layer per wave and shields an item on its cell). Saved runs and other levels keep their versions.

## Working assumptions (not verified commercial rules)

- One chalice per distinct cabinet cell an event reaches (0.16.0). The official Chalice Box help page confirms
  that adjacent matches hit the box but does not state how many items one event takes; the per-cell rule is the
  user's observation of the game.
- Metal boxes use the existing stone item with one layer, so only power-up blasts hit them. They are drawn with the
  stone artwork, like the metal boxes in Owl Stairs.
- Ice is protected until its box is gone. The box-removing event does not reach the ice; any later event does.
- Crates, cabinets and metal boxes do not fall. Refills use the prototype's seeded uniform four-color draw, and
  segments refill independently across holes and solid items.
- The 25-move budget is the user's design and has not been checked with agent games. To pilot it (no model calls):

```sh
python3 scripts/evaluate.py --levels chalice-terrace --move-limit 25 --seed-prefix terrace \
  --seed-count 10 --workers 4 --agents greedy prior \
  --output output/evaluations/chalice-terrace-25-move-pilot
```

## Agent evidence

Observations on this level add `cabinets` (group to cells) and `overlayType: "ice"` (the name of the `grass` layer).
`goal_effect`, `tactical_evidence` and `post_fall_facts` read the engine's own counters. `strategic_features`,
`rationale_features`, `structural_setup_context`, `adjacent_game_elements` and the LLM pace sensor follow the
board's rule: `goalHitEstimate` counts one hit per contacted cabinet cell (capped at the items left), while
`obstacleContacts` and reach still count a cabinet once; `obstacleFinishes` counts a cabinet that the event's cell
hits would empty. Pace counts one hit per remaining chalice. Ice under an item is not counted. The exact sensors
(`goal_effect`, `pattern_sensors`, `post_fall_facts`) simulate a copy of the engine, so they inherit the rule.

## Historical rule set (0.15.0)

Before the correction, a cabinet lost one chalice per event however many of its cells were reached. Records made
then (for example `output/evaluations/chalice-terrace-100-llm-pilot` and two human episodes in `data/episodes/`)
keep `environment.version: "0.15.0"` and are never rewritten. The level lists that rule set under
`runtime.historicalVersions["0.15.0"]` (`cabinetHits: "group"` and the old rule text). Replays select it
explicitly: `Match3(level, rules_version='0.15.0')`, via `level_loader.historical_version` in
`episode_state.restore`, `evaluation_replay`, `llm_v2_states.log_environment` / `from_game_log`, the learning
replays and the prerequisite audit. Resuming such a board in the browser continues under the current rules as a
recorded continuation (`current-rules-from-saved-board`); restoring that continuation replays the parent under
0.15.0 and the continuation under 0.16.0 (`level_loader.apply_rules`). Other levels have no historical rule sets.
