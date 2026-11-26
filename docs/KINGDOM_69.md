# Royal Kingdom 69 research adaptation

Selection: `royal-kingdom-69`; environment version 0.9.0 for this level only.
Reference: `levels/reference/royal-kingdom-69.json`, transcribed from the user's
screenshot. Earlier levels retain their 0.8.0 identity and rule behavior.

The 9-column, 11-row board has five absent cells, 25 two-hit lanterns, 16 one-hit
boxes, 28 ivy-covered tiles and five persistent birdhouses. Goals are 25 lanterns,
16 boxes, 28 ivy and 40 owls; move budget is 29. Visible lower-left colors are
preserved at episode start. Unknown ivy colors and refill use the prototype's
five-color distribution, not verified Royal Kingdom RNG or color probabilities.

Official adjacent-match behavior is documented in the reference's ruleSources.
The following are explicit adaptation conventions, not verified commercial rules:

- Adjacent matches and direct power-up footprints damage the new items once per
  resolution wave. Lanterns require two hits; removing ivy releases its tile.
- Ivy prevents swapping, matching and gravity of its underlying tile until cleared.
- Each hit on a birdhouse releases one owl until the global goal reaches 40.
  Birdhouses remain solid after completion; the count is shared across houses.
- Solid items and absent cells separate independently refilled vertical segments.
- Existing prototype power-ups, targeting and combos remain in effect.
- Dead-board regeneration preserves item progress but regenerates movable tiles.

Ivy is represented internally using the grass layer only in this level; its damage
and goal semantics are separate from legacy grass. Absent cells are exposed in
an additional observation mask. The compact recorder preserves this mask.

The existing human-v1 scoring formulas and weights are unchanged. Environment
sensors recognize adjacency to lanterns/ivy/birdhouses and owl collection as
objective progress. This is a new-environment compatibility change, not policy
tuning. Scores across environment versions or unrelated levels are not paired
performance claims. Hidden/absent cells cause the existing planning fallback.

Run the benchmark with the agreed 100-move evaluation budget (the playable level retains its original 29 moves):

```sh
python3 scripts/evaluate.py --agents human-v1 --levels royal-kingdom-69 --split smoke --move-limit 100 --timeout 600
```

This is an adaptation benchmark, not evidence of performance on official Level 69.

## Falling-lantern correction (environment 0.12.0)

Lanterns are gravity-carried items, not fixed solids. Their type and remaining
hit layers move together; two-hit adjacency/blast damage is unchanged. Segments
are bounded by fixed solids, overlays and absent cells, not by movable lanterns.
Historical 0.9.0/0.10.0 recordings replay with stationary lanterns to preserve
saved states. Earlier benchmark numbers therefore describe the old environment,
not the corrected one. No historical records are rewritten.
