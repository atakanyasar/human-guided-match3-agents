# Human rationale agent V3

V3 starts from the untuned V2.2 rules. It evaluates each legal move on a private board through the first gravity step, before cascades. Refills carry an unknown color. A propeller contributes its local blast only. The estimate is conditional on its remote hit leaving the relevant tiles intact. Closed curtains skip the projection. Immediate special combinations keep their existing combination score.

| Recorded intent | Evidence after gravity | Initial score before horizon scaling |
| --- | --- | ---: |
| Remove the tile between combo partners | Minimum disco-to-other-special Manhattan distance becomes one | +10 |
| Bring combo partners closer | Distance decreases but remains above one | +3 |
| Preserve a possible disco combo | Distance was one or two and increases, or a partner disappears | −7 |
| Drop a power-up where it hits more obstacles | Track the same surviving rocket or TNT through gravity. Compare distinct obstacle targets at the old and new activation positions. A grouped column counts once. | +5 per three additional targets |
| Clear a column and wait for the missing color | Four ordinary tiles in a five-cell line share a color and the fifth position receives an unknown refill | +2 |
| Avoid preventing disco creation | The board had a four-of-five window and has none after gravity, without creating a disco | −2 |

The horizon multiplier is min(1, remaining moves after this action / 4). These are hand-set development weights. V3 recomputes opportunities from each board. It has no cross-turn memory of a specific target. The window-loss rule tracks the existence of any window, so another window can mask the loss of the player's intended one.

On the five recorded decisions in Level 64 continuation 893aba4b, human move ranks were 1, 8, 1, 4, 1 with V2.2 and 1, 1, 1, 2, 1 with V3. These are development examples. Completion speed and held-out gameplay performance require a separate evaluation.

## Grouped-column reach correction

Policy human-rationale-v3.0.1 counts each grouped shrinking column once in both createdGoalReach and createdRocketReach. Other obstacles retain separate cell identities. Version-owned opt-in sensors preserve earlier policy contracts. The first-wave relocation reach already deduplicated grouped columns. Earlier benchmark results retain their original policy identity.

## Disco gap correction

Policy human-rationale-v3.0.2 uses only horizontal/vertical a a x a a for disco preparation, refill-window bonuses and window-preservation penalties. The four other single-gap arrangements contain an already formed match. Older focused-setup callers retain their historical behavior through the default sensor option. Immediate five-tile disco creation remains an engine-detected event.
