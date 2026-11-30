# Human rationale agent V3.4

We reconstructed the before-state of each of the 19 human-annotated decisions in the recent Kingdom 64 recording branches and rescored every legal action with stock V3. Agent-forward moves supplied no labels. These are demonstration ranks, including related continuation states, not independent test games.

| Episode prefix, state | Recorded intention | V3 rank → V3.4 rank |
|---|---|---|
| 1752, s0 / s1 | Preserve candidate disco tiles | 3 → 6 / 7 → 7 |
| 1752, s2 / s3 | Use the propeller to prepare a disco / create it | 4 → 1 / 1 → 1 |
| 1752, s5 | Clear next to the disco to seek a combo | 15 → 13 |
| 1752, s7 / s15 | Create TNT / create a rocket beside another rocket | 5 → 5 / 5 → 5 |
| 1752, s17 | Create TNT for later obstacle hits | 11 → 11 |
| 3be6, s0 / s1 / s2 | Use the propeller to prepare a disco | 3 → 6 / 4 → 1 / 7 → 1 |
| 22d4, s1 / s3 / b4d7, s6 | Create a rocket for its reach after falling | 2 → 1 / 7 → 1 / 2 → 1 |
| 22d4, s7 / s9 / s10 | Open a refill for a specific color | 7 → 10 / 4 → 4 / 3 → 3 |
| 22d4, s8 / s13 | Hit more obstacles / prepare a disco with the propeller | 3 → 3 / 11 → 12 |

The first-wave projection uses visible colors and unknown refill placeholders. A newly available perpendicular donor swap into a centered five-cell gap earns 8 points. Destroying any existing gap incurs the existing 2-point penalty unless the action creates a disco. Clearing at least one neighboring cell beside a surviving disco earns 3 points even when the nearest partner distance stays constant. A newly created special landing next to another special earns 4 points. Additional obstacle reach for a newly landed rocket or TNT earns 5 points per three additional targets over the creation estimate. Preparation terms retain the existing moves-left discount. Weights are hand-set.

At 1752/s2 the projected board exposes the next disco swap, which explains the improvement. At s5 the human clears one neighboring tile, although a different action still scores higher. At s15 the initial match creates a propeller according to the engine, so the policy rewards actual adjacency across special types. At s17 the projected TNT reaches zero obstacles after the first fall. Its stated longer-term potential remains outside the projection. Candidate preservation tracks visible windows, not isolated donor tiles several moves away. Future random propeller targets and refill colors are not treated as guaranteed.

Exact top-choice agreement rises from 1/19 to 7/19 on these same development decisions. Completion performance requires separate held-out games.
