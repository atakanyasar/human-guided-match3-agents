# Birdhouse Ridge

Original project level. Selection: `birdhouse-ridge`; environment version 0.14.0. Definition:
`levels/reference/birdhouse-ridge.json`, read by the normal level loader. It adds no mechanics.

Only abstract ideas are shared with published Match-3 levels: play opens from one edge, vases
sit in their own area, and a crate barrier stands before the birdhouses. No published layout,
dimensions, move count, goal counts, artwork or tile placement is reproduced. It also differs
from [Owl Corridor](OWL_CORRIDOR.md): a horizontal band at the bottom instead of a central
corridor, one diagonal ridge instead of two side walls, and one birdhouse corner instead of two
chambers.

```text
.....DHH    V vase (1 hit, falls)
.....DDH    H birdhouse (persistent; every hit releases one owl)
VVV.DDCD    C crate (2 layers)
VVV.DCDD    D crate (1 layer)
VVV.CDDD    . absent
BRBGBRRG    R Y G B  red, yellow, green, blue
YBBRYGBR
BRYGBBYB
```

8x8, 20 moves (set from the pilots below), four tile colors. Goals: 15 crates, 9 vases, 8 owls.

## Structure

- **Band**: play starts in the bottom three rows, open only along the bottom edge.
- **Vase hopper** (top left): a 3x3 stack of vases directly above the band, separated from the
  ridge by an absent column. Row-5 matches under it hit the lowest vases; the vases above then
  fall, and a vase can drop into the band itself, where it blocks swaps until it is broken.
- **Crate ridge** (right): 15 crates with a two-layer diagonal at `[4,4]`, `[3,5]`, `[2,6]`.
  Broken crates become playable cells, so the ridge is cut back from the band towards the corner.
- **Birdhouse corner**: three birdhouses at `[0,6]`, `[0,7]`, `[1,7]`. `[0,7]` touches only other
  birdhouses, so only blasts reach it. The other two open once the crates beside them are gone.

## Opening

The opening is the same for every seed. There is no ready match and exactly 8 swaps are legal
(zero-based cells):

| Swap | First match | Tradeoff |
| --- | --- | --- |
| `[5,1]-[6,1]` | Row 5 three under the hopper | Three vases now |
| `[5,7]-[6,7]` | Row 5 three under the ridge | Three ridge crates now |
| `[6,6]-[7,6]` | Row 7 four: vertical rocket at `[7,6]` | Nothing now; fired next move it runs up column 6 to the birdhouse at `[0,6]` (one owl, three crates and one layer of the diagonal) |
| `[5,0]-[5,1]` | 2x2 propeller | Two vases now and a propeller with a random target |
| `[6,0]-[6,1]` | Column 0 three | One vase |
| `[5,0]-[6,0]`, `[6,0]-[7,0]`, `[7,6]-[7,7]` | Row 6 or row 7 three | Hits nothing |

The vase and ridge swaps compete with each other and with the rocket: the first opening move
decides which side of the board moves first.

## Checks and budget

`tests/test_birdhouse_ridge.py` checks the layout, the 8-swap opening on several seeds, the vase
and ridge swaps, the rocket route, and that random play with a 3000-move budget reaches every
goal (reachability only, not that 20 moves are enough).

Hits needed: 18 for crates, 9 for vases and 8 for owls, 35 in total (1.75 per move with 20
moves).

### Budget calibration

The first budget of 16 moves was too tight, so it was raised to 20. Both pilots used seeds
`ridge-001` to `ridge-010`, n=10 games per agent, no model calls; every game completed, with no
errors or timeouts.

| Move limit | Agent | Wins | Mean moves to win | Best win | Mean goal progress |
| --- | --- | --- | --- | --- | --- |
| 16 | `greedy` | 0/10 | - | - | 0.67 |
| 16 | `prior` | 1/10 | 15 | 15 | 0.88 |
| 20 | `greedy` | 4/10 | 16.75 | 14 | 0.88 |
| 20 | `prior` | 8/10 | 16.75 | 14 | 0.98 |

Results are in `output/evaluations/birdhouse-ridge-16-move-pilot/summary.csv` and
`output/evaluations/birdhouse-ridge-20-move-pilot/summary.csv`. Commands (the timeout was the
default 180 s):

```sh
python3 scripts/evaluate.py --levels birdhouse-ridge --move-limit 16 --seed-prefix ridge \
  --seed-count 10 --workers 4 --agents greedy prior \
  --output output/evaluations/birdhouse-ridge-16-move-pilot
python3 scripts/evaluate.py --levels birdhouse-ridge --move-limit 20 --seed-prefix ridge \
  --seed-count 10 --workers 4 --agents greedy prior \
  --output output/evaluations/birdhouse-ridge-20-move-pilot
```

Ten seeds per agent is a small sample, and only two heuristic agents were played. These are
pilot win counts, not calibrated win rates; no seed or policy is guaranteed to win or lose,
because refills depend on the seed.
