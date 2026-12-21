# Owl Corridor

Original project level. Selection: `owl-corridor`; environment version 0.14.0. Definition:
`levels/reference/owl-corridor.json`, read by the normal level loader. It adds no mechanics.

Only a general idea is borrowed from published Match-3 levels: start in a narrow area, break
obstacles to open the rest of the board, and collect owls from birdhouses. No published layout,
dimensions, move count, goal counts, artwork or tile placement is reproduced.

```text
VVDBRYDVV    V vase (1 hit, falls)
VHDYBBDHV    H birdhouse (persistent; every hit releases one owl)
DDCBBGCDD    C gate crate (2 layers)
VVDGGBDVV    D crate (1 layer)
.HDBBYDH.    . absent
..CYGBC..    R Y G B  red, yellow, green, blue
...BRY...
...YGB...
```

9 columns by 8 rows, 15 moves (set from the pilot below), four tile colors. Goals: 16 crates, 10 vases,
10 owls.

## Structure

- **Corridor**: play starts in a three-column corridor (columns 3-5). In rows 0-5 a row match
  spans its full width and touches both walls; a column match touches one wall. Rows 6-7 have
  no walls.
- **Walls**: columns 2 and 6 are crates, with a two-layer gate in rows 2 and 5. A broken wall crate
  becomes a playable cell, which widens the area and lets matches reach the side chambers.
- **Side chambers**: two birdhouses and five vases on each side, behind the walls. No birdhouse is
  reachable by a match at the start. The birdhouses in row 4 are reachable from the wall cell
  next to them and from the vase cell above them; the row-1 birdhouses from four sides.
- **Owls**: birdhouses never break, so owls can be farmed from whichever birdhouse is open.
  A blast or match wave hits each birdhouse once.

## Opening

The opening is the same for every seed (no tiles are hidden). There is no ready match and
exactly 12 swaps are legal (zero-based cells):

| Swap | First match | Tradeoff |
| --- | --- | --- |
| `[3,4]-[3,5]` | Column 4 four: horizontal rocket | No objective now; the rocket drops to `[4,4]`, where it hits both row-4 birdhouses (two owls) and two wall crates |
| `[2,5]-[3,5]` | Rows 2 and 3 at once | Four wall hits now (two gate layers, two crates), no power-up |
| `[1,3]-[1,4]` | Column 3 three | Three left wall hits |
| `[2,4]-[2,5]`, `[4,4]-[4,5]` | Column 5 three | Three right wall hits |
| `[0,3]-[1,3]` | Row 1 three with a 2x2 | Propeller; two wall crates and one gate layer |
| `[1,3]-[2,3]`, `[1,5]-[2,5]`, `[3,5]-[4,5]`, `[4,5]-[5,5]` | Row three | Two wall hits |
| `[0,3]-[0,4]`, `[3,4]-[4,4]` | Column 4 three | Hits nothing |

The rocket swap gives up four immediate hits for two owls and an opened birdhouse row one move
later. Opening one wall first decides which chamber's owls come first.

## Checks and budget

`tests/test_owl_corridor.py` checks the layout, the 12-swap opening on several seeds, the rocket
route, wall hits, persistent birdhouses and that random play with a 3000-move budget reaches every
goal. That last test shows reachability only, not that 15 moves are enough.

Hits needed: 20 for crates, 10 for vases and 10 for owls, 40 in total (about 2.7 per move with
15 moves).

### Budget pilot

The budget of 15 moves comes from one pilot at that limit: seeds `owl-001` to `owl-010`, n=10
games per agent, no model calls. Results are in
`output/evaluations/owl-corridor-15-move-pilot/summary.csv`.

| Agent | Wins | Mean moves to win | Best win | Mean moves left on a win | Mean goal progress |
| --- | --- | --- | --- | --- | --- |
| `greedy` | 2/10 | 10.0 | 9 | 5.0 | 0.90 |
| `prior` | 8/10 | 12.875 | 8 | 2.125 | 0.99 |

All 20 games completed, with no errors or timeouts. Command (the timeout was the default 180 s):

```sh
python3 scripts/evaluate.py --levels owl-corridor --move-limit 15 --seed-prefix owl \
  --seed-count 10 --workers 4 --agents greedy prior \
  --output output/evaluations/owl-corridor-15-move-pilot
```

Ten seeds per agent is a small sample, and only two heuristic agents were played. These are
pilot win counts, not calibrated win rates; no seed or policy is guaranteed to win or lose,
because refills depend on the seed.
