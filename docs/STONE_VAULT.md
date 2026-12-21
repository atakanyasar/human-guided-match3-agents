# Stone Vault

Original project level, not a copy of a published one. Selection: `stone-vault`;
environment version 0.14.0. Definition: `levels/reference/stone-vault.json`, read by
the normal level loader. It adds no mechanics.

```text
.GBGRGGB.    W vase sealed by ivy (ivy first, then the vase)
GBGYGBRYG    C gate crate (2 layers, does not fall)
RGDDCDDBR    D crate (1 layer, does not fall)
GGDWSWDYG    S stone (2 layers, only power-up blasts hit it)
IYCSSSCBI    I ivy over a playable tile
GBDWSWDYB    . absent
RYDDCDDBR    R Y G B  red, yellow, green, blue
GBRYGRRBG
.IGBRYGI.
```

9x9, 14 moves (set from the pilot below), four tile colors. Goals: 16 crates, 4 vases,
8 ivy, 5 stones.

## Stages

Play starts in the open frame around a closed vault.

1. **Frame and ring**: matches in the frame hit the crate ring next to them. The four
   gate crates in the middle of each side have two layers, the other twelve one.
2. **Sealed vases**: the vault corners hold four vases under ivy. Nothing can match next to
   them until a ring crate beside them is gone, so before that only blasts reach them.
3. **Stone cross**: five stones form a plus in the centre. Matches never hit them. Row 4 and
   column 4 each pass through three stones, row 3 and row 5 through one stone and two sealed
   vases. A rocket in column 4 hits three stones. A rocket+TNT swap clears three rows and three
   columns around the swap, so one made in row 4 or column 4 hits all five.

## Opening

The visible opening is the same for every seed; colors under the four plain ivy cells and
all refills depend on the seed. There is no ready match and exactly 13 swaps are legal
(zero-based cells). They differ in what they trade off:

| Swap | First match | Tradeoff |
| --- | --- | --- |
| `[0,4]-[1,4]` | Row 0 four: vertical rocket at `[0,4]` | No objective now; the rocket is lined up with column 4 (two gate crates, three stones) |
| `[0,1]-[1,1]` | T shape: TNT | Hits two left crates; the TNT drops to `[3,1]`, where its blast covers three crates (one a gate), two sealed vases, one stone and the ivy at `[4,0]` |
| `[1,0]-[1,1]`, `[1,1]-[1,2]` | Column 1 four: horizontal rocket | Hits two left crates; the rocket drops to row 3 (one crate, two sealed vases, one stone) |
| `[5,7]-[5,8]` | Column 7 four: horizontal rocket | Most immediate progress (three crates, two ivy), but the rocket falls to row 7, where it hits nothing unless moved into row 6 first |
| `[1,0]-[2,0]` | 2x2 propeller | Two crates and one ivy; the propeller's target is random |
| `[0,3]-[1,3]` | Row 1 three | Three top crates, including one gate layer; no power-up |
| `[7,4]-[8,4]` | Row 7 three | Three bottom crates, including one gate layer; no power-up |
| `[4,7]-[5,7]` | Column 7 three | Two crates and one ivy; spends the colors the right rocket needs |
| `[1,1]-[2,1]` | Row 1 three | One crate; spends the colors the TNT and left rocket need |
| `[2,0]-[2,1]` | Column 0 three | One ivy |
| `[0,3]-[0,4]`, `[0,2]-[1,2]` | Row 0 three | Hits nothing |

Several opening moves use the same left-side tiles, so making one power-up there usually
removes the others. Where a power-up lands after gravity is part of its value: the TNT and the
left rocket drop next to the vault, the right rocket falls away from it.

## Difficulty and held-out use

Hits needed: 20 for crates, 8 for the sealed vases (ivy, then vase), 4 for plain ivy and 10
for stones, 42 in total, of which at least 10 must come from blasts. That is 3.0 hits per
move on the 14-move budget, and each blast event hits a stone at most once: the stones need two rocket+TNT blasts,
or four single rockets (two in column 4, two in row 4). Nothing can match next to a sealed
vase until a ring crate beside it is gone. The opening is fixed and differs from the
other original levels, so it can be kept out of training and used as a held-out level.

### Budget pilot

The budget of 14 moves comes from one pilot at that limit: seeds `vault-001` to `vault-010`,
n=10 games per agent, no model calls. Results are in
`output/evaluations/stone-vault-14-move-pilot/summary.csv`.

| Agent | Wins | Mean moves to win | Best win | Mean moves left on a win | Mean goal progress |
| --- | --- | --- | --- | --- | --- |
| `greedy` | 5/10 | 11.4 | 8 | 2.6 | 0.90 |
| `prior` | 8/10 | 12.25 | 8 | 1.75 | 0.99 |

All 20 games completed, with no errors or timeouts. Command (the timeout was the default 180 s):

```sh
python3 scripts/evaluate.py --levels stone-vault --move-limit 14 --seed-prefix vault \
  --seed-count 10 --workers 4 --agents greedy prior \
  --output output/evaluations/stone-vault-14-move-pilot
```

Ten seeds per agent is a small sample, and only two heuristic agents were played. These are
pilot win counts, not calibrated win rates; neither a win nor a loss is guaranteed for a given
seed or policy, because refills and the tiles under ivy depend on the seed. The test that plays
random moves to a win raises the budget to 3000 moves; it only shows that every goal can be
reached, not that 14 moves are enough.
