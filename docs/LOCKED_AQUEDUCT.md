# Locked Aqueduct

Original project level, not a copy of a published one. Selection: `locked-aqueduct`;
environment version 0.14.0. Definition: `levels/reference/locked-aqueduct.json`, read by
the normal level loader. It adds no mechanics.

```text
..YBRGY..    V vase (1 hit, falls)
.IGRGYBI.    W vase sealed by ivy (ivy first, then the vase)
WIBGYBRIW    C crate (2 layers, does not fall)
WCGYRGBCW    S stone (2 layers, only power-up blasts hit it)
WCRRYRGCW    I ivy over a playable tile
..CCSCC..    . absent
.III.III.    R Y G B  red, yellow, green, blue
VIIV.VIIV
WVVW.WVVW
```

9x9, 25 moves, four tile colors. Goals: 18 vases, 24 ivy, 8 crates, 1 stone.

## Routes

Play starts in the 5x5 basin. Four separate pockets hold the vases:

1. **Side channels** (left and right): ivy and two crates, then three sealed vases at the edge.
2. **Lower cisterns** (left and right): two crates close each one. Behind them are ivy, open
   vases and sealed vases in the corners. The two cisterns are not connected.
3. **Keystone**: the stone under column 4 needs two blasts, so power-ups have to be saved or aimed.

Propellers can hit any remaining target, so no pocket can become permanently unreachable.

The visible opening is the same for every seed; colors under the ivy and all refills depend on
the seed. There is no ready match, and exactly six swaps are legal (zero-based cells):

| Swap | Effect of its first match |
| --- | --- |
| `[2,2]-[2,3]` | Opens two left ivy cells and hits a left crate |
| `[2,5]-[2,6]` | The same on the right |
| `[3,4]-[4,4]` | Creates a vertical rocket above the stone; hits three gate crates and a left crate |
| `[4,4]-[4,5]` | Hits two left gate crates and a left crate, no rocket |
| `[1,3]-[2,3]` | Opens one left ivy cell |
| `[3,3]-[3,4]` | Hits no objective |

## Intended difficulty

Harder than [Double Passage](DOUBLE_PASSAGE.md): the layout needs more work, and the budget is tighter.

| | Double Passage | Locked Aqueduct |
| --- | --- | --- |
| Moves | 32 | 25 |
| Goal objects | 26 | 51 |
| Hits needed | 30 | 60 |
| Hits per move needed | 0.94 | 2.4 |

The budget comes from a pilot with **38 moves** on seeds `aqueduct-001` to `aqueduct-005`. Both
agents won all five games:

| Agent | Moves to win, seeds 001–005 | Mean | Mean on Double Passage, same seeds |
| --- | --- | --- | --- |
| `prior` | 22, 28, 24, 31, 19 | 24.8 | 15.2 |
| `human-v3.4` | 17, 13, 26, 18, 17 | 18.2 | 15.2 |

Of these wins, 3 of 5 (`prior`) and 4 of 5 (`human-v3.4`) took at most 25 moves. These are not
win rates for the 25-move level: no games with 25 moves were sampled, agents may play differently
with fewer moves left, and five seeds are a small sample.

To measure the current budget on the same seeds (no model calls):

```sh
python3 scripts/evaluate.py --levels locked-aqueduct --move-limit 25 \
  --seed-prefix aqueduct --seed-count 5 --workers 4 --timeout 300 --agents prior human-v3.4
```
