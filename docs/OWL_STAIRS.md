# Owl Stairs · user layout

Selection: `owl-stairs`; environment version 0.14.0. Definition: `levels/reference/owl-stairs.json`,
read by the normal level loader. It adds no mechanics.

Layout, goals, move count and visible tile colors were transcribed from a screenshot the user
supplied as their own design. The screenshot uses Royal Kingdom-style artwork; no artwork is used
here, and the level is marked as an adaptation.

```text
.VVVVVBYR    V vase (1 hit, falls)
.VVVVVRBR    D metal box (1 hit, power-ups only)
.VVVVVRBB    H birdhouse (persistent; every hit releases one owl)
..VVVVBYG    . absent
...VVVBBY    R Y G B  red, yellow, green, blue
...DDDGBG
..DDDDGYG
HDDDDDYYB
HDDDDDRBG
HDDDDDRBR
HHHH.....
```

9x11, 26 moves, four tile colors. Goals: 22 metal boxes, 22 vases, 35 owls (seven birdhouses).

## Structure

- **Start**: only the three right-hand columns hold tiles.
- **Vases** (top left, 22): a stepped block next to the tiles. Vases fall into cleared cells.
- **Metal boxes** (bottom left, 22): a staircase between the tiles and the birdhouses. Matches
  never hit them; only power-up blasts do, so every box costs a rocket, TNT, propeller or light-ball hit.
- **Birdhouses** (bottom-left corner, 7): reachable once the metal boxes beside them are gone. They
  never break, so the 35 owls need many hits on the few open birdhouses.

## Opening

The visible opening is the same for every seed. There is no ready match and exactly 10 swaps are
legal (zero-based cells). `[3,6]-[3,7]` lines up five blue tiles in column 7 and makes a light
ball but hits nothing yet. The other nine are three-matches; only those that reach column 6 touch
the left side: `[2,6]-[2,7]` (three vases), `[2,6]-[3,6]` (one vase) and `[5,6]-[5,7]` (two vases;
the metal box next to it is untouched).

## Adaptation conventions and limits

- Metal boxes use the prototype stone item with one layer, birdhouses are single persistent cells, and vases fall. These
  are prototype conventions, not verified commercial rules.
- Refills use the prototype's seeded uniform four-color draw.
- The 26-move budget comes from the screenshot. It has not been checked with agent games.
  To pilot it (no model calls):

```sh
python3 scripts/evaluate.py --levels owl-stairs --move-limit 26 --seed-prefix stairs \
  --seed-count 10 --workers 4 --agents greedy prior \
  --output output/evaluations/owl-stairs-26-move-pilot
```
