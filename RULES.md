# Royal Match-inspired rules — environment 0.5.0

Official help pages reviewed on November 7, 2026:

- [Creating and using power-ups](https://dreamgames.helpshift.com/hc/en/3-royal-match/faq/6-creating-and-using-the-power-ups/)
- [Power-up combinations](https://dreamgames.helpshift.com/hc/en/3-royal-match/faq/7-power-up-combinations/)
- [Box](https://dreamgames.helpshift.com/hc/en/3-royal-match/faq/351-box/)

Creation: line of four produces a rocket; square of four a propeller; T/L of five TNT; line of five a light ball. Tap or swap to activate. Rockets clear a row/column in their direction; TNT has a two-tile radius; propellers clear takeoff neighbors and a target; light balls clear one color.

Combinations: two rockets clear a cross; rocket+TNT clears three rows and columns; double TNT has a four-tile radius. Two propellers fly to three targets. Propeller+rocket/TNT carries that effect to a target. Light ball+power-up converts the most common normal color into that power-up and activates them. Double light ball clears tiles and one layer of crates.

## Explicit prototype conventions

This is not an exact Royal Match engine. The following details are explicit reproducible assumptions where official pages do not specify implementation:

- TNT uses square/Chebyshev geometry (5×5 for single, 9×9 for double, clipped by board edges).
- Propellers clear four orthogonal takeoff neighbors, then choose a seeded random crate if available, otherwise a tile. Multiple propellers avoid targets already covered by the same effect.
- Tapped or chain-triggered light balls select the most common normal color, breaking ties by lowest color index. Swapping with a normal tile selects its color.
- Light ball+rocket transformations receive seeded random orientations.
- Power-ups do not participate in normal color matching. Their underlying JSON board color is ignored while a power-up occupies the cell.
- Creation priority: light ball > TNT > rocket > propeller. One power-up per connected match component. From environment 0.10.0, swaps are unordered and listed once. Endpoints are sorted by (row, column) before execution, so reversing a swap gives identical effects, special placement and scoring. Placement prefers the canonical second endpoint, otherwise the middle sorted cell. As of environment 0.8.0, rocket direction is perpendicular to the match line: horizontal four-match creates a vertical rocket, vertical four-match creates a horizontal rocket. Previous versions used the incorrect parallel direction.
- Crates take at most one hit per wave. A combination resolves in one wave; subsequent falling matches form new waves. Only matches cause adjacency damage; blasts must directly cover a crate.
- Gravity fills column segments separated by crates, without diagonal sliding. Dead boards regenerate tiles while preserving crate progress.
- Activations and combinations spend one move. The research level uses an 8×8 board, five colors, 32 moves, four two-layer crates, two three-hit stones, twelve two-layer grass patches and four chains. Color collection is no longer a win condition.

Changes to these conventions require a new environment version and separate experiment conditions.

## Obstacle-only level (v0.5.0)

- Crates occupy cells and block gravity. Adjacent matches or direct power-up hits remove one layer.
- Stones occupy cells and block gravity. Only direct power-up hits remove a layer; three hits clear a stone. [Official Stone rules](https://dreamgames.helpshift.com/hc/en/3-royal-match/section/56-game-elements-1732263700/)
- Grass stays below a tile at a fixed position. Matching on that cell or a direct power-up hit removes one of two layers; adjacent matches do not count. [Official Grass rules](https://dreamgames.helpshift.com/hc/en/3-royal-match/faq/352-grass/)
- Chains lock the item in place: it cannot be swapped or matched while locked. A direct power-up hit removes the chain, preserving the item in that wave. Gravity subsequently resumes. [Official Chain rules](https://dreamgames.helpshift.com/hc/en/3-royal-match/section/56-game-elements-1732263700/)

Lock matching behavior, preserving the released item for the current wave, blast damage to grass and at most one hit per layer per wave are explicit prototype conventions. All obstacle layers survive dead-board regeneration. Propellers prioritize any remaining obstacle type. Colors remain tile attributes and collection counters for compatibility, but `targets` is all zeros; `goals` exclusively determines success. Layers/cleared counts are exposed separately for all four types. This level is not difficulty-calibrated.

## Curtain profile — environment 0.6.0

The original pilot remains selectable. The Hidden Garden uses the same 8×8 mechanics plus a curtain across rows 4–7 (zero-based). Collect 12 coral tiles to unlock it within the shared 36-move budget, then complete its obstacle goals. Source mechanic: https://dreamgames.helpshift.com/hc/en/3-royal-match/faq/367-curtain/ . This is an original layout, not official Level 181.

Prototype conventions: covered cells are immune, block movement/gravity and are excluded from normal matching and propeller targets. Their hidden contents are masked in observations; aggregate goals are visible. Quota is checked after each resolution wave; opening then fills empty revealed cells and allows subsequent cascades. Opening alone does not damage hidden obstacles. No separate move is charged for opening.
