# External level review: AlperenGarip/Match3

Reviewed November 7, 2026. Source commit: `d83c68675796f75749c5867d2d0cf24a2d460e1a`.

## Verified data

| Level | Width × height | Moves | Stones | Boxes | Vases | Preplaced specials |
| --- | --- | --- | --- | --- | --- | --- |
| 19 | 9 × 10 | 20 | 12 | 9 | 4 | None |
| 20 | 10 × 10 | 24 | 4 | 16 | 12 | 1 TNT, 1 light ball |

All cell counts equal width × height. `rand` cells select among four colors, not our five. JSON is row-major (`row * width + column`). Source gravity moves toward decreasing row indices (row 0 is bottom), whereas our UI row 0 is top; flip rows when adapting visual layouts.

## Level 19: source array order (row 0 first)

[Source JSON](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/Resources/Levels/level_19.json)

```text
S S . . . . . S S
S B B . . . B B S
. V . . . . . V .
. . . . . . . . .
. . . . B . . . .
. . . . . . . . .
. V . . . . . V .
S B B . . . B B S
S S . . . . . S S
. . . . . . . . .
```

S = stone, B = box, V = vase, T = TNT, L = light ball, . = random normal tile.

## Level 20: source array order (row 0 first)

[Source JSON](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/Resources/Levels/level_20.json)

```text
S . B B B B B B . S
. B V . . . . V B .
. V . . . . . . V .
. . . V . . V . . .
. . . . T . . . . .
. . . . . L . . . .
. . . V . . V . . .
. V . . . . . . V .
. B V . . . . V B .
S . B B B B B B . S
```

S = stone, B = box, V = vase, T = TNT, L = light ball, . = random normal tile.

## Rule differences that matter

| Mechanic | Source | Current local environment |
| --- | --- | --- |
| Normal colors | 4 | 5 |
| Box | One hit | Two hits |
| Stone | One direct power-up hit | Three direct power-up hits |
| Vase | Two hits, falls and can be swapped | Not implemented |
| Dimensions | Per-level rectangular | Hardcoded 8×8 in engine, helpers and UI |
| Square match/propeller | Not listed in source MatchFinder/Cell power-up types | Implemented |
| Goals | Inferred from all obstacle instances | Explicit obstacle goal counters |
| RNG | Static unseeded System.Random in CellTypeParser | Seeded per episode |
| Gravity | Source-specific refill behavior | Each blocked column segment refills independently |

Our current engine cannot load these levels unchanged. Keeping our original obstacle durability would materially change the challenge. No solvability or difficulty claim has been verified by executing the source game. A late level number or fortress layout is not sufficient evidence of calibrated difficulty.

## Recommended implementation path

1. Introduce a validated level schema under `levels/`, separating board dimensions, move budget, colors, obstacle placements/layers, initial specials, provenance and rules profile.
2. Remove hardcoded board dimensions from the engine, helper fallbacks and UI indexing/CSS. Keep policy independent of grid size.
3. Add falling/swappable vase obstacles and a versioned source-like rule profile (single-hit box/stone, four colors). Do not silently change the existing research environment.
4. Import level 19 first, preserving attribution, orientation and counts. Label it an adaptation unless the remaining gravity/power-up differences are reproduced.
5. Evaluate several seeds using the unchanged greedy baseline before calling it hard. Then import level 20 for preplaced-power-up scenarios.

## Source files inspected

- [Data/LevelData.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/Data/LevelData.cs)
- [Data/LevelLoader.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/Data/LevelLoader.cs)
- [Grid/CellTypeParser.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/Grid/CellTypeParser.cs)
- [Grid/GridModel.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/Grid/GridModel.cs)
- [Grid/LevelBuilder.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/Grid/LevelBuilder.cs)
- [Grid/Cell.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/Grid/Cell.cs)
- [GameLogic/ObstacleSystem.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/GameLogic/ObstacleSystem.cs)
- [GameLogic/GravitySystem.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/GameLogic/GravitySystem.cs)
- [GameLogic/MatchFinder.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/GameLogic/MatchFinder.cs)
- [PowerUps/Strategies/TNTStrategy.cs](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/Assets/_Match3/Scripts/PowerUps/Strategies/TNTStrategy.cs)

[License](https://github.com/AlperenGarip/Match3/blob/d83c68675796f75749c5867d2d0cf24a2d460e1a/LICENSE): MIT explicitly covers source, configuration, level data and documentation. Retain the copyright and license notice when importing. Third-party artwork/libraries have separate terms; no source artwork is needed for this adaptation.

This review does not modify the running environment or import third-party level files.
