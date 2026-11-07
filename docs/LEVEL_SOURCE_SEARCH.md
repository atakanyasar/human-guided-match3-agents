# Level-source search — November 7, 2026

## Best verified candidate: match3-lab

Repository: https://github.com/RizgarOzan/match3-lab
Inspected commit: `1262c66501d0619de3fd44296f16907979021875`.

Verified actual files (not just README claims):

- `levels/06-cold-storage.txt`: 8×8, 17 moves, 5 colors. Goals are **layers/hit points**, not obstacle instances: 12 ice layers, 6 box hit points, 8 grass layers. Target greedy win-rate band 40–60%.
- `docs/curve-1000.csv`: published results for seven levels, random and greedy, 1000 runs each. Cold Storage: greedy 0.497, random 0.031. Hourglass: greedy 0.597, random 0.091. Results were read, not independently reproduced.
- `Runtime/Goal.cs`: explicitly confirms layer-based goals.
- `docs/decisions/0002-resolution-rules.md`: rules documented, including differences from ours. Bomb 3×3; double bomb 5×5; rockets perpendicular to creation line; ice permits matching but prevents swapping; no propeller in this documented set. Independent segment refill resembles ours.

Seven hand-authored levels and a reproducible simulation/check/tune CLI; README states MIT and .NET 10 SDK requirement. These are custom benchmark-style levels, **not extracted Royal Match levels**. Bot win rates are relative to the source engine/bot, not measured human difficulty. Transferring layouts into our engine invalidates the published difficulty; rerun locally after adaptation. Prefer testing Cold Storage in its original engine before import. This review did not execute third-party code.

Pinned files:

- https://github.com/RizgarOzan/match3-lab/blob/1262c66501d0619de3fd44296f16907979021875/levels/06-cold-storage.txt
- https://github.com/RizgarOzan/match3-lab/blob/1262c66501d0619de3fd44296f16907979021875/docs/curve-1000.csv
- https://github.com/RizgarOzan/match3-lab/blob/1262c66501d0619de3fd44296f16907979021875/docs/decisions/0002-resolution-rules.md

## Academic candidate: Match3Toolkit

https://github.com/DanielEckmann/Match3Toolkit
Inspected commit: `0fd5f72635546a308ed9adfc21f0975a0c4a6d95`.

Würzburg bachelor thesis toolkit, basis for a CoG 2024 paper. Actual CSV gameplay metrics verified in `Match3_Toolkit/tests/completed_tests/swap/swapping_obstacles.csv`: total time, mean move interval, total moves, score, goal type, success. Includes Godot scenes and scripts. Useful for research methodology, but not verified as a ready-made difficult-level catalog. Do not claim the CSV alone supplies layouts or human-calibrated per-level difficulty; participant provenance was not verified here. No license file observed in the recursive file listing.

## Historical commercial-game candidate: MysticCCS/CandyCrushSaga

https://github.com/MysticCCS/CandyCrushSaga
Inspected commit: `3519c279c64aac7dca5e80b7ad280263e2456058`.

README describes restoration of the classic Flash game. `hardlevels.json` was verified: episode/local-level/difficulty entries. This file is **labels only**, not board layouts. Recursive tree contains thousands of preview images and SWF resources. A clean, directly loadable JSON layout catalog was not verified. No license file observed. Do not present it as an import-ready, openly licensed dataset of commercial levels.

## Previously considered source rejected

`mulliganaceous/CandyCrush` README explicitly says its blueprints directory was cleared and extractor is partly closed. Not a dependable ready-made level dataset.

## Conclusion

The strongest directly inspectable option is Cold Storage from match3-lab, with published quantitative baseline results. No verified clean, licensed, import-ready catalog of official Royal Match levels was found in this search. No changes were made to the running game.

## Follow-up: staged progression rather than low win rate

The user clarified that the desired property is changing priorities within a level: opening space, reaching protected targets, revealing or generating a second objective. Cold Storage's low bot win rate alone does not establish that property.

### Verified source-code example: thefcan Level 113

Commit `4e0568fca37e3960668d19349ff76f90c96ca609`, repository https://github.com/thefcan/unity-match3.

Read `Assets/Resources/Levels/Level_113.asset` directly: 8×8, five colors, 19 moves; four double-layer frosting cells at x=2..5,y=5; four mystery eggs at x=2..5,y=3. `Assets/Scripts/Core/LevelCurve.cs`, BuildChapter6Act cl=11..15, explicitly describes eggs behind a frosting shelf. This is a protected-target layout example, not proof of a mandatory sequence (power-ups may bypass the shelf), a closed-off zone reveal, calibrated human difficulty or an official Royal Match level. Existing color collection objectives remain. No recommendation to replace the environment was made.

### Genuine Royal Match stage mechanics

Official help confirms Curtain unlocks concealed elements after collecting required colors. Birdhouse releases three birds after five adjacent matches, then birds must be brought down. Marble requires a power-up hit followed by clearing the revealed plaster with a match. These are stronger examples of explicit prerequisites than generic layered blockers.

- https://dreamgames.helpshift.com/hc/en/3-royal-match/faq/367-curtain/
- https://dreamgames.helpshift.com/hc/en/3-royal-match/section/56-game-elements-1732263700/

Level 181 has walkthrough recordings and third-party reports of curtain introduction, but no JSON layout verified. Level 189 has Super Hard walkthroughs; its exact staged layout was not visually verified, so do not claim it as a confirmed curtain level.

No import-ready GitHub set of official Royal Match layouts with these mechanics was verified. Keep that distinction explicit rather than presenting another generic clone as a match.

## Correction: actual Level 46 configuration found in Flash archive

Follow-up inspection found `resources/game-configurations1.json` at commit `3519c279c64aac7dca5e80b7ad280263e2456058`. Earlier inspection incorrectly stopped short of these configuration files. This file has 80 entries (totalLevel 1–80), with `gameData` encoded as a JSON string inside each entry.

Level 46 is `totalLevel=46`, `episode=4`, local `level=11`. Parsing its gameData yields a 9×9 `tileMap`, `gameModeName="Light up"`, `moveLimit=15`, `numberOfColours=5`, protocol 0.3, score targets [20000,50000,90000], portals and RNG fields. Tile token counts: {'002005': 9, '002': 47, '006007': 16, '002004008': 9}. Tile token meanings still need verification; do not infer a complete conversion from appearance alone.

Pinned source: https://github.com/MysticCCS/CandyCrushSaga/blob/3519c279c64aac7dca5e80b7ad280263e2456058/resources/game-configurations1.json

This is an actual historical board configuration, **not** a verified match to the wiki's 25-move/49-double-jelly version. No license file was observed in the inspected repository tree. No third-party payload has been imported into the project or running engine; the parsed inspection copy is temporary. Before choosing this historical version, verify tile-code meanings and match a historical board image.
