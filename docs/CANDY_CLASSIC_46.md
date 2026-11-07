# Candy Crush classic Level 46: verified reference

This reference is historical Flash level 46, not the current wiki's 25-move version. It is not yet connected to the game engine. No original artwork or executable game code is imported.

## Sources

- [Archived configuration](https://github.com/MysticCCS/CandyCrushSaga/blob/3519c279c64aac7dca5e80b7ad280263e2456058/resources/game-configurations1.json): entry totalLevel=46, episode=4, local level=11. gameData is a nested JSON string.
- [Editor code mapping](https://github.com/metrokitten/CandyCrushLevelEditor/blob/3cf26cb8bab9e43270c0d9194987f9277735d476/script.js): independent implementation of tile identifiers, inspected without executing it.
- [Archive preview](https://raw.githubusercontent.com/MysticCCS/CandyCrushSaga/3519c279c64aac7dca5e80b7ad280263e2456058/images/levels/46.png): viewed in browser; the central 3×3 locked area and surrounding diamond of frosting agree with the decoded layout. The thumbnail is only 111×98, so this is structural corroboration, not pixel-perfect verification of individual candy colors.
- [September 2014 guide](https://www.candycrush-cheats.com/level/46): independently describes 9 jellies, 15 moves, 20,000 points and the sequence of clearing frosting then locks/jellies.

Third-party data/marks remain with their respective owners. The archive does not provide a verified redistribution license; provenance is preserved. This is a local research reference, not a claim of an openly licensed official dataset.

## Decoded elements

| Components | Meaning | Cells |
| --- | --- | --- |
| 002 | Random normal candy | 47 |
| 002+005 | Random candy with candy cannon | 9 |
| 006+007 | Blocker marker + regular single-hit frosting | 16 |
| 002+004+008 | Random candy + double jelly + liquorice lock | 9 |

Total: 81 cells, 9×9, five colors, 15 moves. The nine double-jelly cells have 18 jelly layers, not 49 squares. Score targets: 20,000 / 50,000 / 90,000. The original score target is part of the historical specification; adapting only the jelly goal would be a documented gameplay change.

The middle 3×3 cells are locked and double-jellied, surrounded by a frosting diamond. Cannons occupy the first array row. Random normal colors are not fixed in the level definition. Original RNG/refill behavior is not reproduced by our Python RNG.

## Reproduce the reference conversion

```sh
python3 scripts/inspect_candy_level.py /path/to/game-configurations1.json --level 46 --output levels/reference
python3 scripts/check.py
```

The decoder rejects unrecognized tile codes; it must not silently map unknown blockers to existing objects. Generated JSON explicitly marks the result `playable: false`. Generated SVG uses our own abstract symbols.

Before a playable import: support 9×9 geometry throughout engine/helpers/UI, distinct jelly and liquorice-lock mechanics, single-hit frosting, and a separate Candy Crush rule profile. Our existing Royal Match chain and power-up rules are not interchangeable. Fix the chosen historical version and document any remaining differences.

## Playable Royal adaptation (environment 0.7.0)

`levels/candy-46-royal.json` now maps the decoded reference into the local engine. It preserves all 81 positions, five colors and 15 moves. Regular frosting becomes a single-hit crate; the nine double jellies are omitted; liquorice locks become Royal chains. Chains require power-up hits and preserve their released tile for the current wave. This is intentionally different from Candy Crush lock matching rules.

The sole win objective is breaking the nine chains. Crates are intermediate blockers, not extra win objectives. No grass is present in this adaptation; chain/grass coexistence and shared-hit behavior were not verified for Royal Match. Source score goals, original RNG, exact cannon/refill behavior and Candy Crush power-up rules are not reproduced. Our existing segment refill, Royal power-ups and combinations remain active. Difficulty must be measured again; the wiki's current Hard rating cannot be transferred to this adaptation.

Choose **Classic 46 · Royal adaptation** in the browser level selector. This adaptation is the new default. Other prototype levels remain available.
