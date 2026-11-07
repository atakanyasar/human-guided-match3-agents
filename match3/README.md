# Browser UI

Run `python3 backend/server.py` from the project root and open http://127.0.0.1:8000. Do not open the HTML file directly. See the root README for details.

8×8 board, 5 colors, 32 moves. Clear 4 two-layer crates, 2 three-hit stones, 12 two-layer grass cells and 4 chains; no color collection goals.

- Line of 4: rocket. 2×2 square: propeller. T/L: TNT. Line of 5+: light ball.
- Power-ups are colorless and excluded from normal matches. Select one and press Activate, tap it again, or swap with a neighbor.
- Swap two power-ups to combine them. Two rockets clear a cross; rocket+TNT clears three rows and columns; double TNT has a four-tile radius. Propellers carry the other power-up to a target. Light ball+power-up transforms the most common color. Double light ball clears the board and one crate layer.

See RULES.md in the root for official references and explicit prototype conventions. Environment version is 0.5.0; keep versions separate in experiments.
