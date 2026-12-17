# The LLM game player: product briefing

*Status as of 11 December 2026. Developer detail: [LLM_ARCHITECTURE.md](LLM_ARCHITECTURE.md).
Live data: [pilot report](research/llm-v2-claude-pilot-2026-12-11.md).*

## What the product is

Claude plays a match-3 puzzle level one move at a time and explains every move in plain language.
The goal is a player that gets better by reviewing its own past games, with every change visible to
people.

### The whole system on one page

```mermaid
flowchart LR
  P["Player (Haiku)"] -->|"plays a game"| R[("Game record")]
  R -->|"reviewed by"| S["Strategy Reviewer (Opus)"]
  S -->|"proposed edits"| V["Validation Player (Haiku)"]
  V -->|"adopted if no regression"| M[("Strategy memory")]
  M -->|"next session"| P
```

*Read left to right, then back to the start. Only the Player has run live (1 game). The Strategy
Reviewer and Validation Player have run only offline with pretend models, and no learning gain is
claimed. Between review and validation, Python structural checks filter the edits. A new memory
version is used in a later game only when a script picks it; the browser always uses the shipped
version. Details: [Post-game review](#post-game-review-validation-and-activation).*

The companion map below shows how the Player reaches the game. The data map in
[What is stored, and where](#what-is-stored-and-where) shows how strategy memory is read and versioned.

**Game tools during play.** The tools sit between the game and the Player. The Player never touches
the game directly.

```mermaid
flowchart LR
  G["Match-3 game"] -->|"board"| T["Game tools (Python)"]
  T -->|"moves and measurements"| P["Player (Haiku)"]
  P -->|"chosen move, as text"| T
  T -->|"plays valid move"| G
  T -->|"writes"| L[("Game record")]
```

**Strategy memory.** Agents only read it. Only code adds a version, and only after checks pass. The
Player and the Reviewer receive memory through the tools' prompts, not by opening files. Its data
flow is mapped in [What is stored, and where](#what-is-stored-and-where).

### Roles at a glance

Two Claude models fill the agent roles. Everything else is ordinary Python code or stored data.

| Role | Kind | Model | What it does | Status |
| --- | --- | --- | --- | --- |
| **Player** | Agent | Haiku (fast, cheap) | Chooses and explains each move in a game | Live, 1 game |
| **Strategy Reviewer** | Agent | Opus (stronger) | Reviews finished games and proposes edits to the strategy memory | Offline only, never run live |
| **Strategy Generator** | Role inside the Reviewer's reply | Opus, same call | Turns a human reason or a self-play decision into a named rule: when it applies, what to prefer over what, why, and where it stops. Keeps facts apart from guesses | Offline tests written, not yet run |
| **Validation Player** | Agent | Haiku, the same model as the Player | Re-decides held-back positions with the old and the new memory version | Offline only |
| **Tool Author** | Agent | Opus (default) | Writes new measuring code from recorded games: once per learning episode on its own judgment, and once for a novel reviewer-requested tool | Wired into learning runs, offline-tested with pretend models only. Its only live use so far is the one-off tool discovery experiment |
| **Game tools** | Python code | None | Measure moves, check answers, play moves, pick moves for review, run structural checks | Offline tests |
| **Strategy memory** | Stored data | None | Versioned written strategies and saved example moves | Read by agents, changed only by code |
| **Game record, learning history** | Stored data | None | Per-move records and per-run learning logs | Written by code |

Ordinary code does all the counting. The agents only choose and explain. No agent can call tools,
read files or use the internet. Each one receives a text prompt and returns text, and code checks
that text before anything happens. In this document, "tools" always means our Python code, never
something an agent runs.

**Strategy memory** is a small set of written strategies plus saved example moves ("cases") from
real games. It comes in numbered versions. The shipped version is never edited. Learning creates
new versions alongside it.

### How tested is each part?

**Live** means it ran with a real Claude model, **offline** means it ran only with automated tests
or a pretend model, and **untested** means no test or run has covered it.

| Part | Status |
| --- | --- |
| Player (Haiku) plays a level | Live, 1 game, on the earlier v2.1 |
| Tool Author (Opus) experiment | Live, 1 call, not used in play |
| Strategy Reviewer (Opus) game review | Offline, pretend reviewer only |
| Validation Player (Haiku) checks a new memory version | Offline, pretend validator only |
| Finish-now advice (game tools) | Untested; the idea came from the Tool Author experiment, rebuilt by hand, and feeds into the Player |
| Browser button and learning page | Untested in a browser |

## How a move is made

See the *Game tools during play* map above. Each move goes through these steps:

1. The game hands the tools the board, goals and moves left.
2. The tools measure every legal move on a private copy of the board and look up which strategies
   apply. Memory returns strategy summaries and short labels of offered examples.
3. **Call 1:** the Player receives rules, goals, board, legal moves, measurements and strategies.
4. **Optional call 2 (at most 1 extra round):** the Player may reply with a text request for up to 4
   move details or offered example IDs. The tools fetch only the offered examples and send the same
   prompt plus the requested details. No more requests are allowed.
5. The Player answers with a move ID, the strategies used, a reason and an expectation.
6. The tools validate the answer: legal move, reason present, strategy IDs known.
   - **Valid:** the move is played, and the game record stores boards before and after, prompts,
     replies, strategy versions, timing, cost and outcome.
   - **Unusable answer or failed model call:** an error is returned, no move is played and the game
     waits.

The Player sees strategy summaries up front and can ask for a few full examples by ID, but only IDs
that were offered for this board. The Player reports which strategies it relied on. This is
self-reported and is not checked against its actual reasoning. Memory is read-only during play.
Scripts can choose which memory version to use, but the browser player always uses the shipped one.

## Real example: rocket timing at move 9

This comes from the live pilot game (Kingdom 48, seed `pilot-001`, policy v2.1). Making a rocket
takes one move and firing it takes another. The Player most often gets "make a rocket" against
"finish obstacles now" wrong.

At move 9, rocket A (made at move 8) was ready. The Player had two routes:

```mermaid
flowchart TD
  D{"Move 9: rocket A is ready"}
  D -->|"not chosen"| A["Fire rocket A now<br/>estimate: 14"]
  D -->|"chosen"| B["Make more rockets<br/>moves 9–11 observed: 3"]
```

*Route A was first on the Player's shortlist. Each new rocket on route B still needed another move
to fire. Move 12 then scored 15 with a combo estimated equal to firing rocket A.*

A **tool estimate** counts only a move's first wave, without falling tiles, refills or chain
reactions. An **observed result** is the goal progress the game recorded after the board settled.
These units differ, so estimates are signals, not predictions. The per-move comparisons below come
from the Tool Author experiment's check described in the next section, which was replayed over the
game afterwards. During the game, v2.1 showed the Player each move's finishes but no comparison
between making a rocket and finishing now.

| Move | Choice | Tool estimate | Firing rocket A instead | Observed |
| --- | --- | --- | --- | --- |
| 8 | Create rocket A | 0 now, reach 9 later (9 over 2 moves = 4.5 per move, beats best finish-now of 4) | not yet made | 0 |
| 9 | Create rocket B | 1 now + reach 5 later (3 per move over 2 moves) | 14 | 1 |
| 10 | Create again | 2 now + reach 7 | 14 | 2 |
| 11 | Create again | 0 now + reach 4 | 14 | 0 |
| 12 | Combine two other specials | 14 | 14 | 15 |

Move 8 was a reasonable investment. At move 9, firing rocket A was estimated to finish 14 obstacles,
and it was first on the Player's shortlist. The Player made a new rocket instead, saying it reached
5 obstacles "this turn". It did not, because the new rocket still needed a move to fire. Moves 9 to
11 produced 3 goals in total. Move 12 then scored 15 by combining two other specials, which was
estimated to be worth the same as firing rocket A alone.

## Where the "finish now" advice came from

**Tool Author experiment.** After the pilot, one Opus call acted as a Tool Author. It read the 20
recorded Player decisions, spotted this pattern and wrote a proposal: a small check, 2 test cases
from moves 8 and 9, and a field rename. Both test cases passed. Replayed over the 20 pilot moves,
the check flagged 8 (moves 1, 2, 6, 9, 10, 11, 13 and 16). The experiment ran once. The original
code was executed for offline replay and is outside the gameplay and training pipelines. Outside
this experiment, the Tool Author has been wired into learning runs (once per game, and once per
novel tool request) but has only been tested with pretend models; it has made no live call there.

What happened to each part of the proposal:

| Proposal part | Outcome |
| --- | --- |
| Check idea | Rebuilt by hand in the game tools as finish-now advice; advisory note only, untested |
| Rename of the misleading "immediate reach" label | Not applied |
| Original check code | Kept out of gameplay; used only for offline replay |

**Manually integrated check.** A developer rebuilt the idea by hand in the game tools. A
rocket-making move carries a "consider finishing now" note naming the better move when a bigger
finish exists and the rocket's two-move value is no better, or when only one move remains. Since
tools v2.5 the Player sees this note only when it asks for that move's details. It is
advice only, and the Player still decides. The check has no automated test and has never run live.

## Post-game review, validation and activation

This is the right-hand half of the one-page map, from game record back to strategy memory. A
developer starts it by running the learning script on a game record, or by having the Player play a
new game. The parent strategy memory is copied as version v000.

| Step | Who | What happens | Possible outcomes |
| --- | --- | --- | --- |
| 1. Pick moves | Review tools (Python) | Replay the game, pick moves worth reviewing and set aside held-back positions | — |
| 2. Review | Two blind Players (same model; one without and one with strategy memory), then the Strategy Reviewer (Opus), one call per picked move; offline only, never run live | Both Players answer the same neutral board view without seeing the played move, its reason or outcome, or each other; both answers are saved first. The Reviewer then receives both answers, the played move (optional human note), board evidence, short simulated outcomes, all strategy summaries and related example labels | Valid answer: keep, link example, refine or add strategy. Unusable answer: code's own draft kept, marked unresolved. Missing measurement: tool proposal note; a novel, supported one gets one Tool Author draft that is never run and waits for a person |
| 3. Structural checks | Python | Check the proposed edits | No edit passes: active memory stays v000. Pass: new version v001, strategy version +1, old version kept, examples added, never overwritten |
| 4. Compare | Validation Player (Haiku); offline only | Re-decides held-back positions once with v000 and once with v001 | Regression observed: stays v000. No regression observed: v001 becomes active, no improvement claimed. Comparison could not run: v001 becomes active, reason recorded |
| 5. Use | Script | Picks the active version explicitly for a later Player game | Never the browser |

The learning history records reviews, evidence, edits, outcomes and call counts at every step.

Moves are picked when the outcome missed the expectation, a better rocket was overlooked or the
choice mixed up the two rocket routes. When the Strategy Reviewer finds a missing measurement, it
leaves a note for a person. When that note is a new, well-specified tool whose inputs the existing
board context provides, a separate Tool Author (Opus) is asked once to draft it. The draft includes
example positions where it should and should not fire. The draft is checked and saved for a person
to review. Learning never runs it or switches it on. A note that needs information the context
lacks, such as an engine trace of chained activations, is recorded as missing with no call.
Separately, every learning run asks the Tool Author once about the whole game, even when the
Reviewer asked for nothing or its reviews failed. The Tool Author sees up to 6 representative moves
of different kinds, with what the tools showed, what happened and the board context of the move and
one alternative. It also sees the list of existing tools and any Reviewer notes. It answers "no new
tool needed", "needs information the context lacks", or a draft tool tied to specific moves of that
game. That draft is checked and saved for a person in the same way.
The Player, the two blind Players and the Strategy Generator can also note a measurement they were
missing. The note changes nothing in the game. Learning passes it to this one Tool Author call.
These calls happen only in training scripts. A game played in the browser never triggers them.
Structural checks confirm that:

- nothing old was deleted or overwritten;
- every new example traces back to a real move in that game;
- no held-back position was saved as an example;
- the prompt grew by no more than 25%.

The Validation Player then re-decides a few held-back positions once with each version. It is not a
separate model: it reuses the Player's model (Haiku) and decision path, with a different memory
version. "Regression" means more rocket-route mix-ups, more failed decisions or less agreement with
a human. If the comparison cannot run, edits are adopted on structural checks alone and the reason
is recorded. Each run makes at most one new version. Further improvement needs a new run starting
from that version.

## What is stored, and where

All three kinds of data are local JSON files in the project folder. There is no database.

| Data | Directory | One entry is | Key fields |
| --- | --- | --- | --- |
| **Game records** (local game logs) | `output/llm-v2-games/<UTC time>/` | One game: `config.json`, one `NNN.json` per move, `summary.json` written last | `seed`, `level`, `memory` (version used); per move `before`/`after`, `strategiesCited`, `caseRefsFetched`, `rationale`, `observedResult`, `costUsd`; `status`, `decisionsMade` |
| **Strategy memory, shipped** | `backend/agents/match3/llm_v2/` (`strategies.json`, `cases.json`) | The baseline pair, never written by learning | Strategy `id`, `version`, `summary`, `caseRefs`, `changeLog`; case `id`, `provenance` (level, seed, step), `action`, `rationale` |
| **Strategy memory, learned snapshots** | `output/llm-v2-learning/<run>/memory/vNNN/` | A frozen copy: `strategies.json`, `cases.json`, `meta.json` | Same strategy and case fields; `meta.json` adds `parent`, `diff`, `activation` |
| **Learning run history** | `output/llm-v2-learning/<run>/` | One learning run: `run.json`, `events.jsonl`, `source.json`, `selection.json`, `reviews/`, `candidates.json`, `validation.json` | `settings`, `stages`, `budgets`, `calls`, `activeMemory`, `activation`; picked `training` and `heldOut` moves |

`v000` is always a copy of the parent memory. The read-only learning history page lists the
contents of `output/llm-v2-learning/`. Older standalone review experiments sit in
`output/llm-v2-training/` and are not part of this flow.

```mermaid
flowchart LR
  M[("Strategy memory<br/>selected version")] -->|"read through game tools"| P["Player (Haiku)"]
  P -->|"moves, recorded by game tools"| G[("Game records")]
  G -->|"selected moves (cases)"| S["Strategy Reviewer (Opus)"]
  M -->|"relevant strategies"| S
  S -->|"proposed edits, then<br/>validation results"| H[("Learning run history")]
  H -.->|"passing edits only:<br/>new version vNNN"| M
```

*The Validation Player (Haiku) and the Python structural checks produce the validation results.
The dashed link runs only when validation passes.*

- **Accepted edits make a new version.** They are written as a new `memory/vNNN/` inside the learning
  run, only after structural checks pass. Edits that only link a case become active directly.
  A new named strategy is registered and becomes active too, once its source is recorded and it
  repeats no existing strategy. It is a hypothesis: nobody claims that it improves play. In every
  game the engine checks, move by move, whether what the strategy describes really happens there. If no
  such check exists, the Player sees the strategy marked "unverified".
  An edit that refines an existing strategy is registered in the same way, as a hypothesis. It is
  refused if the text it replaces has changed since the review. A held-out comparison is optional and
  only reported; runs created before this rule keep their old gate. A reworded edit that adds
  no new rule is downgraded to a case-only link. Earlier versions and the shipped memory are never
  overwritten. See `docs/LLM_AGENT_V2.md` for exploration and multi-round series.
- **Past logs stay intact.** Learning reads a game record and hashes it in `source.json`. It does not
  change the record. With `--play`, the new game is stored inside the run directory instead.
- **The next game must pick the memory.** A developer passes the run or version directory to the
  play script (`--memory output/llm-v2-learning/<run>` uses that run's `activeMemory`). The game's
  `config.json` records which version was used. The browser always uses the shipped memory.

So far this flow has run once, offline, with pretend Strategy Reviewer and Validation Player models.
A learned version has never been used in a live game.

## Current capabilities and evidence

| Capability | Status | Evidence |
| --- | --- | --- |
| Player (Haiku) plays a full level, every move chosen by the model | Live, 1 game | Won Kingdom 48 in 20 of 60 moves on v2.1 (current is v2.5) |
| New strategies registered as hypotheses, engine check per move | Offline tests written | Not run live; one engine check exists (falling tiles that enable a disco ball) |
| Game tools: move measurements, legality checks, records | Offline tests | Pretend model |
| "Finish now" advice in current version | Untested | No test and no live game |
| Post-game review and activation | Offline only | One run on the pilot game with pretend Strategy Reviewer and Validation Player; adopted, no improvement measured |
| Live Strategy Reviewer (Opus) review | Not run | None |
| Tool Author check (one-off experiment) | One experiment | 2 of 2 test cases pass; 8 of 20 moves flagged on replay; not used in play |
| Hand-written rocket-after-falling-tiles detector | Switched on | 5 of 5 test cases; reviewer recorded as an AI coding assistant, not a named person |
| Model-generated measuring code (Tool Author in learning runs, per episode and per request) | Not run live | No generated output archived |
| "Ask the LLM" button, learning history page | Built | Not checked in a browser |

## Operating boundaries

- Game rules are never changed to improve a score.
- Agents get no tools, files or internet access. They return text, and code checks it.
- Each learning run has separate limits on the number of model calls for the Player, the Strategy
  Reviewer and the Validation Player. The script stops before a call that would go over a limit.
  Dollar cost is recorded but not capped.
- Strategies and examples are added or versioned, never deleted. The shipped memory is never
  modified, and the browser player always uses it.
- New measuring code needs test cases and a named reviewer before it is switched on. The one
  promotion so far named an AI coding assistant as the reviewer. Learning never writes or runs code.
- "Ask the LLM" is the only browser action that calls a model. It asks the Player for one move.
  Browser games never start a review or a Tool Author call; those run only in training scripts.
  While it waits (up to 120 s per call), that game's page is blocked; other games keep working.

## Progress visibility

Every game produces a per-move record. Every learning run logs each stage, model call, time, cost
and error, and it can resume after an interruption. A read-only learning history page refreshes
every 5 seconds and shows stages, Strategy Reviewer reviews, proposed edits, validation outcomes and
memory versions. It cannot start or approve anything.

## Results so far, and caveats

**Live versus offline.** The only live evidence is one Player game and one Tool Author experiment
call. Everything else used pretend models, including the one learning run, whose Strategy Reviewer
and Validation Player were both pretend. **No learning gain is claimed.** The Strategy Reviewer has
never reviewed a game live.

**Validation is weak by design.** Held-back positions come from the same game as the reviewed
moves. Each version gets one try per position, and outcomes depend on random refills. The check
can catch an obvious regression but cannot measure improvement.

**Speed and cost (pilot).** Decisions averaged 26.1 s (46.5 s at p95), almost all of it model time.
The code took 0.13 s. One-call moves took 22.4 s and two-call moves 46.9 s. The game used 23 calls
and cost USD 0.69. The target is about 5 s per move.

**One seed.** An earlier direct-play run won the same level and seed in 15 moves at about 27.65 s
per move, but it used a different model and pipeline, so neither result shows which approach is
better. There is no comparison yet with the older non-LLM agents.

## What the next experiment measures

The next run replays the same level, seed and move limit with the current version, which has the
"finish now" advice switched on. It measures:

- how often the note says to finish now, and how often the Player follows it;
- moves to win and goal progress per move, compared with the 20-move pilot;
- time and cost per move.

A first live Strategy Reviewer review of that game should follow, recording whether any edit is
adopted. One seed gives direction only. Claims need more seeds and levels.

## Verified state today

The current version is policy v2.18 with tools v2.12 (v2.18: human-first strategy flow: rules written from human reasoning and their human cases are offered first, each is tested and linked to concrete actions in `strategyChecks` before the comparison, and a blind decision also loses rules learned from that decision; v2.17: progress judged against the PACE of remaining goal work over about 3 moves, certainty no longer a preference; v2.16: payoff or setup first, then wide clears near goals over a small non-urgent hit; v2.15: conditional tool findings on their action in the initial prompt; v2.14: optional versioned prompt overlays of a memory). The Player first tests learned strategies, human reasoning first, on the
actual actions. It then compares moves from the facts, treats unmeasured effects as uncertain rather than zero, and
weighs preparation against immediate gain when moves allow. Its prompts are shorter and no longer centred on
rockets. They show the same facts for every legal move in board order, including sure goal progress, and
never rank or recommend one: the Player decides. For some
moves they also show what the move opens, keeps or breaks, and the chances when a target is random. It checks the Player's goal claims against the game engine before a move is made and shows the
engine's own numbers next to the Player's reason. If the claims stay wrong, the legal move is still
played, but the engine's numbers replace the reason. The tests for these changes are written but have not
been run, and nothing here has been run live. One live game was won by the Player with the
earlier v2.1. The hand-written rocket detector is switched on. The "finish now" comparison is now
used only inside training and is not shown to the Player. The review pipeline passes offline tests, the Strategy Reviewer has
never reviewed a game live, and the browser features have not been checked in a browser.
