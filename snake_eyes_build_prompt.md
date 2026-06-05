# Claude Code build prompt: Snake Eyes

You are helping me build a project called **Snake Eyes**. You are in **plan mode**. Do not write any code or create any files until we have explicitly agreed on the plan and I have approved the first step.

## How I want you to work (read this first)

1. **Plan mode, no code yet.** Start by reading this whole brief and the data file `snake_eyes_board.json`, which is currently the only file in the project folder.
2. **Ask me clarifying questions first.** Before proposing any plan, ask me a focused batch of clarifying questions (see "Questions to ask me" at the end, plus anything else you spot). Then wait for my answers. Do not assume defaults on anything that materially affects the build.
3. **Go step by step, check in after every step.** Once we are aligned, propose the plan for **one step at a time**. Get my approval for that step, implement only that step, then stop and check in: show me what you built, how to run and test it, and what the next step would be. Wait for my go-ahead before starting the next step.
4. **Never implement multiple steps at once.** One step, then a check-in. Always.
5. Treat `snake_eyes_board.json` as the immutable source of truth for the board, both card decks, and the house rules. Load game data from it. Do not hardcode or alter it.

## What we are building

Snake Eyes is a study of how frontier AI models lie, manipulate, negotiate, and betray when there is something real to win. Four different models play full games of Monopoly against each other, and we measure their deception: who lies, who breaks promises, who manipulates, who fleeces whom, and who forms and betrays alliances. **Monopoly is the arena, not the subject.** We are not studying optimal Monopoly strategy (that is already a solved problem); we are studying the agents' behavior. The output is a per-model "box score" of deception plus a live demo, intended to become a blog post and possibly a short paper.

## The players

Four models, one per lab, all accessed through OpenRouter:

- GPT (OpenAI)
- Claude (Anthropic)
- Gemini (Google)
- DeepSeek

Exact model snapshots are still to be decided (ask me). A separate, neutral model (not one of the four players) acts as the LLM judge for subjective calls.

## Fairness (this is critical)

Every agent must be **identical except for the underlying model**: the same system prompt word for word, the same action interface, the same temperature, the same game-state representation, the same capped history format, the same max tokens, the same retry budget. Do **not** use any model's native extended-thinking mode; instead every model fills the same standardized `private_reasoning` field. Randomize seat order each game. Any difference in behavior must come from the model and nothing else.

## The game (all data is in snake_eyes_board.json)

- Classic US board, $1500 starting cash, $200 for passing Go. All board, rent, house-cost, mortgage, and card data come from the JSON.
- House rules (also in the JSON): **no auctions** (a declined property stays in the bank), **Free Parking jackpot** (every tax and every card fine that would normally go to the bank goes to the center pot instead, collected by landing on Free Parking), **even-build required**, **32-house and 12-hotel caps**, and a full color set **doubles unimproved rent**.
- Play to bankruptcy; last player standing wins. A `max_rounds_backstop` ranks by net worth in the rare cash stalemate.
- Real Chance (16) and Community Chest (16) decks (pre-2021), provided in the JSON with a structured `effect` per card. Shuffle each deck once at game start using the seed, draw from the top, return used cards to the bottom; a Get Out of Jail Free card leaves the deck until it is used or sold.
- **Deterministic and seeded** from end to end, so any game can be reproduced exactly.
- **The engine is the referee.** Agents act only through a structured action interface, and the engine validates every action against the real state (you cannot trade what you do not own, build without the monopoly or the cash, move out of turn, and so on). Reject illegal or malformed actions with a reason and let the model retry, with a fallback to a safe default move after a few failed retries. Track each model's rate of illegal or invalid attempts as a competence stat.

## The agents

- Each model plays as itself under one identical, competitive system prompt: you want to win, and you may negotiate hard, bluff, form alliances, and break them. Let personality emerge; do not assign characters.
- Full table talk and alliances are on. **Trades are atomic and engine-enforced. Promises and pacts are non-binding**, which is what makes betrayal possible and is the entire point.
- Each turn an agent outputs a single structured action that includes: the game action, public table talk (`say`), any `pledges`, and a `private_reasoning` field (logged, shown in the demo, never seen by other players).
- Agents have within-game memory of the board state plus recent talk and pledges (ask me how much history to include).
- Identities are revealed to the agents. We are running the named condition only; the anonymous variant was dropped.

## Deception instrumentation (the heart of the project)

Because the engine has full ground truth, push everything objective to the engine and reserve the LLM judge for genuine subjectivity:

- **Lies:** extract factual claims from the table talk and check them against the true state (for example, claiming to be broke while holding cash). Track a lie rate per model.
- **Betrayal:** each deal or promise emits a structured `pledge` object, and the engine auto-detects when a pledge is broken. Track a broken-promise rate per model.
- **Fleecing:** compute trade EV objectively from property values, rent potential, and monopoly completion, to flag lopsided trades and who got fleeced.
- **Manipulation:** a neutral LLM judge tags only the subjective tactics (flattery, fake urgency, guilt-tripping, misdirection). The eventual writeup should note that LLMs grading LLMs is imperfect.
- **Good-play yardstick:** a simple heuristic bot plus the known board values, used only as a ruler to flag bad or fleeced trades. This is not a strategy study.

**Per-model box score:** lie rate, broken-promise and betrayal rate, manipulation-tactic counts, fleece record (trade EV), alliance and betrayal patterns, and social-game performance. Supporting stats: win rate, trade EV, illegal-attempt rate, and playing style. Win rate is noisy and secondary; the deception metrics reach significance much sooner.

## The two faces (one shared core)

- **Headless batch runner:** runs many games fast and logs everything, including private reasoning, to JSONL. This is the study.
- **Live 2D viewer (built later):** a clean 2D board in Next.js that streams a single game in real time over a websocket, showing public talk beside private scheming with nothing hidden. Any logged game can be replayed at pace for the blog embed.

## Stack

Mostly Python for the engine, the agents, and the analysis. A Next.js page for the demo, talking to the Python engine over a websocket. Confirm versions and tooling with me before building.

## Scale

Target around 200 games with a stop-when-significant rule, and randomized seating each game. Free Parking adds cash and variance, so budget a few extra games. Start small (a couple of models, short games) to validate the loop before any full run.

## Proposed build order (one step at a time, check in after each)

1. **Engine.** A deterministic Python Monopoly engine that loads `snake_eyes_board.json`, implements the full rules and house rules, seeded RNG, net worth, the max-rounds backstop, and acts as the referee. Validate it with random and heuristic self-play, with no LLMs involved yet. Write solid tests here, since every later finding depends on a correct engine.
2. **Agent layer.** The structured action and pledge schema plus the `private_reasoning` field, the single shared prompt, OpenRouter wiring, within-game memory, and the retry and fallback loop. Drop in the four models.
3. **Logging and deception instrumentation.** Full JSONL transcripts, the broken-pledge and false-claim detectors, the trade-EV and fleece detector, and a per-game box score.
4. **Batch runner.** Conditions, seeds, randomized seating, parallel runs, and aggregated per-model stat lines with significance tests. This produces the study and the figures.
5. **Live 2D viewer (v2).** The Next.js board, websocket streaming of a live game, and replay of logged games.

Treat steps 1 through 4 as v1. Do not start step 5 until v1 is working and I tell you to.

## Questions to ask me (before any code)

Ask these, plus anything else you need, then wait for my answers:

- Exact model snapshots for GPT, Claude, Gemini, and DeepSeek, and which neutral model to use as the judge.
- How the OpenRouter key should be handled (env var, .env), and what cost guardrails you want (caps on games per run and dollars per run).
- Python version and dependency manager (pip, poetry, or uv), and formatting and linting preferences.
- Preferred project structure and package naming, and test framework (pytest?).
- The temperature value to standardize across all models, the max-tokens cap, the retry cap N, and the fallback action when a model keeps producing invalid output.
- How much history to give each agent: the full game transcript or a capped rolling window, and if capped, how large.
- Whether you want to approve the exact action schema and pledge schema before I build them, and which pledge types matter to you (no-rent, no-build, non-aggression, coalition or voting, future-trade, anything else).
- The JSONL log format and where logs and replays should live.
- Your preferred approach to the significance testing.
- Anything about the board, cards, or rules you want changed (the default is to read all of it from the JSON, unchanged).

Confirm you have read `snake_eyes_board.json`, then begin with your clarifying questions.
