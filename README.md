# Citevault

Ask an Obsidian vault a question. Get back the passages that answer it, each with the note it came from.

It runs on your computer. It needs no API key, and asking a question never writes to your vault.

## Try it

You need [uv](https://docs.astral.sh/uv/) and Node 22 or newer. The demo is a made-up bakery's notes.

```sh
git clone https://github.com/AngelP17/Citevault
cd Citevault
make demo
```

Then open http://127.0.0.1:8765.

On your own notes, from the terminal:

```sh
uv run citevault ask "How often do I feed the starter?" --vault ~/Notes
uv run citevault ask "How often do I feed the starter?" --vault ~/Notes --json
uv run citevault serve --vault ~/Notes
```

Any agent that can run a command can use the `--json` form. Agents that speak MCP can use the read-only server instead, with `ask` and `retrieve` tools:

```sh
uv run --extra mcp citevault mcp --vault ~/Notes
```

[docs/mcp.md](docs/mcp.md) has setup steps for Hermes Agent, OpenClaw and Grok Build.

## What it does

- **Quotes instead of paraphrasing.** By default the answer is text from your notes. If they do not cover the question, it says so.
- **Holds secrets back.** Notes in folders such as `credentials`, notes marked `security_scope: restricted`, and text that looks like a key or password are never indexed.
- **Keeps topics apart, if you want.** Put a `citevault.yaml` in your vault to stop a work question from searching personal notes. See [the demo's](demo_vault/citevault.yaml).
- **Shows how it got there.** Every answer records what was searched and how notes were ranked.

To have a model write the answer from those passages, set `CITEVAULT_LLM_PROVIDER=openai-compatible`, `CITEVAULT_LLM_BASE_URL` and `CITEVAULT_LLM_MODEL` in a `.citevault.env` file. The quoted passages are then sent to that server.

## Limits

- Default search matches words, not meaning. "Heater" will not find "oven" unless you set up an embedding provider.
- The secret gate matches patterns. It can miss a secret, and it refuses any question that contains words like "token" or "password".
- A one-shot `citevault ask` reads and indexes the whole vault each time, about 0.9 s on 2,000 notes. `citevault serve` and `citevault mcp` keep the index between questions and rereads only notes that changed, about 90 ms a question after the first. `make bench` times it on a generated 2,000-note vault.
- `make eval` runs 20 questions over 12 notes. It catches regressions and says nothing about quality on your notes.

MIT licensed.
