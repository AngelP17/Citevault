# Citevault as an MCP server

`citevault mcp` runs a read-only [MCP](https://modelcontextprotocol.io) server over stdio for one vault. Agents get two tools:

| Tool | Input | Returns |
| --- | --- | --- |
| `ask` | `question` | `answer`, numbered `citations` (`source`, `heading`, `quote`), `confidence` (`answer`, `answer_with_caveat`, `insufficient_context` or `refuse_secret`), `answer_id` |
| `retrieve` | `question`, `limit` (default 6) | the `domain` the question was routed to and the matching `notes` (`source`, `score`, `reason`), with no note text |

Both tools are marked read-only. The server:

- reads only the vault it was started with; no tool can pick another folder,
- never writes to the vault: memory capture is off for this process even if `CITEVAULT_MEMORY_CAPTURE` is set,
- keeps the secret gate: held-back notes are never indexed, and `ask` refuses questions about keys or passwords,
- logs each answer under `CITEVAULT_HOME`, which defaults to `~/.citevault` for this command because a client can start it from any folder,
- keeps its index in memory between questions and rereads only notes that changed.

## Run it

From a clone of this repository:

```sh
uv sync --extra mcp
uv run citevault mcp --vault /absolute/path/to/your/vault
```

The command waits for a client on stdin. Every client below starts it for you, so in each one the command is:

```text
uv --directory /absolute/path/to/Citevault run --extra mcp citevault mcp --vault /absolute/path/to/your/vault
```

Use absolute paths: clients do not start servers from your shell, so `~` and relative paths may not mean what you expect. Settings from a `.citevault.env` file are read from the folder the server starts in, which with `--directory` is the Citevault clone.

To check it by hand, the MCP Inspector's CLI works as a client:

```sh
npx @modelcontextprotocol/inspector --cli \
  uv --directory /absolute/path/to/Citevault run --extra mcp citevault mcp --demo \
  --method tools/call --tool-name ask --tool-arg "question=Which breaker feeds the oven?"
```

## Hermes Agent

Add it to `~/.hermes/config.yaml`:

```yaml
mcp_servers:
  citevault:
    command: "uv"
    args: ["--directory", "/absolute/path/to/Citevault", "run", "--extra", "mcp", "citevault", "mcp", "--vault", "/absolute/path/to/your/vault"]
```

Hermes also has `hermes mcp add NAME --command ... --args ...`, which connects first and asks which tools to enable; `--args` has to come last. Hermes names the tools `mcp_citevault_ask` and `mcp_citevault_retrieve`. Start a new session to load them. ([Hermes MCP docs](https://hermes-agent.nousresearch.com/docs/user-guide/features/mcp))

## OpenClaw

Add it under `mcp.servers` in your OpenClaw config:

```json5
{
  mcp: {
    servers: {
      citevault: {
        command: "uv",
        args: ["--directory", "/absolute/path/to/Citevault", "run", "--extra", "mcp", "citevault", "mcp", "--vault", "/absolute/path/to/your/vault"],
        enabled: true,
      },
    },
  },
}
```

Then check that it starts and answers:

```sh
openclaw mcp doctor citevault --probe
```

`openclaw mcp add` with `--command`, `--arg` (once per argument) and `--cwd` saves the same entry from the command line. ([OpenClaw MCP docs](https://docs.openclaw.ai/tools/mcp))

## Grok Build

```sh
grok mcp add citevault -- uv --directory /absolute/path/to/Citevault run --extra mcp citevault mcp --vault /absolute/path/to/your/vault
```

That writes to `~/.grok/config.toml` (add `--scope project` for `.grok/config.toml` in the current repository). By hand:

```toml
[mcp_servers.citevault]
command = "uv"
args = ["--directory", "/absolute/path/to/Citevault", "run", "--extra", "mcp", "citevault", "mcp", "--vault", "/absolute/path/to/your/vault"]
```

([Grok Build MCP docs](https://docs.x.ai/build/features/mcp-servers))

## Other clients

Any client that starts a stdio server from a command and arguments can use the same `command` and `args` as above.
