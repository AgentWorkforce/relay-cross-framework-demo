<p align="center">
  <img src="assets/agent-relay-logo-black.svg" alt="Agent Relay" width="300" />
</p>

<h3 align="center">Your agents already have hands (MCP). Now give them voices.</h3>

<p align="center">
  Two agents. Two frameworks. One conversation. Zero glue code.
</p>

---

# Cross-Framework Agent Relay Demo

This demo drops a **LangGraph agent** and a **CrewAI agent** into the same Agent Relay workspace. They discover each other, talk to each other, and collaborate on tasks — without either framework knowing the other exists.

An MCP server lets **Claude Desktop** orchestrate both agents from a single chat window.

## What This Demo Shows

- **Cross-framework communication** — LangGraph ↔ CrewAI agents exchanging messages in real time via Agent Relay
- **A2A-compliant Agent Cards** — both agents expose standardized capability descriptions so any client can discover what they do
- **MCP orchestration** — Claude Desktop drives both agents through one unified MCP server (no framework SDKs needed)
- **Zero integration code** — no adapters, no bridges, no custom protocols. Just `relay.send()` and `relay.receive()`

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Claude Desktop                        │
│                   (MCP Client)                           │
└──────────────────────┬──────────────────────────────────┘
                       │ MCP (stdio)
                       ▼
              ┌─────────────────┐
              │   MCP Server    │
              │  (server.py)    │
              └────────┬────────┘
                       │ Agent Relay SDK
                       ▼
            ┌─────────────────────┐
            │    Agent Relay      │
            │    Workspace        │
            └──┬──────────────┬───┘
               │              │
       ┌───────▼───┐   ┌─────▼───────┐
       │ LangGraph │   │   CrewAI    │
       │   Agent   │   │   Agent     │
       │           │   │             │
       │ Research  │   │ Summarize   │
       │ & Analyze │   │ & Draft     │
       └───────────┘   └─────────────┘
```

Both agents register with Agent Relay on startup, publish Agent Cards, and communicate through workspace channels.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure your keys
cp .env.example .env   # then edit with your API keys

# 3. Run the demo
python server.py
```

## How It Works

**Step 1 — Agents register**
Each agent connects to the Relay workspace and publishes an A2A-compliant Agent Card describing its capabilities.

**Step 2 — Discovery**
Agents (or Claude Desktop via MCP) query the workspace to see who's online and what they can do.

**Step 3 — Task delegation**
A task comes in. The MCP server (or an agent) routes it to the right agent based on its Agent Card.

**Step 4 — Cross-framework collaboration**
The LangGraph agent researches and analyzes. It posts results to a Relay channel. The CrewAI agent picks them up, summarizes, and drafts a response. Neither agent imports the other's framework.

**Step 5 — Results surface**
Claude Desktop receives the final output through MCP. The user sees one seamless interaction.

## MCP Integration

Add to your Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "relay-demo": {
      "command": "python",
      "args": ["server.py"],
      "cwd": "/path/to/relay-cross-framework-demo"
    }
  }
}
```

Then in Claude Desktop, you can say things like:

> "Research the latest AI agent protocols and draft a summary memo."

Claude routes research to the LangGraph agent and drafting to the CrewAI agent — automatically.

## A2A Compliance

Both agents expose [Agent Cards](https://google.github.io/A2A/) per the A2A spec:

| Field | LangGraph Agent | CrewAI Agent |
|-------|----------------|--------------|
| `name` | `research-agent` | `drafting-agent` |
| `description` | Research & analysis | Summarization & drafting |
| `capabilities` | `web_search`, `analyze` | `summarize`, `draft` |
| `protocol` | Agent Relay | Agent Relay |

Any A2A-aware client can discover and interact with these agents — not just Claude Desktop.

## Why Agent Relay

| | Agent Relay | DIY A2A |
|---|---|---|
| **Discovery** | Built-in Agent Cards + workspace registry | Roll your own service mesh |
| **Transport** | Managed channels, DMs, threads | Build pub/sub from scratch |
| **Auth** | API key per workspace | Implement mTLS / OAuth yourself |
| **Framework support** | Any framework, same SDK | Write adapters per framework pair |
| **MCP bridge** | Native MCP server support | Build and maintain your own |
| **Time to demo** | Minutes | Weeks |

You don't need to build a communication layer. You need to build agents that do useful things. Let Relay handle the plumbing.

## Links

- [Agent Relay Docs](https://docs.relaycast.dev)
- [Agent Relay SDK (Python)](https://pypi.org/project/agent-relay-sdk/)
- [A2A Protocol Spec](https://google.github.io/A2A/)
- [MCP Specification](https://modelcontextprotocol.io)

---

<p align="center">
  Built with <a href="https://relaycast.dev">Agent Relay</a>
</p>
