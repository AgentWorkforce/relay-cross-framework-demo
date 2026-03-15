"""
LangGraph-style Researcher Agent
Uses a state graph pattern (simple state machine) to research topics
and send findings to the Writer agent via Agent Relay DMs.
"""

import asyncio
import json
import os
import time
import uuid
from enum import Enum
from typing import Any, Callable

from aiohttp import web
from dotenv import load_dotenv
from openai import AsyncOpenAI

from agent_relay.communicate import Relay
from agent_relay.communicate.types import RelayConfig

load_dotenv()

FREE_MODEL = "nvidia/nemotron-3-nano-30b-a3b:free"
SMART_MODEL = "openai/gpt-4o-mini"
RUN_ID = os.getenv("RUN_ID", uuid.uuid4().hex[:8])
AGENT_NAME = f"researcher-{RUN_ID}"
WRITER_NAME = f"writer-{RUN_ID}"
HTTP_PORT = int(os.getenv("RESEARCHER_PORT", "8091"))

# --- Agent Card (A2A) ---

AGENT_CARD = {
    "name": AGENT_NAME,
    "description": "LangGraph-style Researcher agent. Receives a topic, researches it using LLMs, and sends structured findings to the Writer agent.",
    "url": f"http://localhost:{HTTP_PORT}",
    "skills": [
        {
            "name": "research",
            "description": "Research a given topic and produce structured findings",
            "inputSchema": {"type": "object", "properties": {"topic": {"type": "string"}}},
        }
    ],
    "framework": "LangGraph-style",
    "model": FREE_MODEL,
}


# --- LangGraph-style State Machine ---

class State(str, Enum):
    IDLE = "idle"
    RECEIVE_TOPIC = "receive_topic"
    RESEARCH = "research"
    SEND_FINDINGS = "send_findings"
    DONE = "done"


class AgentState:
    def __init__(self):
        self.current: State = State.IDLE
        self.topic: str = ""
        self.findings: str = ""
        self.tokens_used: int = 0
        self.cost: float = 0.0
        self.latency: float = 0.0
        self.model_used: str = ""


class StateGraph:
    """Minimal LangGraph-style state graph."""

    def __init__(self):
        self.nodes: dict[str, Callable] = {}
        self.edges: dict[str, str] = {}
        self.entry: str | None = None

    def add_node(self, name: str, fn: Callable):
        self.nodes[name] = fn

    def add_edge(self, from_node: str, to_node: str):
        self.edges[from_node] = to_node

    def set_entry(self, name: str):
        self.entry = name

    async def run(self, state: AgentState) -> AgentState:
        current = self.entry
        while current and current in self.nodes:
            await self.nodes[current](state)
            current = self.edges.get(current)
        return state


# --- Researcher Agent ---

class ResearcherAgent:
    def __init__(self, event_callback: Callable | None = None):
        self.relay: Relay | None = None
        self.llm = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY", ""),
        )
        self.graph = StateGraph()
        self.state = AgentState()
        self.event_callback = event_callback
        self._build_graph()
        self._pending_topics: asyncio.Queue[str] = asyncio.Queue()
        self._http_runner: web.AppRunner | None = None

    def _build_graph(self):
        self.graph.add_node("receive_topic", self._receive_topic)
        self.graph.add_node("research", self._research)
        self.graph.add_node("send_findings", self._send_findings)
        self.graph.set_entry("receive_topic")
        self.graph.add_edge("receive_topic", "research")
        self.graph.add_edge("research", "send_findings")

    async def _emit(self, event_type: str, data: dict[str, Any] | None = None):
        event = {
            "agent": AGENT_NAME,
            "framework": "LangGraph-style",
            "event": event_type,
            "timestamp": time.time(),
            **(data or {}),
        }
        if self.event_callback:
            await self.event_callback(event)

    async def _receive_topic(self, state: AgentState):
        state.current = State.RECEIVE_TOPIC
        await self._emit("state_change", {"state": "receive_topic", "topic": state.topic})

    async def _research(self, state: AgentState):
        state.current = State.RESEARCH
        await self._emit("thinking", {"state": "research", "topic": state.topic})

        model = FREE_MODEL
        t0 = time.time()
        try:
            resp = await self.llm.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a thorough researcher. Given a topic, produce well-structured findings with key facts, statistics, and insights. Format with clear sections."},
                    {"role": "user", "content": f"Research this topic thoroughly and provide structured findings:\n\n{state.topic}"},
                ],
                max_tokens=1500,
            )
            content = resp.choices[0].message.content
            # Handle reasoning-only responses
            if not content:
                reasoning = getattr(resp.choices[0].message, "reasoning", None)
                if reasoning:
                    content = f"[Reasoning-only response]\n{reasoning}"
                else:
                    content = "[No content returned from model]"
            state.findings = content
            state.tokens_used = getattr(resp.usage, "total_tokens", 0) if resp.usage else 0
            state.model_used = model
        except Exception as e:
            state.findings = f"[Research error: {e}] Falling back to summary of topic: {state.topic}"
            state.model_used = model

        state.latency = time.time() - t0
        state.cost = state.tokens_used * 0.000001  # rough estimate

        await self._emit("model_used", {
            "model": state.model_used,
            "tokens": state.tokens_used,
            "cost": state.cost,
            "latency": round(state.latency, 2),
        })

    async def _send_findings(self, state: AgentState):
        state.current = State.SEND_FINDINGS
        await self._emit("relay_dm", {"to": WRITER_NAME, "preview": state.findings[:200]})

        try:
            await self.relay.send(
                to=WRITER_NAME,
                message=json.dumps({
                    "type": "research_findings",
                    "topic": state.topic,
                    "findings": state.findings,
                    "model": state.model_used,
                    "tokens": state.tokens_used,
                }),
            )
        except Exception as e:
            await self._emit("error", {"message": f"Relay send failed (429?): {e}"})

        state.current = State.DONE
        await self._emit("state_change", {"state": "done"})

    async def _start_http(self):
        app = web.Application()
        app.router.add_get("/.well-known/agent-card.json", self._handle_agent_card)
        self._http_runner = web.AppRunner(app)
        await self._http_runner.setup()
        site = web.TCPSite(self._http_runner, "0.0.0.0", HTTP_PORT)
        await site.start()

    async def _handle_agent_card(self, _request):
        return web.json_response(AGENT_CARD)

    async def _on_dm(self, message: dict[str, Any]):
        """Handle incoming DMs (e.g., article back from writer)."""
        text = message.get("text", "")
        sender = message.get("from", "unknown")
        await self._emit("relay_dm_received", {"from": sender, "preview": text[:200]})

    async def submit_topic(self, topic: str):
        await self._pending_topics.put(topic)

    async def start(self):
        await self._start_http()
        await self._emit("agent_online", {"port": HTTP_PORT})

        config = RelayConfig(name=AGENT_NAME)
        self.relay = Relay(config)
        await self.relay.register()
        await self._emit("registered", {"name": AGENT_NAME})

        # Listen for DMs in background
        asyncio.create_task(self._listen_loop())
        # Process topics in background
        asyncio.create_task(self._topic_loop())

    async def _listen_loop(self):
        while True:
            try:
                inbox = await self.relay.check_inbox()
                dms = inbox.get("dms", [])
                for dm in dms:
                    await self._on_dm(dm)
            except Exception:
                pass
            await asyncio.sleep(3)

    async def _topic_loop(self):
        while True:
            topic = await self._pending_topics.get()
            self.state = AgentState()
            self.state.topic = topic
            await self.graph.run(self.state)

    async def stop(self):
        if self._http_runner:
            await self._http_runner.cleanup()
        if self.relay:
            try:
                await self.relay.remove_agent(name=AGENT_NAME)
            except Exception:
                pass


# --- Standalone entry ---

async def main():
    agent = ResearcherAgent(event_callback=lambda e: print(json.dumps(e, indent=2)) or asyncio.sleep(0))

    async def _cb(e):
        print(json.dumps(e, indent=2))

    agent.event_callback = _cb
    await agent.start()
    print(f"Researcher agent '{AGENT_NAME}' online on port {HTTP_PORT}")
    print("Waiting for DMs or topics...")

    # Keep running
    try:
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        await agent.stop()


if __name__ == "__main__":
    asyncio.run(main())
