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

RELAY_CFG = RelayConfig(
    workspace=os.environ.get("RELAY_WORKSPACE", "demo"),
    api_key=os.environ.get("RELAY_API_KEY", "demo-key"),
    base_url=os.environ.get("RELAY_BASE_URL", "https://api.relaycast.dev"),
)

# OpenRouter for LLM calls
llm = AsyncOpenAI(
    api_key=os.environ.get("OPENROUTER_API_KEY", ""),
    base_url="https://openrouter.ai/api/v1",
)

# A2A Agent Card
AGENT_CARD = {
    "name": AGENT_NAME,
    "description": "LangGraph-style research agent that investigates topics and sends findings via Relay DMs",
    "framework": "LangGraph",
    "model": FREE_MODEL,
    "skills": [
        {"id": "research", "name": "Research Topics", "description": "Investigates any topic using web knowledge"},
        {"id": "summarize", "name": "Summarize Findings", "description": "Distills research into clear bullet points"},
    ],
    "url": f"http://localhost:8090",
}


# ── LangGraph-style State Machine ──────────────────────────────

class State(Enum):
    IDLE = "idle"
    RECEIVE_TOPIC = "receive_topic"
    RESEARCH = "research"
    SEND_FINDINGS = "send_findings"
    DONE = "done"


class ResearcherAgent:
    """LangGraph-style agent with explicit state transitions."""

    def __init__(self, event_callback: Callable | None = None):
        self.state = State.IDLE
        self.relay: Relay | None = None
        self.event_cb = event_callback or (lambda e: None)
        self.current_topic: str = ""
        self.findings: str = ""

    async def emit(self, event: dict):
        """Send event to the UI."""
        if asyncio.iscoroutinefunction(self.event_cb):
            await self.event_cb(event)
        else:
            self.event_cb(event)

    async def start(self):
        """Register with Relay and start listening."""
        self.relay = Relay(AGENT_NAME, RELAY_CFG)
        await self.relay.__aenter__()

        await self.emit({
            "type": "agent_online",
            "agent": "Researcher",
            "name": AGENT_NAME,
            "model": FREE_MODEL,
            "role": "Research & Analysis",
            "framework": "LangGraph",
            "color": "blue",
            "desc": "State graph agent. Receives topics, researches using free model, DMs findings to Writer.",
            "skills": AGENT_CARD["skills"],
        })
        await self.emit({"type": "a2a_card", "agent": "Researcher", "card": AGENT_CARD})

        # Listen for incoming DMs
        self.relay.on_message(self._handle_message)

    async def _handle_message(self, msg):
        """Handle incoming Relay DMs."""
        try:
            data = json.loads(msg.text)
        except (json.JSONDecodeError, AttributeError):
            data = {"text": str(getattr(msg, 'body', msg))}

        if data.get("type") == "research_request":
            self.current_topic = data.get("topic", "unknown")
            await self._transition(State.RECEIVE_TOPIC)
        elif data.get("type") == "article_complete":
            await self.emit({
                "type": "article_complete",
                "tid": data.get("tid", ""),
                "article": data.get("article", ""),
            })

    async def research_topic(self, topic: str, tid: str = ""):
        """External trigger: start researching a topic."""
        self.current_topic = topic
        tid = tid or uuid.uuid4().hex[:8]
        await self._run_graph(tid)
        return tid

    async def _run_graph(self, tid: str):
        """Execute the state graph: receive → research → send."""
        # State: RESEARCH
        self.state = State.RESEARCH
        await self.emit({
            "type": "thinking",
            "agent": "Researcher",
            "color": "blue",
            "detail": f"Researching: {self.current_topic}",
            "model": FREE_MODEL,
            "tid": tid,
        })

        t0 = time.time()
        try:
            resp = await llm.chat.completions.create(
                model=FREE_MODEL,
                messages=[
                    {"role": "system", "content": "You are a thorough research analyst. Given a topic, produce detailed findings with key facts, recent developments, and important statistics. Use bullet points."},
                    {"role": "user", "content": f"Research this topic thoroughly: {self.current_topic}"},
                ],
                max_tokens=1500,
            )
            content = resp.choices[0].message.content
            if not content:
                # Handle reasoning-only responses
                content = getattr(resp.choices[0].message, 'reasoning', None) or "Research findings unavailable."
            self.findings = content
            tokens = resp.usage.total_tokens if resp.usage else 0
            cost = tokens * 0.00001  # approximate free model cost
        except Exception as e:
            self.findings = f"Research failed: {e}"
            tokens = 0
            cost = 0

        ms = int((time.time() - t0) * 1000)
        await self.emit({
            "type": "model_used",
            "agent": "Researcher",
            "color": "blue",
            "model": FREE_MODEL,
            "tokens": tokens,
            "cost": cost,
            "ms": ms,
        })

        await self.emit({
            "type": "research_complete",
            "tid": tid,
            "findings": self.findings[:500],
        })

        # State: SEND_FINDINGS — DM the writer
        self.state = State.SEND_FINDINGS
        await self.emit({
            "type": "thinking",
            "agent": "Researcher",
            "color": "blue",
            "detail": f"Sending findings to Writer via Relay DM",
            "model": FREE_MODEL,
            "tid": tid,
        })

        payload = json.dumps({
            "type": "write_request",
            "topic": self.current_topic,
            "findings": self.findings,
            "tid": tid,
        })

        try:
            await self.relay.send(WRITER_NAME, payload)
            await self.emit({
                "type": "relay_dm",
                "from_agent": "Researcher",
                "from_name": AGENT_NAME,
                "to_agent": "Writer",
                "to_name": WRITER_NAME,
                "tid": tid,
                "preview": f"Research findings for: {self.current_topic}",
            })
        except Exception as e:
            await self.emit({
                "type": "error",
                "agent": "Researcher",
                "detail": f"Failed to DM Writer: {e}",
            })

        self.state = State.DONE

    async def _transition(self, new_state: State):
        """Log state transitions (LangGraph-style)."""
        old = self.state
        self.state = new_state
        await self.emit({
            "type": "state_transition",
            "agent": "Researcher",
            "from": old.value,
            "to": new_state.value,
        })

    async def stop(self):
        """Cleanup."""
        if self.relay:
            try:
                await self.relay.__aexit__(None, None, None)
            except Exception:
                pass
