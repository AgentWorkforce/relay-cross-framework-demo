"""
CrewAI-style Writer Agent
Uses a role/goal/backstory pattern to write polished articles
from research findings received via Agent Relay DMs.
"""

import asyncio
import json
import os
import time
import uuid
from typing import Any, Callable

from dotenv import load_dotenv
from openai import AsyncOpenAI

from agent_relay.communicate import Relay
from agent_relay.communicate.types import RelayConfig

load_dotenv()

FREE_MODEL = "nvidia/nemotron-3-nano-30b-a3b:free"
SMART_MODEL = "openai/gpt-4o-mini"
RUN_ID = os.getenv("RUN_ID", uuid.uuid4().hex[:8])
AGENT_NAME = f"writer-{RUN_ID}"
RESEARCHER_NAME = f"researcher-{RUN_ID}"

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
    "description": "CrewAI-style writing agent that crafts polished articles from research findings",
    "framework": "CrewAI",
    "model": SMART_MODEL,
    "skills": [
        {"id": "write", "name": "Article Writing", "description": "Transforms research into engaging articles"},
        {"id": "edit", "name": "Copy Editing", "description": "Polishes prose for clarity and impact"},
    ],
    "url": f"http://localhost:8090",
}


# ── CrewAI-style Agent Definition ──────────────────────────────

class CrewAgent:
    """CrewAI-style agent with role, goal, and backstory."""

    def __init__(self, role: str, goal: str, backstory: str, model: str):
        self.role = role
        self.goal = goal
        self.backstory = backstory
        self.model = model

    @property
    def system_prompt(self) -> str:
        return f"""You are a {self.role}.

Goal: {self.goal}

Backstory: {self.backstory}

Write in a clear, engaging style. Use headers, bullet points, and emphasis where appropriate.
Format the output as a well-structured article in markdown."""


class CrewTask:
    """CrewAI-style task definition."""

    def __init__(self, description: str, expected_output: str, agent: CrewAgent):
        self.description = description
        self.expected_output = expected_output
        self.agent = agent


# Define the writer crew agent
WRITER_CREW = CrewAgent(
    role="Senior Technical Writer & Editor",
    goal="Transform raw research findings into polished, engaging articles that inform and captivate readers",
    backstory="You're a veteran tech journalist with 15 years of experience at publications like Wired, "
              "The Verge, and MIT Technology Review. You have a knack for making complex topics accessible "
              "while maintaining technical accuracy. Your articles are known for their clear structure, "
              "vivid examples, and actionable insights.",
    model=SMART_MODEL,
)


class WriterAgent:
    """CrewAI-style agent that receives research and produces articles."""

    def __init__(self, event_callback: Callable | None = None):
        self.relay: Relay | None = None
        self.event_cb = event_callback or (lambda e: None)
        self.crew = WRITER_CREW

    async def emit(self, event: dict):
        """Send event to the UI."""
        if asyncio.iscoroutinefunction(self.event_cb):
            await self.event_cb(event)
        else:
            self.event_cb(event)

    async def start(self):
        """Register with Relay and start listening for research findings."""
        self.relay = Relay(AGENT_NAME, RELAY_CFG)
        await self.relay.__aenter__()

        await asyncio.sleep(2)  # Stagger registration

        await self.emit({
            "type": "agent_online",
            "agent": "Writer",
            "name": AGENT_NAME,
            "model": SMART_MODEL,
            "role": self.crew.role,
            "framework": "CrewAI",
            "color": "orange",
            "desc": f"Premium model with role/goal/backstory. {self.crew.goal[:80]}...",
            "skills": AGENT_CARD["skills"],
        })
        await self.emit({"type": "a2a_card", "agent": "Writer", "card": AGENT_CARD})

        # Listen for incoming DMs
        self.relay.on_message(self._handle_message)

    async def _handle_message(self, msg):
        """Handle incoming Relay DMs — expect research findings."""
        try:
            data = json.loads(msg.text)
        except (json.JSONDecodeError, AttributeError):
            return

        if data.get("type") == "write_request":
            topic = data.get("topic", "unknown")
            findings = data.get("findings", "")
            tid = data.get("tid", uuid.uuid4().hex[:8])

            await self.emit({
                "type": "relay_dm",
                "from_agent": "Researcher",
                "from_name": RESEARCHER_NAME,
                "to_agent": "Writer",
                "to_name": AGENT_NAME,
                "tid": tid,
                "preview": f"Research findings for: {topic}",
            })

            await self._write_article(topic, findings, tid)

    async def _write_article(self, topic: str, findings: str, tid: str):
        """CrewAI-style task execution: write an article from findings."""
        task = CrewTask(
            description=f"Write a polished article about '{topic}' based on these research findings:\n\n{findings}",
            expected_output="A well-structured article with introduction, key findings, analysis, and conclusion",
            agent=self.crew,
        )

        await self.emit({
            "type": "thinking",
            "agent": "Writer",
            "color": "orange",
            "detail": f"Writing article: {topic} (CrewAI task with role: {self.crew.role})",
            "model": SMART_MODEL,
            "tid": tid,
        })

        t0 = time.time()
        try:
            resp = await llm.chat.completions.create(
                model=SMART_MODEL,
                messages=[
                    {"role": "system", "content": self.crew.system_prompt},
                    {"role": "user", "content": task.description},
                ],
                max_tokens=2000,
            )
            content = resp.choices[0].message.content
            if not content:
                content = getattr(resp.choices[0].message, 'reasoning', None) or "Article generation failed."
            article = content
            tokens = resp.usage.total_tokens if resp.usage else 0
            cost = tokens * 0.00015  # gpt-4o-mini pricing approximation
        except Exception as e:
            article = f"Article generation failed: {e}"
            tokens = 0
            cost = 0

        ms = int((time.time() - t0) * 1000)
        await self.emit({
            "type": "model_used",
            "agent": "Writer",
            "color": "orange",
            "model": SMART_MODEL,
            "tokens": tokens,
            "cost": cost,
            "ms": ms,
        })

        # DM the article back to the researcher
        payload = json.dumps({
            "type": "article_complete",
            "topic": topic,
            "article": article,
            "tid": tid,
        })

        try:
            await self.relay.send(RESEARCHER_NAME, payload)
            await self.emit({
                "type": "relay_dm",
                "from_agent": "Writer",
                "from_name": AGENT_NAME,
                "to_agent": "Researcher",
                "to_name": RESEARCHER_NAME,
                "tid": tid,
                "preview": f"Finished article: {topic}",
            })
        except Exception as e:
            await self.emit({
                "type": "error",
                "agent": "Writer",
                "detail": f"Failed to DM Researcher: {e}",
            })

        await self.emit({
            "type": "article_complete",
            "tid": tid,
            "article": article,
        })

        await self.emit({
            "type": "complete",
            "tid": tid,
            "resolved_by": "Writer (CrewAI)",
        })

    async def stop(self):
        """Cleanup."""
        if self.relay:
            try:
                await self.relay.__aexit__(None, None, None)
            except Exception:
                pass
