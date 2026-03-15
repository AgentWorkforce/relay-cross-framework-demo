"""
CrewAI-style Writer Agent
Uses Agent/Task/Crew patterns to receive research findings
and produce a polished article, communicating via Agent Relay DMs.
"""

import asyncio
import json
import os
import time
import uuid
from dataclasses import dataclass, field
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
AGENT_NAME = f"writer-{RUN_ID}"
RESEARCHER_NAME = f"researcher-{RUN_ID}"
HTTP_PORT = int(os.getenv("WRITER_PORT", "8092"))

# --- Agent Card (A2A) ---

AGENT_CARD = {
    "name": AGENT_NAME,
    "description": "CrewAI-style Writer agent. Receives research findings and produces a polished, publication-ready article.",
    "url": f"http://localhost:{HTTP_PORT}",
    "skills": [
        {
            "name": "write_article",
            "description": "Write a polished article from research findings",
            "inputSchema": {"type": "object", "properties": {"findings": {"type": "string"}}},
        }
    ],
    "framework": "CrewAI-style",
    "model": SMART_MODEL,
}


# --- CrewAI-style Primitives ---

@dataclass
class Agent:
    role: str
    goal: str
    backstory: str
    model: str = SMART_MODEL
    verbose: bool = True


@dataclass
class Task:
    description: str
    expected_output: str
    agent: Agent | None = None
    context: str = ""
    result: str = ""


@dataclass
class Crew:
    agents: list[Agent] = field(default_factory=list)
    tasks: list[Task] = field(default_factory=list)
    verbose: bool = True

    async def kickoff(self, llm_client: AsyncOpenAI, event_callback: Callable | None = None) -> list[Task]:
        for task in self.tasks:
            agent = task.agent or (self.agents[0] if self.agents else None)
            if not agent:
                continue

            model = agent.model
            t0 = time.time()

            if event_callback:
                await event_callback({
                    "agent": AGENT_NAME,
                    "framework": "CrewAI-style",
                    "event": "thinking",
                    "task": task.description[:100],
                    "model": model,
                    "timestamp": time.time(),
                })

            try:
                resp = await llm_client.chat.completions.create(
                    model=model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                f"You are a {agent.role}.\n"
                                f"Goal: {agent.goal}\n"
                                f"Backstory: {agent.backstory}\n\n"
                                f"Expected output: {task.expected_output}"
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"{task.description}\n\nContext:\n{task.context}",
                        },
                    ],
                    max_tokens=2000,
                )
                content = resp.choices[0].message.content
                # Handle reasoning-only responses
                if not content:
                    reasoning = getattr(resp.choices[0].message, "reasoning", None)
                    content = f"[Reasoning-only]\n{reasoning}" if reasoning else "[No content]"

                task.result = content
                tokens = getattr(resp.usage, "total_tokens", 0) if resp.usage else 0
                latency = time.time() - t0
                cost = tokens * 0.000002  # gpt-4o-mini rough estimate

                if event_callback:
                    await event_callback({
                        "agent": AGENT_NAME,
                        "framework": "CrewAI-style",
                        "event": "model_used",
                        "model": model,
                        "tokens": tokens,
                        "cost": cost,
                        "latency": round(latency, 2),
                        "timestamp": time.time(),
                    })

            except Exception as e:
                task.result = f"[Error: {e}]"

        return self.tasks


# --- Writer Agent ---

class WriterAgent:
    def __init__(self, event_callback: Callable | None = None):
        self.relay: Relay | None = None
        self.llm = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY", ""),
        )
        self.event_callback = event_callback
        self._http_runner: web.AppRunner | None = None

        # CrewAI-style agent definition
        self.crew_agent = Agent(
            role="Senior Technical Writer",
            goal="Transform research findings into engaging, well-structured articles",
            backstory=(
                "You are a seasoned technical writer with 15 years of experience. "
                "You excel at taking complex research and making it accessible, "
                "engaging, and publication-ready. You structure articles with clear "
                "headings, compelling introductions, and actionable conclusions."
            ),
            model=SMART_MODEL,
        )

    async def _emit(self, event_type: str, data: dict[str, Any] | None = None):
        event = {
            "agent": AGENT_NAME,
            "framework": "CrewAI-style",
            "event": event_type,
            "timestamp": time.time(),
            **(data or {}),
        }
        if self.event_callback:
            await self.event_callback(event)

    async def _write_article(self, topic: str, findings: str) -> str:
        task = Task(
            description=f"Write a polished, publication-ready article about: {topic}",
            expected_output="A well-structured article with title, introduction, body sections, and conclusion. 500-800 words.",
            agent=self.crew_agent,
            context=findings,
        )

        crew = Crew(agents=[self.crew_agent], tasks=[task])
        results = await crew.kickoff(self.llm, self.event_callback)
        return results[0].result if results else "[No output]"

    async def _on_dm(self, message: dict[str, Any]):
        text = message.get("text", "")
        sender = message.get("from", "unknown")
        await self._emit("relay_dm_received", {"from": sender, "preview": text[:200]})

        # Try to parse as research findings
        try:
            payload = json.loads(text)
            if payload.get("type") == "research_findings":
                topic = payload.get("topic", "Unknown topic")
                findings = payload.get("findings", "")

                await self._emit("state_change", {"state": "writing", "topic": topic})
                article = await self._write_article(topic, findings)
                await self._emit("state_change", {"state": "sending_article"})

                # Send article back to researcher
                try:
                    await self.relay.send(
                        to=sender,
                        message=json.dumps({
                            "type": "finished_article",
                            "topic": topic,
                            "article": article,
                        }),
                    )
                    await self._emit("relay_dm", {"to": sender, "preview": article[:200]})
                except Exception as e:
                    await self._emit("error", {"message": f"Relay send failed: {e}"})

                await self._emit("resolution", {"topic": topic, "article_length": len(article)})
                return
        except (json.JSONDecodeError, TypeError):
            pass

        # Handle direct write requests
        await self._emit("state_change", {"state": "writing", "topic": "direct request"})
        article = await self._write_article("Direct request", text)

        try:
            await self.relay.send(
                to=sender,
                message=json.dumps({"type": "finished_article", "article": article}),
            )
            await self._emit("relay_dm", {"to": sender, "preview": article[:200]})
        except Exception as e:
            await self._emit("error", {"message": f"Relay send failed: {e}"})

    async def write_from_content(self, content: str) -> str:
        """Direct write method for MCP server use."""
        return await self._write_article("Direct request", content)

    async def _start_http(self):
        app = web.Application()
        app.router.add_get("/.well-known/agent-card.json", self._handle_agent_card)
        self._http_runner = web.AppRunner(app)
        await self._http_runner.setup()
        site = web.TCPSite(self._http_runner, "0.0.0.0", HTTP_PORT)
        await site.start()

    async def _handle_agent_card(self, _request):
        return web.json_response(AGENT_CARD)

    async def start(self):
        await self._start_http()
        await self._emit("agent_online", {"port": HTTP_PORT})

        config = RelayConfig(name=AGENT_NAME)
        self.relay = Relay(config)
        await self.relay.register()
        await self._emit("registered", {"name": AGENT_NAME})

        # Listen for DMs
        asyncio.create_task(self._listen_loop())

    async def _listen_loop(self):
        while True:
            try:
                inbox = await self.relay.check_inbox()
                dms = inbox.get("dms", [])
                for dm in dms:
                    asyncio.create_task(self._on_dm(dm))
            except Exception:
                pass
            await asyncio.sleep(3)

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
    async def _cb(e):
        print(json.dumps(e, indent=2))

    agent = WriterAgent(event_callback=_cb)
    await agent.start()
    print(f"Writer agent '{AGENT_NAME}' online on port {HTTP_PORT}")
    print("Waiting for research findings via DM...")

    try:
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        await agent.stop()


if __name__ == "__main__":
    asyncio.run(main())
