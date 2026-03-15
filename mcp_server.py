"""
MCP Server for the Cross-Framework Demo.
Exposes research() and write() tools so Claude Desktop or any MCP client
can orchestrate the Relay agents directly.
"""

import asyncio
import json
import os
import uuid

from dotenv import load_dotenv
from mcp.server import Server
from mcp.server.stdio import run_server
from mcp.types import TextContent, Tool

from agent_relay.communicate import Relay
from agent_relay.communicate.types import RelayConfig

load_dotenv()

RUN_ID = os.getenv("RUN_ID", uuid.uuid4().hex[:8])
RESEARCHER_NAME = f"researcher-{RUN_ID}"
WRITER_NAME = f"writer-{RUN_ID}"
MCP_AGENT_NAME = f"mcp-orchestrator-{RUN_ID}"

server = Server("relay-cross-framework")
relay: Relay | None = None


async def get_relay() -> Relay:
    global relay
    if relay is None:
        config = RelayConfig(name=MCP_AGENT_NAME)
        relay = Relay(config)
        await relay.register()
    return relay


async def wait_for_response(r: Relay, from_agent: str, timeout: float = 60.0) -> str:
    """Poll inbox for a response from a specific agent."""
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        try:
            inbox = await r.check_inbox()
            dms = inbox.get("dms", [])
            for dm in dms:
                if dm.get("from") == from_agent:
                    return dm.get("text", "")
        except Exception:
            pass
        await asyncio.sleep(2)
    return "[Timeout waiting for response]"


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="research",
            description=(
                "Submit a topic to the LangGraph Researcher agent. "
                "The researcher will investigate the topic using LLMs and return structured findings. "
                "The findings are also automatically forwarded to the Writer agent."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The topic to research",
                    }
                },
                "required": ["topic"],
            },
        ),
        Tool(
            name="write",
            description=(
                "Submit content to the CrewAI Writer agent. "
                "The writer will produce a polished, publication-ready article from the provided content."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The content or research findings to write an article about",
                    }
                },
                "required": ["content"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    r = await get_relay()

    if name == "research":
        topic = arguments.get("topic", "")
        if not topic:
            return [TextContent(type="text", text="Error: topic is required")]

        # Send topic to researcher via DM
        try:
            await r.send(
                to=RESEARCHER_NAME,
                message=json.dumps({"type": "research_request", "topic": topic}),
            )
        except Exception as e:
            return [TextContent(type="text", text=f"Error sending to researcher: {e}")]

        # Wait for researcher to respond
        response = await wait_for_response(r, RESEARCHER_NAME, timeout=60)

        try:
            data = json.loads(response)
            findings = data.get("findings", data.get("article", response))
            return [TextContent(type="text", text=f"Research findings on '{topic}':\n\n{findings}")]
        except (json.JSONDecodeError, TypeError):
            return [TextContent(type="text", text=f"Research response:\n\n{response}")]

    elif name == "write":
        content = arguments.get("content", "")
        if not content:
            return [TextContent(type="text", text="Error: content is required")]

        # Send content to writer via DM
        try:
            await r.send(
                to=WRITER_NAME,
                message=json.dumps({
                    "type": "research_findings",
                    "topic": "MCP-submitted content",
                    "findings": content,
                }),
            )
        except Exception as e:
            return [TextContent(type="text", text=f"Error sending to writer: {e}")]

        # Wait for writer to respond
        response = await wait_for_response(r, WRITER_NAME, timeout=60)

        try:
            data = json.loads(response)
            article = data.get("article", response)
            return [TextContent(type="text", text=f"Finished article:\n\n{article}")]
        except (json.JSONDecodeError, TypeError):
            return [TextContent(type="text", text=f"Writer response:\n\n{response}")]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    await run_server(server)


if __name__ == "__main__":
    asyncio.run(main())
