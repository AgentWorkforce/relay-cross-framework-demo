"""
FastAPI server for the Cross-Framework Demo.
Starts both agents, provides WebSocket event feed, and REST API.
"""

import asyncio
import json
import os
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

load_dotenv()

RUN_ID = os.getenv("RUN_ID", uuid.uuid4().hex[:8])
os.environ["RUN_ID"] = RUN_ID

from agents.researcher import ResearcherAgent, AGENT_NAME as RESEARCHER_NAME
from agents.writer import WriterAgent, AGENT_NAME as WRITER_NAME

# --- Event Bus ---

class EventBus:
    def __init__(self, max_cache: int = 200):
        self._subscribers: list[asyncio.Queue] = []
        self._cache: deque[dict] = deque(maxlen=max_cache)

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        # Send cached events to late joiners
        for event in self._cache:
            q.put_nowait(event)
        self._subscribers.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue):
        if q in self._subscribers:
            self._subscribers.remove(q)

    async def publish(self, event: dict):
        # Cache agent_online events and all events for replay
        self._cache.append(event)
        for q in self._subscribers:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass


event_bus = EventBus()

# --- Stats Tracker ---

class StatsTracker:
    def __init__(self):
        self.agents: dict[str, dict[str, Any]] = {}
        self.total_tokens: int = 0
        self.total_cost: float = 0.0
        self.total_requests: int = 0
        self.research_results: list[dict] = []

    def update_from_event(self, event: dict):
        agent = event.get("agent", "unknown")
        evt = event.get("event", "")

        if agent not in self.agents:
            self.agents[agent] = {
                "framework": event.get("framework", "unknown"),
                "model": "",
                "tokens": 0,
                "cost": 0.0,
                "latency": 0.0,
                "status": "offline",
            }

        if evt == "agent_online":
            self.agents[agent]["status"] = "online"
        elif evt == "model_used":
            self.agents[agent]["model"] = event.get("model", "")
            self.agents[agent]["tokens"] += event.get("tokens", 0)
            self.agents[agent]["cost"] += event.get("cost", 0.0)
            self.agents[agent]["latency"] = event.get("latency", 0.0)
            self.total_tokens += event.get("tokens", 0)
            self.total_cost += event.get("cost", 0.0)
        elif evt == "thinking":
            self.agents[agent]["status"] = "thinking"
        elif evt == "resolution":
            self.agents[agent]["status"] = "idle"
            self.total_requests += 1
            self.research_results.append(event)
        elif evt == "state_change":
            self.agents[agent]["status"] = event.get("state", "unknown")

    def to_dict(self) -> dict:
        return {
            "agents": self.agents,
            "total_tokens": self.total_tokens,
            "total_cost": round(self.total_cost, 6),
            "total_requests": self.total_requests,
        }


stats = StatsTracker()


# --- Event Callback ---

async def event_callback(event: dict):
    # Normalize: agents emit "type", UI expects "event"
    if "type" in event and "event" not in event:
        event["event"] = event.pop("type")
    if "timestamp" not in event:
        event["timestamp"] = time.time()
    stats.update_from_event(event)
    await event_bus.publish(event)


# --- Agents ---

researcher: ResearcherAgent | None = None
writer: WriterAgent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global researcher, writer

    researcher = ResearcherAgent(event_callback=event_callback)
    writer = WriterAgent(event_callback=event_callback)

    # Start researcher first
    await researcher.start()
    # Stagger registration
    await asyncio.sleep(2)
    await writer.start()

    await event_bus.publish({
        "event": "system",
        "message": f"Cross-framework demo ready. Run ID: {RUN_ID}",
        "researcher": RESEARCHER_NAME,
        "writer": WRITER_NAME,
        "timestamp": time.time(),
    })

    yield

    # Cleanup
    if researcher:
        await researcher.stop()
    if writer:
        await writer.stop()


# --- FastAPI App ---

app = FastAPI(
    title="Relay Cross-Framework Demo",
    description="LangGraph Researcher + CrewAI Writer talking through Agent Relay",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Models ---

class ResearchRequest(BaseModel):
    topic: str


# --- Routes ---

@app.get("/", response_class=HTMLResponse)
async def index():
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Relay Cross-Framework Demo</title>
<style>
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { font-family: 'SF Mono', 'Fira Code', monospace; background: #0d1117; color: #c9d1d9; padding: 20px; }
  h1 { color: #58a6ff; margin-bottom: 8px; font-size: 1.4em; }
  .subtitle { color: #8b949e; margin-bottom: 20px; font-size: 0.9em; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; }
  .card h3 { color: #58a6ff; margin-bottom: 8px; font-size: 1em; }
  .stat { display: flex; justify-content: space-between; padding: 4px 0; border-bottom: 1px solid #21262d; }
  .stat-label { color: #8b949e; }
  .stat-value { color: #f0f6fc; font-weight: bold; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.75em; }
  .badge-langgraph { background: #1f6feb33; color: #58a6ff; }
  .badge-crewai { background: #3fb95033; color: #3fb950; }
  .badge-online { background: #3fb95033; color: #3fb950; }
  .badge-thinking { background: #d2992233; color: #d29922; }
  .input-row { display: flex; gap: 8px; margin-bottom: 20px; }
  input[type="text"] { flex: 1; background: #0d1117; border: 1px solid #30363d; color: #c9d1d9; padding: 10px 14px; border-radius: 6px; font-family: inherit; font-size: 0.9em; }
  button { background: #238636; color: #fff; border: none; padding: 10px 20px; border-radius: 6px; cursor: pointer; font-family: inherit; font-weight: bold; }
  button:hover { background: #2ea043; }
  button:disabled { background: #21262d; color: #484f58; cursor: not-allowed; }
  #events { background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px; max-height: 500px; overflow-y: auto; }
  .event { padding: 6px 0; border-bottom: 1px solid #21262d; font-size: 0.85em; display: flex; gap: 8px; }
  .event-time { color: #484f58; min-width: 80px; }
  .event-agent { min-width: 140px; }
  .event-type { color: #d29922; min-width: 100px; }
  .event-detail { color: #8b949e; flex: 1; word-break: break-word; }
</style>
</head>
<body>
<h1>&#x1f310; Relay Cross-Framework Demo</h1>
<p class="subtitle">LangGraph Researcher + CrewAI Writer &mdash; communicating through Agent Relay</p>

<div class="input-row">
  <input type="text" id="topic" placeholder="Enter a research topic..." />
  <button id="go" onclick="submitTopic()">Research</button>
</div>

<div class="grid">
  <div class="card" id="researcher-card">
    <h3><span class="badge badge-langgraph">LangGraph</span> Researcher</h3>
    <div class="stat"><span class="stat-label">Status</span><span class="stat-value" id="r-status">connecting...</span></div>
    <div class="stat"><span class="stat-label">Model</span><span class="stat-value" id="r-model">-</span></div>
    <div class="stat"><span class="stat-label">Tokens</span><span class="stat-value" id="r-tokens">0</span></div>
    <div class="stat"><span class="stat-label">Latency</span><span class="stat-value" id="r-latency">-</span></div>
  </div>
  <div class="card" id="writer-card">
    <h3><span class="badge badge-crewai">CrewAI</span> Writer</h3>
    <div class="stat"><span class="stat-label">Status</span><span class="stat-value" id="w-status">connecting...</span></div>
    <div class="stat"><span class="stat-label">Model</span><span class="stat-value" id="w-model">-</span></div>
    <div class="stat"><span class="stat-label">Tokens</span><span class="stat-value" id="w-tokens">0</span></div>
    <div class="stat"><span class="stat-label">Latency</span><span class="stat-value" id="w-latency">-</span></div>
  </div>
</div>

<div id="events"><div style="color:#484f58">Waiting for events...</div></div>

<script>
const eventsDiv = document.getElementById('events');
let firstEvent = true;

function addEvent(e) {
  if (firstEvent) { eventsDiv.innerHTML = ''; firstEvent = false; }
  const div = document.createElement('div');
  div.className = 'event';
  const t = new Date(e.timestamp * 1000).toLocaleTimeString();
  const agent = e.agent || 'system';
  const fw = e.framework || '';
  const badgeClass = fw.includes('LangGraph') ? 'badge-langgraph' : fw.includes('CrewAI') ? 'badge-crewai' : '';
  let detail = '';
  if (e.event === 'model_used') detail = `${e.model} | ${e.tokens} tok | $${e.cost?.toFixed(5)} | ${e.latency}s`;
  else if (e.event === 'relay_dm') detail = `→ ${e.to}: ${e.preview || ''}`;
  else if (e.event === 'relay_dm_received') detail = `← ${e.from}: ${e.preview || ''}`;
  else if (e.event === 'thinking') detail = e.topic || e.task || '';
  else if (e.event === 'state_change') detail = e.state || '';
  else if (e.event === 'resolution') detail = `Topic: ${e.topic} (${e.article_length} chars)`;
  else if (e.event === 'system') detail = e.message || '';
  else if (e.event === 'error') detail = e.message || '';
  else detail = JSON.stringify(e).substring(0, 200);

  div.innerHTML = '<span class="event-time">' + t + '</span>'
    + '<span class="event-agent"><span class="badge ' + badgeClass + '">' + agent + '</span></span>'
    + '<span class="event-type">' + e.event + '</span>'
    + '<span class="event-detail">' + detail + '</span>';
  eventsDiv.appendChild(div);
  eventsDiv.scrollTop = eventsDiv.scrollHeight;

  // Update agent cards
  if (agent.startsWith('researcher')) {
    if (e.event === 'model_used') { document.getElementById('r-model').textContent = e.model; document.getElementById('r-tokens').textContent = e.tokens; document.getElementById('r-latency').textContent = e.latency + 's'; }
    if (e.event === 'agent_online' || e.event === 'state_change' || e.event === 'registered') document.getElementById('r-status').textContent = e.state || e.event;
  }
  if (agent.startsWith('writer')) {
    if (e.event === 'model_used') { document.getElementById('w-model').textContent = e.model; document.getElementById('w-tokens').textContent = e.tokens; document.getElementById('w-latency').textContent = e.latency + 's'; }
    if (e.event === 'agent_online' || e.event === 'state_change' || e.event === 'registered') document.getElementById('w-status').textContent = e.state || e.event;
  }
}

const ws = new WebSocket('ws://' + location.host + '/ws');
ws.onmessage = (msg) => addEvent(JSON.parse(msg.data));
ws.onclose = () => addEvent({event:'system', message:'WebSocket closed', timestamp: Date.now()/1000});

async function submitTopic() {
  const input = document.getElementById('topic');
  const btn = document.getElementById('go');
  const topic = input.value.trim();
  if (!topic) return;
  btn.disabled = true;
  btn.textContent = 'Working...';
  try {
    const resp = await fetch('/api/research', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({topic}) });
    const data = await resp.json();
    if (!resp.ok) addEvent({event:'error', message: data.detail || 'Request failed', timestamp: Date.now()/1000});
  } catch(e) { addEvent({event:'error', message: e.message, timestamp: Date.now()/1000}); }
  btn.disabled = false;
  btn.textContent = 'Research';
  input.value = '';
}

document.getElementById('topic').addEventListener('keydown', (e) => { if (e.key === 'Enter') submitTopic(); });
</script>
</body>
</html>"""


@app.post("/api/research")
async def submit_research(req: ResearchRequest):
    if not researcher:
        return JSONResponse({"detail": "Researcher agent not ready"}, status_code=503)

    await event_bus.publish({
        "event": "topic_submitted",
        "agent": "server",
        "topic": req.topic,
        "timestamp": time.time(),
    })

    asyncio.create_task(researcher.research_topic(req.topic))

    return {"status": "ok", "topic": req.topic, "researcher": RESEARCHER_NAME, "writer": WRITER_NAME}


@app.get("/api/stats")
async def get_stats():
    return stats.to_dict()


@app.get("/api/agents")
async def get_agents():
    from agents.researcher import AGENT_CARD as R_CARD
    from agents.writer import AGENT_CARD as W_CARD
    return {"researcher": R_CARD, "writer": W_CARD}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    q = event_bus.subscribe()
    try:
        while True:
            event = await q.get()
            await ws.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        event_bus.unsubscribe(q)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8090)
