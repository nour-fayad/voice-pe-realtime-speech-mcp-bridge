import asyncio
import audioop
import base64
import json
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from yarl import URL

from config import DEFAULT_MAX_REPLY_SECONDS

END_TOOL = "end_conversation"
FAREWELL = "Give a brief, natural acknowledgment in the user's language. One short sentence. Do not ask a follow-up question."


class TurnError(RuntimeError):
    """A diagnostic safe to log without exposing a raw event or transport payload."""


def event_codes(**fields):
    return " ".join(f"{name}={value}" for name, value in fields.items()
                    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.-]{1,96}", value))


@dataclass(frozen=True)
class Reply:
    audio: bytes
    end_conversation: bool


@asynccontextmanager
async def home_tools(config):
    headers = {"Authorization": f"Bearer {config.ha_token}"} if config.ha_token else {}
    async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(15, read=90)) as http:
        async with streamable_http_client(config.mcp_url, http_client=http) as (reader, writer, _):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                tools = {}
                cursor = None
                while True:
                    page = await session.list_tools(cursor=cursor)
                    for tool in page.tools:
                        if not config.allowed_tools or tool.name in config.allowed_tools:
                            tools[tool.name] = {"type": "function", "name": tool.name,
                                                "description": tool.description or "", "parameters": tool.inputSchema}
                    cursor = page.nextCursor
                    if not cursor:
                        break
                if config.allowed_tools - tools.keys():
                    raise ValueError("HA_TOOL_ALLOWLIST includes tools not advertised by this endpoint")
                if not tools:
                    raise ValueError("No Home Assistant tools available")
                yield tools, session.call_tool


def session_update(config, tools):
    audio_in = {"turn_detection": {"type": "server_vad", "interrupt_response": config.barge_in}}
    audio_out = {}
    if config.rate == 24000:
        audio_in["format"] = audio_out["format"] = {"type": "audio/pcm", "rate": 24000}
    advertised = list(tools.values())
    instructions = ("You control Home Assistant. Use the supplied tools for device states and actions. "
                    "Never claim success without a successful tool result. If the target is ambiguous, "
                    "ask which device. Keep spoken answers brief.")
    if config.stream_playback:
        instructions += " When tools are needed, call them before speaking. Speak the answer after receiving their results."
    if config.signoff_enabled:
        if END_TOOL in tools:
            raise ValueError(f"Home Assistant tool name {END_TOOL} conflicts with the bridge's local tool")
        advertised.append({"type": "function", "name": END_TOOL,
                           "description": "End this voice conversation with one short spoken reply and no further listening turn.",
                           "parameters": {"type": "object", "properties": {}, "additionalProperties": False}})
        instructions += (" Use the conversation context to decide when to finish. When you decide no further turn is "
                 "needed, call end_conversation by itself, then give one short closing reply. Finish any "
                 "requested actions first. A thank-you can signal the user is done, but keep listening "
                 "if a request or clarification is still open.")
    return {"type": "session.update", "session": {
        "type": "realtime", "audio": {"input": audio_in, "output": audio_out},
        "tools": advertised, "tool_choice": "auto", "instructions": instructions,
    }}


@asynccontextmanager
async def speech_session(http, config, tools):
    url = URL(config.realtime_url)
    if config.model:
        url = url.update_query(model=config.model)
    headers = {"Authorization": f"Bearer {config.s2s_key}"} if config.s2s_key else {}
    async with http.ws_connect(url, headers=headers, heartbeat=30) as socket:
        await socket.send_json(session_update(config, tools))
        async with asyncio.timeout(15):
            while True:
                event = await socket.receive_json()
                if event["type"] == "session.updated":
                    break
                if event["type"] == "error":
                    raise TurnError("Realtime session configuration rejected: " + event_codes(code=event["error"].get("code")))
        yield socket


async def send_microphone(socket, chunks, rate):
    state = None
    while (chunk := await chunks.get()) is not None:
        if rate != 16000:
            chunk, state = audioop.ratecv(chunk, 2, 1, 16000, rate, state)
        await socket.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode("ascii")})


async def execute_call(event, tools, call_tool):
    try:
        name = event["name"]
        args = json.loads(event["arguments"])
        if name not in tools or not isinstance(args, dict):
            raise ValueError("Invalid tool request")
        async with asyncio.timeout(20):
            result = await call_tool(name, args)
        return result.model_dump_json(by_alias=True, exclude_none=True)
    except Exception:
        return json.dumps({"isError": True, "message": "Tool request failed or its outcome is unknown. Do not retry automatically."})


async def receive_reply(socket, tools, call_tool, on_event, rate, *, signoff_enabled=False, on_audio=None,
                        max_reply_seconds=DEFAULT_MAX_REPLY_SECONDS):
    audio = bytearray()
    response_bytes = 0
    remainder = b""
    tool_announced = False
    pending = {}
    delivered = set()
    rounds = 0
    closing = False
    while True:
        event = await socket.receive_json()
        kind = event["type"]
        if kind == "response.output_audio.delta":
            chunk = base64.b64decode(event["delta"], validate=True)
            response_bytes += len(chunk)
            if response_bytes > rate * 2 * max_reply_seconds:
                raise TurnError(f"Spoken response exceeds {max_reply_seconds} seconds")
            if on_audio is None:
                audio.extend(chunk)
            elif not pending and not tool_announced:
                chunk = remainder + chunk
                aligned = len(chunk) & ~1
                if aligned:
                    on_audio(chunk[:aligned])
                remainder = chunk[aligned:]
        elif kind == "response.output_item.added" and event.get("item", {}).get("type") == "function_call":
            tool_announced = True
        elif kind == "response.function_call_arguments.done":
            pending.setdefault(event["call_id"], event)
        elif kind == "response.done":
            response = event["response"]
            if response.get("status") != "completed":
                details = response.get("status_details") or {}
                error = details.get("error") or {}
                raise TurnError("response.done: " + event_codes(status=response.get("status"), reason=details.get("reason"),
                                                                code=error.get("code"), type=error.get("type")))
            for item in response.get("output", []):
                if item.get("type") == "function_call":
                    pending.setdefault(item["call_id"], item)
            if not pending:
                if not response_bytes or response_bytes % 2 or tool_announced:
                    raise TurnError(f"Realtime response has no playable PCM audio (bytes={response_bytes}, tool_announced={tool_announced})")
                return Reply(bytes(audio), closing)
            rounds += 1
            if rounds > 4 or len(pending) > 8 or delivered.intersection(pending):
                raise TurnError("Repeated tool call or tool budget exceeded")
            audio.clear()
            response_bytes = 0
            remainder = b""
            tool_announced = False
            local_calls = set()
            if signoff_enabled:
                for call_id, request in pending.items():
                    if request.get("name") == END_TOOL:
                        try:
                            if json.loads(request["arguments"]) == {}:
                                local_calls.add(call_id)
                        except (KeyError, ValueError, TypeError):
                            pass
            closing = closing or bool(local_calls)
            for call_id, request in pending.items():
                if call_id in local_calls:
                    output = json.dumps({"ending_conversation": True})
                elif closing or (signoff_enabled and request.get("name") == END_TOOL):
                    output = json.dumps({"isError": True, "message": "Tool not executed"})
                else:
                    output = await execute_call(request, tools, call_tool)
                await socket.send_json({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": call_id, "output": output}})
            delivered.update(pending)
            pending.clear()
            followup = {"type": "response.create"}
            if closing:
                followup["response"] = {"tool_choice": "none", "instructions": FAREWELL}
            await socket.send_json(followup)
        elif kind == "error":
            raise TurnError("Realtime error: " + event_codes(code=event["error"].get("code"), type=event["error"].get("type")))
        else:
            on_event(event)