import array
import asyncio
import audioop
import base64
import io
import json
import unittest
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import soundfile
from aiohttp import web
from aiohttp.test_utils import TestServer
from aioesphomeapi import APIClient

from bridge import Config, Playback, Satellite
from realtime import execute_call, home_tools, receive_reply, send_microphone, session_update


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_turn_transcript_logging(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                config = Config.load({"HA_MCP_URL": "http://unused", "VOICE_LOG_TRANSCRIPTS": str(enabled)})
                socket = AsyncMock()
                socket.receive_json.side_effect = [
                    {"type": "conversation.item.input_audio_transcription.completed", "transcript": "Is the lamp on?"},
                    {"type": "response.output_audio_transcript.delta", "item_id": "a", "delta": "Draft answer"},
                    {"type": "response.output_audio_transcript.delta", "item_id": "b", "delta": "Checking "},
                    {"type": "response.output_audio_transcript.delta", "item_id": "b", "delta": "again"},
                    {"type": "response.output_audio_transcript.done", "item_id": "a", "transcript": "The lamp is off."},
                    {"type": "response.done", "response": {"status": "failed", "status_details": {
                        "error": {"code": "tts_failed", "message": "private payload not for logs"}}}},
                ]

                @asynccontextmanager
                async def session(*args):
                    yield socket

                satellite = Satellite(Mock(spec=APIClient), None, config, Playback("http://unused"), {}, None)
                with patch("bridge.speech_session", session), self.assertLogs(level="INFO") as captured:
                    await satellite.start("", 0, None, "wake")
                    marker = f"conversation={satellite.conversation_id[:8]} turn=1"
                    await satellite.task
                logs = "\n".join(captured.output)
                self.assertIn("tts_failed", logs)
                self.assertIn("status=failed", logs)
                self.assertNotIn("private payload", logs)
                self.assertNotIn("Draft answer", logs)
                for text in ("User transcript: 'Is the lamp on?'", "Assistant transcript: 'The lamp is off.'",
                             "Assistant transcript (partial): 'Checking again'"):
                    self.assertEqual(logs.count(text), int(enabled))
                for line in captured.output:
                    if "transcript" in line or "Voice turn failed" in line:
                        self.assertIn(marker, line)

    async def test_cancel_live_stream_releases_reader(self):
        playback = Playback("")
        app = web.Application()
        app.router.add_get("/reply/{key}.flac", playback.fetch)
        async with TestServer(app) as server, aiohttp.ClientSession() as http, asyncio.timeout(3):
            playback.base_url = str(server.make_url("")).rstrip("/")
            satellite = Satellite(Mock(spec=APIClient), http, Config.load({"HA_MCP_URL": "http://unused"}), playback, {}, None)
            with patch("bridge.speech_session") as session:
                session.return_value.__aenter__ = AsyncMock(side_effect=asyncio.CancelledError)
                await satellite.start("", 0, None, "wake")
                url = satellite.live.url
                await satellite.cancel()
                async with http.get(url) as response:
                    self.assertEqual(response.status, 410)
            stream = playback.open_stream(24000)
            stream.append(bytes(24000))
            async with http.get(stream.url) as response:
                await response.content.readexactly(stream.length)
                stream.abort()
                self.assertEqual(await response.read(), b"")

    async def test_live_audio_decodes_before_response_done(self):
        playback = Playback("")
        app = web.Application()
        app.router.add_get("/reply/{key}.flac", playback.fetch)
        ready = asyncio.Event()
        incoming, socket, device = asyncio.Queue(), AsyncMock(), Mock(spec=APIClient)
        socket.receive_json = incoming.get
        events = []

        def signal(kind, data):
            events.append((kind.name, data))
            if kind.name == "VOICE_ASSISTANT_INTENT_PROGRESS":
                ready.set()

        @asynccontextmanager
        async def session(*args):
            yield socket

        device.send_voice_assistant_event.side_effect = signal
        pcm = array.array("h", range(8000)).tobytes()
        delta = {"type": "response.output_audio.delta", "delta": base64.b64encode(pcm).decode()}
        config = Config.load({"HA_MCP_URL": "http://unused"})
        async with TestServer(app) as server, aiohttp.ClientSession() as http, asyncio.timeout(4):
            playback.base_url = str(server.make_url("")).rstrip("/")
            satellite = Satellite(device, http, config, playback, {}, None)
            with patch("bridge.speech_session", session):
                await satellite.start("", 0, None, "wake")
                try:
                    incoming.put_nowait(delta)
                    await ready.wait()
                    url = events[0][1]["url"]
                    async with http.get(url) as response:
                        self.assertEqual(response.headers["Transfer-Encoding"], "chunked")
                        stream = satellite.live
                        early = await response.content.readexactly(stream.length)
                        with soundfile.SoundFile(io.BytesIO(early)) as decoder:
                            self.assertEqual(bytes(decoder.buffer_read(1000, dtype="int16")),
                                             audioop.ratecv(pcm, 2, 1, 16000, 48000, None)[0][:2000])
                        self.assertFalse(satellite.task.done())
                        incoming.put_nowait(delta)
                        incoming.put_nowait({"type": "response.done", "response": {"status": "completed"}})
                        await satellite.task
                        received = early + await response.read()
                        self.assertEqual(received[len(stream.header):], stream.buffer.getvalue()[len(stream.header):])
                    self.assertEqual(events.count(("VOICE_ASSISTANT_INTENT_PROGRESS", {"tts_start_streaming": "1"})), 1)
                    self.assertIn(("VOICE_ASSISTANT_TTS_END", {"url": url}), events)
                finally:
                    await satellite.cancel()

    async def test_transcript_alone_never_requests_close(self):
        cases = [("Thank you!", "true", 4), ("Thank you, turn the lamp off.", "true", 4),
                 ("Goodbye.", "true", 4), ("Goodbye.", "false", 4), ("Thanks.", "true", 1)]
        for text, setting, turns in cases:
            with self.subTest(text=text, setting=setting):
                config = Config.load({"HA_MCP_URL": "http://unused", "VOICE_MAX_TURNS": str(turns), "VOICE_END_CONVERSATION": setting})
                advertised = session_update(config, {})["session"]["tools"]
                self.assertEqual([tool["name"] for tool in advertised], ["end_conversation"] if setting == "true" and turns > 1 else [])
                socket = AsyncMock()
                socket.receive_json.side_effect = [
                    {"type": "conversation.item.input_audio_transcription.completed", "transcript": text},
                    {"type": "response.output_audio.delta", "delta": "AQACAA=="},
                    {"type": "response.done", "response": {"status": "completed"}},
                ]
                reply = await receive_reply(socket, {}, None, Mock(), config.rate, signoff_enabled=config.signoff_enabled)
                self.assertFalse(reply.end_conversation)
                self.assertEqual(reply.audio, b"\x01\x00\x02\x00")

    async def test_end_tool_plays_farewell_and_skips_followup(self):
        call = {"type": "function_call", "call_id": "bye-1", "name": "end_conversation", "arguments": "{}"}
        socket = AsyncMock()
        socket.receive_json.side_effect = [
            {"type": "conversation.item.input_audio_transcription.completed", "transcript": "Thank you!"},
            {"type": "response.done", "response": {"status": "completed", "output": [call]}},
            {"type": "response.output_audio.delta", "delta": "AQACAA=="},
            {"type": "response.done", "response": {"status": "completed"}},
        ]

        @asynccontextmanager
        async def session(*args):
            yield socket

        config = Config.load({"HA_MCP_URL": "http://unused", "VOICE_MAX_TURNS": "4", "VOICE_STREAM_PLAYBACK": "false"})
        device, playback, home_action = Mock(spec=APIClient), AsyncMock(), AsyncMock()
        satellite = Satellite(device, None, config, playback, {}, home_action)
        with patch("bridge.speech_session", session):
            await satellite.start("", 0, None, "wake")
            await asyncio.wait_for(satellite.task, 1)
        home_action.assert_not_awaited()
        playback.publish.assert_awaited_once_with(b"\x01\x00\x02\x00", config.rate)
        tool_result, final_request = [entry.args[0] for entry in socket.send_json.await_args_list]
        self.assertEqual(tool_result["item"]["call_id"], "bye-1")
        self.assertEqual(final_request["response"]["tool_choice"], "none")
        events = [(entry.args[0].name, entry.args[1]) for entry in device.send_voice_assistant_event.call_args_list]
        self.assertIn(("VOICE_ASSISTANT_INTENT_END", {"continue_conversation": "0", "conversation_id": ""}), events)
        self.assertEqual([kind for kind, _ in events[-3:]], ["VOICE_ASSISTANT_TTS_START", "VOICE_ASSISTANT_TTS_END", "VOICE_ASSISTANT_RUN_END"])
        self.assertFalse(satellite.listening)

    async def test_conversation_followup(self):
        for outcome in ("second_reply", "silence", "device_stop", "different_id"):
            with self.subTest(outcome=outcome):
                incoming, endings = asyncio.Queue(), asyncio.Queue()
                sessions = []
                socket = AsyncMock()
                socket.receive_json = incoming.get

                @asynccontextmanager
                async def session(*args):
                    sessions.append("opened")
                    try:
                        yield socket
                    finally:
                        sessions.append("closed")

                def device_event(kind, data):
                    if kind.name == "VOICE_ASSISTANT_INTENT_END":
                        endings.put_nowait(data)

                def queue_reply():
                    for event in ({"type": "input_audio_buffer.speech_started"}, {"type": "input_audio_buffer.speech_stopped"},
                                  {"type": "response.output_audio.delta", "delta": "AQACAA=="},
                                  {"type": "response.done", "response": {"status": "completed"}}):
                        incoming.put_nowait(event)

                config = Config.load({"HA_MCP_URL": "http://unused", "VOICE_MAX_TURNS": "2", "VOICE_FOLLOWUP_SECONDS": "1"})
                device = Mock(spec=APIClient)
                device.send_voice_assistant_event.side_effect = device_event
                satellite = Satellite(device, None, config, Playback("http://unused"), {}, None)
                with patch("bridge.speech_session", session):
                    await satellite.start("", 0, None, "wake")
                    queue_reply()
                    first = await asyncio.wait_for(endings.get(), 1)
                    self.assertEqual(first["continue_conversation"], "1")
                    self.assertTrue(first["conversation_id"])
                    self.assertFalse(satellite.listening)
                    self.assertEqual(sessions, ["opened"])
                    if outcome == "device_stop":
                        await satellite.stop(True)
                    elif outcome == "different_id":
                        await satellite.start("other", 0, None, "wake")
                        queue_reply()
                        other = await asyncio.wait_for(endings.get(), 1)
                        self.assertEqual(other["continue_conversation"], "1")
                        self.assertNotEqual(first["conversation_id"], other["conversation_id"])
                        self.assertEqual(sessions, ["opened", "closed", "opened"])
                        await satellite.cancel()
                    else:
                        await satellite.start(first["conversation_id"], 0, None, "wake")
                        if outcome == "second_reply":
                            queue_reply()
                        await asyncio.wait_for(satellite.task, 3)
                        self.assertEqual(endings.get_nowait(), {"continue_conversation": "0", "conversation_id": ""})
                        self.assertFalse(any(entry.args[0].name == "VOICE_ASSISTANT_ERROR" for entry in device.send_voice_assistant_event.call_args_list))
                    self.assertEqual(sessions.count("opened"), sessions.count("closed"))
                    self.assertFalse(satellite.listening)

    async def test_wake_to_home_tool_to_flac(self):
        calls, microphone, outputs, sessions, auth = [], [], [], [], []
        pcm = b"\x01\x00\x02\x00"
        tool = {"name": "LampState", "description": "Read test lamp", "inputSchema": {"type": "object"}}

        async def mcp(request):
            auth.append(request.headers.get("Authorization"))
            message = await request.json()
            method = message["method"]
            if method == "notifications/initialized":
                return web.Response(status=202)
            if method == "initialize":
                result = {"protocolVersion": message["params"]["protocolVersion"], "capabilities": {"tools": {}},
                          "serverInfo": {"name": "mock-home", "version": "1"}}
            elif method == "tools/list":
                result = {"tools": [tool, dict(tool, name="NotAllowed")]}
            elif method == "tools/call":
                calls.append(message["params"])
                result = {"content": [{"type": "text", "text": "off"}], "isError": False}
            else:
                raise AssertionError(method)
            return web.json_response({"jsonrpc": "2.0", "id": message["id"], "result": result})

        async def realtime(request):
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            sessions.append((request.query.get("model"), request.headers.get("Authorization"), await socket.receive_json()))
            await socket.send_json({"type": "session.updated"})
            microphone.append(await socket.receive_json())
            await socket.send_json({"type": "input_audio_buffer.speech_stopped"})
            call = {"call_id": "call-1", "name": "LampState", "arguments": "{}"}
            await socket.send_json({"type": "response.function_call_arguments.done", **call})
            await socket.send_json({"type": "response.done", "response": {"status": "completed", "output": [dict(call, type="function_call")]}})
            outputs.extend([await socket.receive_json(), await socket.receive_json()])
            await socket.send_json({"type": "response.output_audio.delta", "delta": base64.b64encode(pcm).decode()})
            await socket.send_json({"type": "response.done", "response": {"status": "completed", "output": []}})
            await socket.close()
            return socket

        app = web.Application()
        playback = Playback("")
        app.router.add_post("/ha/mcp", mcp)
        app.router.add_get("/s2s", realtime)
        app.router.add_get("/reply/{key}.flac", playback.fetch)
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            playback.base_url = str(server.make_url("")).rstrip("/")
            config = Config.load({"HA_MCP_URL": str(server.make_url("/ha/mcp")), "HA_TOKEN": "test-ha",
                                  "S2S_REALTIME_URL": str(server.make_url("/s2s").with_scheme("ws")),
                                  "S2S_API_KEY": "test-s2s", "S2S_MODEL": "test", "HA_TOOL_ALLOWLIST": "LampState"})
            async with home_tools(config) as (tools, call_tool):
                device = Mock(spec=APIClient)
                satellite = Satellite(device, http, config, playback, tools, call_tool)
                self.assertEqual(await satellite.start("", 0, None, "wake"), 0)
                await satellite.audio(pcm, b"unused secondary mic")
                await asyncio.wait_for(satellite.task, 5)
            events = device.send_voice_assistant_event.call_args_list
            self.assertEqual(next(call.args[1]["continue_conversation"] for call in events if call.args[0].name == "VOICE_ASSISTANT_INTENT_END"), "0")
            self.assertEqual(events[-2].args[0].name, "VOICE_ASSISTANT_TTS_END")
            async with http.get(events[-2].args[1]["url"]) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.content_type, "audio/flac")
                with soundfile.SoundFile(io.BytesIO(await response.read())) as audio:
                    self.assertEqual((audio.format, audio.subtype, audio.samplerate, audio.channels), ("FLAC", "PCM_16", 48000, 1))
                    samples = bytes(audio.buffer_read(-1, dtype="int16"))
                    self.assertEqual((len(samples), samples[:2], samples[-2:]), (8, pcm[:2], pcm[-2:]))
        self.assertEqual(set(auth), {"Bearer test-ha"})
        model, bearer, update = sessions[0]
        self.assertEqual((model, bearer), ("test", "Bearer test-s2s"))
        self.assertEqual([item["name"] for item in update["session"]["tools"]], ["LampState"])
        self.assertEqual(base64.b64decode(microphone[0]["audio"]), pcm)
        self.assertEqual([call["name"] for call in calls], ["LampState"])
        self.assertEqual(outputs[0]["item"]["call_id"], "call-1")
        self.assertEqual(json.loads(outputs[0]["item"]["output"])["content"][0]["text"], "off")
        self.assertEqual(outputs[1], {"type": "response.create"})

    async def test_unadvertised_or_invalid_calls_fail_closed(self):
        executor = AsyncMock()
        for name, arguments in [("NotAllowed", "{}"), ("LampState", "null"), ("LampState", "{")]:
            output = await execute_call({"name": name, "arguments": arguments}, {"LampState": {}}, executor)
            self.assertTrue(json.loads(output)["isError"])
        executor.assert_not_awaited()

    async def test_cancelled_response_cannot_execute_pending_action(self):
        socket, executor = AsyncMock(), AsyncMock()
        socket.receive_json.side_effect = [
            {"type": "response.function_call_arguments.done", "name": "LightOn", "call_id": "x", "arguments": "{}"},
            {"type": "response.done", "response": {"status": "cancelled"}},
        ]
        with self.assertRaises(RuntimeError):
            await receive_reply(socket, {"LightOn": {}}, executor, lambda event: None, 16000)
        executor.assert_not_awaited()

    async def test_24khz_input_resampling_keeps_state(self):
        chunks, socket = asyncio.Queue(), AsyncMock()
        for chunk in (bytes(320), bytes(320), None):
            chunks.put_nowait(chunk)
        await send_microphone(socket, chunks, 24000)
        total = sum(len(base64.b64decode(call.args[0]["audio"])) for call in socket.send_json.call_args_list)
        self.assertIn(total, (958, 960))