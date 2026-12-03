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
import numpy as np
import soundfile
from aiohttp import web
from aiohttp.test_utils import TestServer
from aioesphomeapi import APIClient, MediaPlayerCommand, MediaPlayerEntityState, MediaPlayerInfo, MediaPlayerState

from bridge import Config, Playback, Satellite
from duplex import DuplexConversation
from echo import PlaybackEchoFilter
from realtime import execute_call, home_tools, receive_reply, send_microphone, session_update


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_configurable_spoken_reply_limit(self):
        base = {"HA_MCP_URL": "http://unused"}
        self.assertEqual(Config.load(base).max_reply_seconds, 180)
        for bad in ("", "0", "-1", "2.5", "three", "601"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "VOICE_MAX_REPLY_SECONDS"):
                Config.load({**base, "VOICE_MAX_REPLY_SECONDS": bad})
        for rate, seconds in ((16000, 180), (24000, 3)):
            cfg = Config.load({**base, "VOICE_MAX_REPLY_SECONDS": str(seconds)})
            pcm = bytes(rate * 2)
            delta = {"type": "response.output_audio.delta", "delta": base64.b64encode(pcm).decode()}
            extra = {"type": delta["type"], "delta": "AAA="}
            done = {"type": "response.done", "response": {"status": "completed"}}
            stream = Playback("http://unused").open_stream(rate, cfg.max_reply_seconds)
            try:
                socket = AsyncMock()
                socket.receive_json.side_effect = [delta] * seconds + [done]
                reply = await receive_reply(socket, {}, None, Mock(), rate, max_reply_seconds=cfg.max_reply_seconds,
                                            on_audio=stream.append)
                self.assertFalse(reply.end_conversation)
                self.assertEqual(stream.input_bytes, rate * 2 * seconds)
                with self.assertRaisesRegex(RuntimeError, f"exceeds {seconds} seconds"):
                    stream.append(b"\x00\x00")
                socket.receive_json.side_effect = [delta] * seconds + [extra, done]
                with self.assertRaisesRegex(RuntimeError, f"exceeds {seconds} seconds"):
                    await receive_reply(socket, {}, None, Mock(), rate, max_reply_seconds=cfg.max_reply_seconds)
            finally:
                stream.finish()

    def test_echo_startup_at_remote_speaker_delays(self):
        rate = 16000
        rng = np.random.default_rng(99)
        count = 3 * rate
        speaker = (np.convolve(rng.normal(size=count), np.ones(5) / 5, "same") * 6000).astype("<i2")
        user = np.convolve(rng.normal(size=count), np.ones(5) / 5, "same") * 3800
        user[:rate] = 0
        for delay in (1120, 4000, 7200, 9600):
            with self.subTest(delay_ms=delay // 16):
                leak = 0.55 * np.pad(speaker, (delay, 0))[:count] + 0.14 * np.pad(speaker, (delay + 60, 0))[:count]
                mic = (leak + user).astype("<i2")
                echo = PlaybackEchoFilter(rate)
                echo.render(speaker.tobytes())
                echo.started()
                clean = np.frombuffer(b"".join(echo.capture(mic[pos:pos + 320].tobytes()) for pos in range(0, count, 320)), dtype="<i2").astype(float)
                early = slice(delay + 160, delay + 3360)
                self.assertLess(np.mean(clean[early] ** 2), np.mean(leak[early] ** 2) * 0.025)
                overlap = slice(rate, rate + 4800)
                self.assertGreater(np.dot(user[overlap], clean[overlap]) / np.dot(user[overlap], user[overlap]), 0.5)
                self.assertGreater(np.corrcoef(user[overlap], clean[overlap])[0, 1], 0.65)

    async def test_echo_reference_starts_once_on_get_without_player_notification(self):
        for streaming in (True, False):
            with self.subTest(streaming=streaming):
                playback = Playback("")
                app = web.Application()
                app.router.add_get("/reply/{key}.flac", playback.fetch)
                cfg = Config.load({"HA_MCP_URL": "http://unused", "VOICE_BARGE_IN": "true", "VOICE_ECHO_SUPPRESSION": "true",
                                   "VOICE_STREAM_PLAYBACK": str(streaming)})
                sat = Satellite(Mock(), None, cfg, playback, {}, None)
                duplex = DuplexConversation(sat, MediaPlayerInfo(key=42))
                sat.duplex = duplex
                async with TestServer(app) as server, aiohttp.ClientSession() as http, asyncio.timeout(3):
                    playback.base_url = str(server.make_url("")).rstrip("/")
                    duplex.begin_reply(AsyncMock())
                    stream = duplex.output.stream
                    try:
                        duplex.output.audio(bytes(16000))
                        if not streaming:
                            stream.finish()
                            duplex.announce()
                        async with http.head(stream.url) as response:
                            self.assertEqual(response.status, 200)
                            self.assertFalse(duplex.echo.playing)
                        with patch.object(duplex.echo, "started", wraps=duplex.echo.started) as started:
                            async with http.get(stream.url) as response:
                                self.assertEqual(response.status, 200)
                                self.assertTrue(duplex.echo.playing)
                                self.assertIsNone(duplex.played_from)
                                sat.media_state(MediaPlayerEntityState(key=42, state=MediaPlayerState.ANNOUNCING))
                                started.assert_called_once()
                                duplex.flush()
                    finally:
                        duplex.flush()
                        await duplex.drop_reply()

    def test_echo_filter_reduces_delayed_playback_without_muting_double_talk(self):
        rate = 16000
        rng = np.random.default_rng(42)
        clock = np.arange(8 * rate) / rate
        speaker = np.convolve(rng.normal(size=len(clock)), np.ones(6) / 6, "same") * 6500 * (0.65 + 0.35 * np.sin(5 * np.pi * clock))
        user = np.convolve(rng.normal(size=len(clock)), np.ones(9) / 9, "same") * 7500
        user[:5 * rate] = 0
        leak = 0.6 * np.pad(speaker, (960, 0))[:len(clock)] + 0.16 * np.pad(speaker, (1050, 0))[:len(clock)]
        mic = (leak + user).astype("<i2").tobytes()
        echo = PlaybackEchoFilter(rate)
        echo.render(speaker.astype("<i2").tobytes())
        self.assertEqual(echo.capture(mic[:38]), mic[:38])
        echo.started()
        result = b"".join(echo.capture(mic[start:start + 512]) for start in range(0, len(mic), 512))
        self.assertEqual(len(result), len(mic))
        self.assertFalse(echo.failed)
        clean = np.frombuffer(result, dtype="<i2").astype(float)
        alone = slice(3 * rate, 5 * rate)
        self.assertLess(np.mean(clean[alone] ** 2), 0.16 * np.mean(leak[alone] ** 2))
        both = clean[6 * rate:6 * rate + 8000]
        candidates = user[6 * rate - 1600:6 * rate + 8000]
        offset = int(np.argmax(np.correlate(candidates, both, "valid")))
        aligned = candidates[offset:offset + len(both)]
        self.assertGreater(np.corrcoef(aligned, both)[0, 1], 0.55)
        self.assertGreater(np.dot(both, aligned) / np.dot(aligned, aligned), 0.2)

    def test_echo_reference_resampling_and_buffer_reset(self):
        echo = PlaybackEchoFilter(24000)
        echo.render(bytes(24000))
        self.assertEqual(sum(map(len, echo.reference)), 16000)
        echo.started()
        self.assertEqual(len(echo.capture(bytes(510))), 320)
        echo.stopped()
        self.assertFalse(echo.reference)
        self.assertIsNone(echo.resampler)
        self.assertEqual(len(echo.capture(bytes(16000))), 16190)
        self.assertEqual(echo.capture(b"\x02\x00"), b"\x02\x00")
        self.assertFalse(Config.load({"HA_MCP_URL": "http://unused"}).echo_suppression)
        with self.assertRaisesRegex(ValueError, "VOICE_ECHO_SUPPRESSION"):
            Config.load({"HA_MCP_URL": "http://unused", "VOICE_ECHO_SUPPRESSION": "maybe"})

    def test_barge_in_requires_explicit_opt_in(self):
        for value in (None, "false", "TRUE"):
            env = {"HA_MCP_URL": "http://unused"}
            if value is not None:
                env["VOICE_BARGE_IN"] = value
            config = Config.load(env)
            self.assertEqual(config.barge_in, value == "TRUE")
            self.assertEqual(session_update(config, {})["session"]["audio"]["input"]["turn_detection"]["interrupt_response"], config.barge_in)
        with self.assertRaisesRegex(ValueError, "VOICE_BARGE_IN"):
            Config.load({"HA_MCP_URL": "http://unused", "VOICE_BARGE_IN": "maybe"})

    async def test_barge_in_flushes_and_answers_replacement_turn(self):
        for order in ("cancel-first", "speech-first", "already-generated"):
            with self.subTest(order=order):
                socket, device, executor = AsyncMock(), Mock(spec=APIClient), AsyncMock()
                inbound, outbound, commands = asyncio.Queue(), asyncio.Queue(), asyncio.Queue()
                socket.receive_json = inbound.get
                socket.send_json = outbound.put
                device.media_player_command.side_effect = lambda key, **fields: commands.put_nowait((key, fields))
                config = Config.load({"HA_MCP_URL": "http://unused", "VOICE_BARGE_IN": "true",
                                      "VOICE_STREAM_PLAYBACK": str(order != "already-generated")})
                sat = Satellite(device, None, config, Playback("http://unused"), {}, executor)
                sat.player = MediaPlayerInfo(key=51)
                pcm = base64.b64encode(bytes(16000)).decode()

                @asynccontextmanager
                async def session(*args):
                    yield socket

                def send(kind, **fields):
                    inbound.put_nowait({"type": kind, **fields})

                def answer(response_id):
                    send("response.created", response={"id": response_id})
                    send("response.output_audio.delta", response_id=response_id, item_id="item-" + response_id, delta=pcm)

                def played(state):
                    sat.media_state(MediaPlayerEntityState(key=51, state=state))

                cancel = {"id": "first", "status": "cancelled", "status_details": {"reason": "turn_detected"}}
                with patch("bridge.speech_session", session), self.assertNoLogs(level="WARNING"):
                    async with asyncio.timeout(4):
                        await sat.start("", 0, None, "wake")
                        try:
                            send("input_audio_buffer.speech_started", item_id="user-1")
                            send("input_audio_buffer.speech_stopped")
                            answer("first")
                            if order == "already-generated":
                                send("response.done", response={"id": "first", "status": "completed"})
                            key, first = await commands.get()
                            self.assertEqual(key, 51)
                            self.assertTrue(first["announcement"])
                            stream = sat.duplex.output.stream
                            self.assertEqual(stream.done, order == "already-generated")
                            played(MediaPlayerState.ANNOUNCING)
                            await sat.audio(b"\x02\x00")
                            self.assertEqual(await outbound.get(), {"type": "input_audio_buffer.append", "audio": "AgA="})
                            if order == "cancel-first":
                                send("response.done", response=cancel)
                            send("input_audio_buffer.speech_started", item_id="user-2")
                            self.assertEqual(await commands.get(), (51, {"device_id": 0, "announcement": True,
                                                                        "command": MediaPlayerCommand.STOP}))
                            self.assertTrue(stream.aborted)
                            if order == "speech-first":
                                send("response.done", response=cancel)
                            cut = await outbound.get()
                            self.assertEqual((cut["type"], cut["item_id"]), ("conversation.item.truncate", "item-first"))
                            self.assertTrue(0 <= cut["audio_end_ms"] <= 500)
                            send("response.output_audio.delta", response_id="first", delta=pcm)
                            send("response.function_call_arguments.done", response_id="first", call_id="stale", name="LampOn", arguments="{}")
                            answer("replacement")
                            send("response.done", response={"id": "replacement", "status": "completed"})
                            _, replacement = await commands.get()
                            self.assertNotEqual(first["media_url"], replacement["media_url"])
                            played(MediaPlayerState.ANNOUNCING)
                            played(MediaPlayerState.IDLE)
                            await sat.task
                            self.assertFalse(sat.listening)
                            self.assertTrue(commands.empty())
                            executor.assert_not_awaited()
                        finally:
                            await sat.cancel()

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