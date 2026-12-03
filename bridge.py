import argparse
import asyncio
import audioop
import io
import logging
import os
import secrets
import traceback
from contextlib import suppress
from pathlib import Path

import aiohttp
import soundfile
from aiohttp import web
from aioesphomeapi import APIClient, MediaPlayerInfo, VoiceAssistantEventType
from dotenv import load_dotenv

from config import DEFAULT_MAX_REPLY_SECONDS, Config, endpoint
from duplex import DuplexConversation
from realtime import TurnError, home_tools, receive_reply, send_microphone, speech_session


class LiveFlac:
    def __init__(self, rate, url, max_reply_seconds):
        self.rate = rate
        self.url = url
        self.max_reply_seconds = max_reply_seconds
        self.state = None
        self.buffer = io.BytesIO()
        self.encoder = soundfile.SoundFile(self.buffer, mode="w", samplerate=48000, channels=1, format="FLAC", subtype="PCM_16")
        self.header = b""
        self.length = 0
        self.input_bytes = 0
        self.done = False
        self.aborted = False
        self.announced = False
        self.on_first_get = None
        self.changed = asyncio.Event()

    def append(self, pcm):
        if self.input_bytes + len(pcm) > self.rate * 2 * self.max_reply_seconds:
            raise TurnError(f"Spoken turn exceeds {self.max_reply_seconds} seconds")
        self.input_bytes += len(pcm)
        samples, self.state = audioop.ratecv(pcm, 2, 1, self.rate, 48000, self.state)
        if not self.header:
            self.encoder.buffer_write(samples[:2], dtype="int16")
            self.header = self.buffer.getvalue()
            samples = samples[2:]
        self.encoder.buffer_write(samples, dtype="int16")
        self._publish_frames()

    def _publish_frames(self):
        with self.buffer.getbuffer() as view:
            if len(view) <= self.length:
                return
            self.length = len(view)
        self.changed.set()

    def read(self, offset):
        with self.buffer.getbuffer() as view:
            prefix = self.header[offset:]
            return prefix + bytes(view[offset + len(prefix):min(offset + 65536, self.length)])

    def finish(self):
        if not self.done:
            self.encoder.close()
            self._publish_frames()
            self.done = True
            self.changed.set()

    def abort(self):
        self.aborted = True
        self.finish()


class Playback:
    def __init__(self, base_url):
        self.base_url = base_url.rstrip("/")
        self.files = {}

    def _reserve(self, ttl=120):
        key = secrets.token_urlsafe(24)
        if len(self.files) >= 4:
            del self.files[next(iter(self.files))]
        asyncio.get_running_loop().call_later(ttl, self.files.pop, key, None)
        return key, f"{self.base_url}/reply/{key}.flac"

    def open_stream(self, rate, max_reply_seconds=DEFAULT_MAX_REPLY_SECONDS):
        key, url = self._reserve(ttl=max_reply_seconds + 120)
        stream = LiveFlac(rate, url, max_reply_seconds)
        self.files[key] = stream
        return stream

    @staticmethod
    def encode(pcm, rate):
        samples, _ = audioop.ratecv(pcm, 2, 1, rate, 48000, None)
        buffer = io.BytesIO()
        with soundfile.SoundFile(buffer, mode="w", samplerate=48000, channels=1, format="FLAC", subtype="PCM_16") as audio:
            audio.buffer_write(samples, dtype="int16")
        return buffer.getvalue()

    async def publish(self, pcm, rate):
        encoded = await asyncio.to_thread(self.encode, pcm, rate)
        key, url = self._reserve()
        self.files[key] = encoded
        return url

    async def fetch(self, request):
        data = self.files.get(request.match_info["key"])
        if data is None:
            raise web.HTTPNotFound()
        if isinstance(data, LiveFlac):
            if data.aborted:
                raise web.HTTPGone()
            if request.method == "GET" and data.on_first_get is not None:
                callback, data.on_first_get = data.on_first_get, None
                callback()
            if not data.done:
                logging.info("Playback %s from %s: serving live FLAC", request.method, request.remote)
                response = web.StreamResponse(headers={"Content-Type": "audio/flac", "Cache-Control": "no-store"})
                response.enable_chunked_encoding()
                await response.prepare(request)
                offset = 0
                if request.method != "HEAD":
                    while not data.aborted:
                        if offset < data.length:
                            chunk = data.read(offset)
                            await response.write(chunk)
                            offset += len(chunk)
                        elif data.done:
                            break
                        else:
                            data.changed.clear()
                            await data.changed.wait()
                await response.write_eof()
                return response
            data = data.buffer.getvalue()
        logging.info("Playback %s from %s: serving %d FLAC bytes", request.method, request.remote, len(data))
        return web.Response(body=data, content_type="audio/flac", headers={"Cache-Control": "no-store"})


class Satellite:
    def __init__(self, device, http, config, playback, tools, call_tool):
        self.device, self.http, self.config = device, http, config
        self.playback, self.tools, self.call_tool = playback, tools, call_tool
        self.task = None
        self.chunks = None
        self.listening = False
        self.caption = ""
        self.conversation_id = ""
        self.turn_number = 0
        self.partial_text = {}
        self.next_start = None
        self.turn_open = False
        self.live = None
        self.player = None
        self.duplex = None

    def media_state(self, state):
        if self.duplex:
            self.duplex.media_state(state)

    def emit(self, name, data=None):
        self.device.send_voice_assistant_event(VoiceAssistantEventType[f"VOICE_ASSISTANT_{name}"], data)

    async def start(self, conversation_id, flags, audio_settings, wake_word_phrase):
        continuing = self.next_start is not None and not self.next_start.done() and conversation_id == self.conversation_id
        if not continuing and self.task and not self.task.done():
            if self.next_start is None:
                return None
            await self.cancel()
        self.chunks = asyncio.Queue(maxsize=256)
        self.listening = True
        self.turn_open = True
        self.caption = ""
        self.partial_text.clear()
        self.turn_number = self.turn_number + 1 if continuing else 1
        self.live = (self.playback.open_stream(self.config.rate, self.config.max_reply_seconds)
                 if self.config.stream_playback and not self.config.barge_in else None)
        self.emit("RUN_START", {"url": self.live.url} if self.live else None)
        self.emit("STT_START")
        if continuing:
            self.next_start.set_result(None)
            self.next_start = None
        else:
            self.conversation_id = secrets.token_hex(16)
            self.task = asyncio.create_task(self.conversation())
        return 0

    async def audio(self, data, data2=None):
        if self.listening and data:
            if self.duplex and self.duplex.echo:
                data = self.duplex.echo.capture(data)
                if not data:
                    return
            try:
                self.chunks.put_nowait(data)
            except asyncio.QueueFull:
                logging.warning("Audio input overrun; dropping the turn")
                await self.cancel()

    async def stop(self, abort):
        if abort or self.config.barge_in:
            await self.cancel()
        elif self.listening:
            self.listening = False
            if self.chunks.full():
                await self.cancel()
            else:
                self.chunks.put_nowait(bytes(16000 * 2))

    async def cancel(self):
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        if self.live is not None:
            self.live.abort()
            self.live = None
        if self.turn_open:
            self.end_turn()
        self.listening = False

    @property
    def turn_label(self):
        return f"conversation={self.conversation_id[:8]} turn={self.turn_number}"

    def trace_text(self, event):
        stream, _, suffix = event["type"].rpartition(".")
        if stream == "conversation.item.input_audio_transcription":
            role = "User"
        elif stream in ("response.output_audio_transcript", "response.output_text"):
            role = "Assistant"
        else:
            return
        key = (role, stream, event.get("item_id"), event.get("content_index"))
        if suffix == "delta":
            self.partial_text[key] = (self.partial_text.get(key, "") + (event.get("delta") or ""))[:8192]
        elif suffix in ("completed", "done"):
            partial = self.partial_text.pop(key, "")
            text = event.get("text" if stream == "response.output_text" else "transcript", partial)
            if text:
                logging.info("%s %s transcript: %r", self.turn_label, role, text)

    def event(self, event):
        kind = event["type"]
        if self.config.log_transcripts:
            self.trace_text(event)
        if kind == "input_audio_buffer.speech_started":
            self.emit("STT_VAD_START")
        elif kind == "input_audio_buffer.speech_stopped":
            self.listening = False
            self.emit("STT_VAD_END")
        elif kind == "conversation.item.input_audio_transcription.completed" and event.get("transcript"):
            self.emit("STT_END", {"text": event["transcript"]})
            self.emit("INTENT_START")
        elif kind == "response.output_audio_transcript.done":
            self.caption = event.get("transcript", "")

    def end_turn(self):
        if self.turn_open:
            self.listening = False
            self.chunks = None
            self.turn_open = False
            self.emit("RUN_END")

    def stream_audio(self, pcm):
        self.live.append(pcm)
        if self.live.length > len(self.live.header) and not self.live.announced:
            self.live.announced = True
            self.listening = False
            self.emit("INTENT_PROGRESS", {"tts_start_streaming": "1"})
            logging.info("Live reply ready for device playback (%s)", self.turn_label)

    async def conversation(self):
        try:
            async with speech_session(self.http, self.config, self.tools) as socket:
                if self.config.barge_in:
                    self.duplex = DuplexConversation(self, self.player)
                    await self.duplex.run(socket)
                    return
                for turn_index in range(self.config.max_turns):
                    async with asyncio.timeout(self.config.turn_timeout_seconds):
                        deadline = asyncio.timeout(self.config.followup_seconds if turn_index else None)

                        def on_event(event):
                            if event["type"] == "input_audio_buffer.speech_started":
                                deadline.reschedule(None)
                            self.event(event)

                        try:
                            async with deadline, asyncio.TaskGroup() as tasks:
                                pump = tasks.create_task(send_microphone(socket, self.chunks, self.config.rate))
                                reply = await receive_reply(socket, self.tools, self.call_tool, on_event, self.config.rate,
                                                            signoff_enabled=self.config.signoff_enabled,
                                                            max_reply_seconds=self.config.max_reply_seconds,
                                                            on_audio=self.stream_audio if self.live else None)
                                pump.cancel()
                        except TimeoutError:
                            if not deadline.expired():
                                raise
                            logging.info("Follow-up ended without speech")
                            return
                        url = self.live.url if self.live else await self.playback.publish(reply.audio, self.config.rate)
                        pcm_bytes = self.live.input_bytes if self.live else len(reply.audio)
                    more = not reply.end_conversation and turn_index + 1 < self.config.max_turns
                    next_start = asyncio.get_running_loop().create_future() if more else None
                    self.next_start = next_start
                    self.emit("INTENT_END", {"continue_conversation": "1" if more else "0",
                                             "conversation_id": self.conversation_id if more else ""})
                    self.emit("TTS_START", {"text": self.caption or "Home Assistant reply"})
                    self.emit("TTS_END", {"url": url})
                    if self.live:
                        self.live.finish()
                        self.live = None
                    self.end_turn()
                    logging.info("Reply ready for device playback (%s)", self.turn_label)
                    if reply.end_conversation:
                        logging.info("Conversation ended by sign-off")
                        return
                    if next_start is not None:
                        try:
                            await asyncio.wait_for(next_start, pcm_bytes / (2 * self.config.rate) + 20)
                        except TimeoutError:
                            logging.info("No follow-up from device after playback; releasing session")
                            return
        except Exception as exc:
            for (role, *_), partial in self.partial_text.items():
                if partial:
                    logging.info("%s %s transcript (partial): %r", self.turn_label, role, partial)
            logging.warning("Voice turn failed (%s): %s", self.turn_label, failure_reason(exc))
            with suppress(Exception):
                self.emit("ERROR", {"code": "bridge-error", "message": "Voice request failed"})
        finally:
            self.duplex = None
            self.partial_text.clear()
            self.next_start = None
            self.conversation_id = ""
            if self.live:
                self.live.abort()
                self.live = None
            with suppress(Exception):
                if self.turn_open:
                    self.emit("INTENT_END", {"continue_conversation": "0", "conversation_id": ""})
                self.end_turn()


def failure_reason(exc):
    if isinstance(exc, BaseExceptionGroup):
        return ", ".join(failure_reason(cause) for cause in exc.exceptions)
    if isinstance(exc, TurnError):
        return str(exc)
    status = getattr(exc, "status", None) or getattr(getattr(exc, "response", None), "status_code", None)
    reason = f"{type(exc).__name__} HTTP {status}" if status else type(exc).__name__
    frames = traceback.extract_tb(exc.__traceback__, limit=-1)
    if frames:
        frame = frames[0]
        reason += f" at {Path(frame.filename).name}:{frame.lineno} in {frame.name}"
    return reason


async def connect_device(host, key, http, config, playback, tools, call_tool):
    device = APIClient(host, 6053, "", noise_psk=key, client_info="DGX Voice PE bridge")
    disconnected = asyncio.Event()

    async def on_disconnect(expected):
        disconnected.set()

    satellite = Satellite(device, http, config, playback, tools, call_tool)
    unsubscribe = None
    try:
        await device.connect(on_stop=on_disconnect, login=True)
        if config.barge_in:
            entities, _ = await device.list_entities_services()
            players = [entity for entity in entities if isinstance(entity, MediaPlayerInfo)]
            satellite.player = next((player for player in players if player.name == "Media Player"),
                                    players[0] if len(players) == 1 else None)
            if satellite.player is None:
                raise TurnError("Barge-in requires the Voice PE's announcement media player")
            device.subscribe_states(satellite.media_state)
            if config.echo_suppression:
                logging.info("Barge-in playback-reference echo suppression enabled (WebRTC AEC3)")
        unsubscribe = device.subscribe_voice_assistant(handle_start=satellite.start, handle_stop=satellite.stop,
                                                       handle_audio=satellite.audio)
        logging.info("Subscribed to Voice PE; waiting for the wake word or button")
        await disconnected.wait()
    finally:
        await satellite.cancel()
        if unsubscribe:
            unsubscribe()
        await device.disconnect()


async def main(check):
    config = Config.load()
    async with aiohttp.ClientSession() as http:
        if check:
            async with home_tools(config) as (tools, _):
                async with speech_session(http, config, tools):
                    print("Realtime session accepted. Available HA tools (none executed):", ", ".join(sorted(tools)))
            return
        host, key = os.getenv("VOICE_PE_HOST"), os.getenv("VOICE_PE_NOISE_PSK")
        if not host or not key:
            raise ValueError("Set VOICE_PE_HOST and VOICE_PE_NOISE_PSK")
        base = endpoint(os.environ, "PLAYBACK_BASE_URL", ("http", "https"))
        playback = Playback(base)
        app = web.Application()
        app.router.add_get("/reply/{key}.flac", playback.fetch)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, os.getenv("PLAYBACK_BIND", "127.0.0.1"), int(os.getenv("PLAYBACK_PORT", "8782"))).start()
            while True:
                try:
                    async with home_tools(config) as (tools, call_tool):
                        await connect_device(host, key, http, config, playback, tools, call_tool)
                except Exception as exc:
                    logging.warning("Bridge disconnected or unavailable (%s); retrying in 5s", failure_reason(exc))
                await asyncio.sleep(5)
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock ESPHome Voice PE to Realtime audio and Home Assistant MCP")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).with_name(".env"))
    parser.add_argument("--check", action="store_true", help="discover MCP tools and negotiate Realtime without executing tools or connecting to the puck")
    args = parser.parse_args()
    load_dotenv(args.env_file, interpolate=False)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        asyncio.run(main(args.check))
    except KeyboardInterrupt:
        pass
    except ValueError as exc:
        parser.exit(2, f"Configuration error: {exc}\n")
    except Exception as exc:
        parser.exit(1, f"Bridge failed: {failure_reason(exc)}. Check endpoint, credentials and connectivity.\n")