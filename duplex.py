import asyncio
import json
import logging
from contextlib import suppress

from aioesphomeapi import MediaPlayerCommand, MediaPlayerEntityState, MediaPlayerState

from echo import PlaybackEchoFilter
from realtime import TurnError, event_codes, receive_reply, send_microphone


class OutputRound:
    """Feed the existing reply/tool handler while the socket reader watches for interruptions."""

    def __init__(self, socket, stream, announce, streaming, echo):
        self.socket = socket
        self.stream = stream
        self.announce = announce
        self.streaming = streaming
        self.echo = echo
        self.events = asyncio.Queue(maxsize=256)
        self.item = None
        self.spans = {}
        self.owed = set()
        self.response_ids = set()

    async def receive_json(self):
        event = await self.events.get()
        if event['type'] == 'response.output_audio.delta':
            self.item = (event.get('response_id'), event.get('item_id'), event.get('content_index', 0))
        return event

    async def send_json(self, event):
        await self.socket.send_json(event)
        if event['type'] == 'conversation.item.create':
            self.owed.discard(event['item']['call_id'])

    def audio(self, pcm):
        offset = self.stream.input_bytes
        self.stream.append(pcm)
        if self.echo:
            self.echo.render(pcm)
        if self.item and self.item[1]:
            first, _ = self.spans.get(self.item, (offset, offset))
            self.spans[self.item] = (first, self.stream.input_bytes)
        if self.streaming and self.stream.length > len(self.stream.header):
            self.announce()


class DuplexConversation:
    def __init__(self, satellite, player):
        self.sat = satellite
        self.player = player
        self.echo = PlaybackEchoFilter(satellite.config.rate) if satellite.config.echo_suppression else None
        self.output = None
        self.reply_task = None
        self.played_from = None
        self.reference_source = None
        self.played = None
        self.active_ids = set()
        self.retired_ids = set()
        self.pending_cuts = {}
        self.require_created = False
        self.speech_id = None
        self.closing = False
        self.completed = 0

    def media_state(self, state):
        if (not isinstance(state, MediaPlayerEntityState) or state.key != self.player.key
                or state.device_id != self.player.device_id or not self.output or not self.output.stream.announced):
            return
        if state.state == MediaPlayerState.ANNOUNCING:
            if self.played_from is None:
                self.played_from = asyncio.get_running_loop().time()
                self.start_reference("player")
        elif self.played_from is not None and not self.played.done():
            if self.echo:
                self.echo.stopped()
            self.played.set_result(None)

    def start_reference(self, source):
        if self.echo and self.reference_source is None:
            self.reference_source = source
            self.output.stream.on_first_get = None
            self.echo.started()
            logging.info("Echo reference started (%s, source=%s)", self.sat.turn_label, source)

    def announce(self):
        stream = self.output.stream
        if not stream.announced:
            self.sat.device.media_player_command(self.player.key, device_id=self.player.device_id,
                                                 announcement=True, media_url=stream.url)
            stream.announced = True

    def flush(self):
        if self.echo:
            self.echo.stopped()
        if self.output:
            stream = self.output.stream
            stream.on_first_get = None
            stream.abort()
            if stream.announced and not self.played.done():
                self.sat.device.media_player_command(self.player.key, device_id=self.player.device_id,
                                                     announcement=True, command=MediaPlayerCommand.STOP)

    async def drop_reply(self):
        if self.reply_task:
            self.reply_task.cancel()
            await asyncio.gather(self.reply_task, return_exceptions=True)
            self.reply_task = None

    async def interrupt(self, socket):
        if not self.output:
            return
        output = self.output
        elapsed = asyncio.get_running_loop().time() - self.played_from if self.played_from is not None else 0
        heard = int(elapsed * self.sat.config.rate * 2)
        self.flush()
        await self.drop_reply()
        self.retired_ids.update(output.response_ids)
        for (response_id, item_id, index), (first, last) in output.spans.items():
            if heard < last:
                cut = {"type": "conversation.item.truncate", "item_id": item_id, "content_index": index,
                       "audio_end_ms": max(0, heard - first) * 1000 // (2 * self.sat.config.rate)}
                if response_id in self.active_ids:
                    self.pending_cuts.setdefault(response_id, []).append(cut)
                else:
                    await socket.send_json(cut)
        await self.abandon_tools(socket, output.owed)
        self.active_ids.clear()
        self.output = None
        self.require_created = True
        self.closing = False
        self.sat.partial_text.clear()
        logging.info("Barge-in: flushed reply (%s, echo_start=%s, player_announced=%s, matched_frames=%d/%d)",
                 self.sat.turn_label, self.reference_source or "none", self.played_from is not None,
                 self.echo.matches if self.echo else 0, self.echo.frames if self.echo else 0)

    @staticmethod
    async def abandon_tools(socket, call_ids):
        for call_id in call_ids:
            await socket.send_json({"type": "conversation.item.create", "item": {"type": "function_call_output",
                                   "call_id": call_id, "output": json.dumps({"isError": True, "message": "Interrupted; outcome unknown. Do not retry automatically."})}})

    def begin_reply(self, socket):
        self.played = asyncio.get_running_loop().create_future()
        self.played_from = None
        self.reference_source = None
        self.output = OutputRound(socket, self.sat.playback.open_stream(self.sat.config.rate, self.sat.config.max_reply_seconds), self.announce,
                                  self.sat.config.stream_playback, self.echo)
        if self.echo:
            self.output.stream.on_first_get = lambda: self.start_reference("http-get")
        self.reply_task = asyncio.create_task(receive_reply(self.output, self.sat.tools, self.sat.call_tool,
                                                           lambda event: None, self.sat.config.rate,
                                                           signoff_enabled=self.sat.config.signoff_enabled,
                                                           max_reply_seconds=self.sat.config.max_reply_seconds,
                                                           on_audio=self.output.audio))

    async def dispatch(self, socket, event):
        kind = event["type"]
        response = event.get("response") or {}
        response_id = event.get("response_id") or response.get("id")
        if kind == "response.done":
            self.active_ids.discard(response_id)
            for cut in self.pending_cuts.pop(response_id, []):
                await socket.send_json(cut)
            calls = {item['call_id'] for item in response.get('output', []) if item.get('type') == 'function_call'
                     and item.get('status', 'completed') == 'completed'}
            if response_id in self.retired_ids:
                await self.abandon_tools(socket, calls)
                return
            if self.output:
                self.output.owed.update(calls)
            if response.get('status') == 'cancelled' and (response.get('status_details') or {}).get('reason') == 'turn_detected':
                if response_id:
                    self.retired_ids.add(response_id)
                await self.interrupt(socket)
                self.require_created = True
                return
        if response_id and response_id in self.retired_ids:
            return
        if kind == "input_audio_buffer.speech_started":
            if self.speech_id and event.get("item_id") == self.speech_id:
                return
            await self.interrupt(socket)
            if self.speech_id is not None:
                self.sat.turn_number += 1
                self.sat.partial_text.clear()
            self.speech_id = event.get("item_id") or "unknown"
            self.deadline = asyncio.get_running_loop().time() + self.sat.config.turn_timeout_seconds
            self.sat.emit("STT_VAD_START")
            return
        if self.sat.config.log_transcripts:
            self.sat.trace_text(event)
        if kind == "error":
            raise TurnError("Realtime error: " + event_codes(code=event["error"].get("code")))
        if not kind.startswith("response."):
            return
        if kind == "response.created":
            self.require_created = False
        elif self.require_created:
            return
        if not self.output:
            self.begin_reply(socket)
        if response_id:
            self.output.response_ids.add(response_id)
        if response_id and kind != "response.done":
            self.active_ids.add(response_id)
        self.output.events.put_nowait(event)

    async def run(self, socket):
        loop = asyncio.get_running_loop()
        self.deadline = loop.time() + self.sat.config.turn_timeout_seconds
        limit = loop.time() + 600
        pump = asyncio.create_task(send_microphone(socket, self.sat.chunks, self.sat.config.rate))
        reader = asyncio.create_task(socket.receive_json())
        try:
            while True:
                watching = {reader, pump}
                if self.reply_task:
                    watching.add(self.reply_task)
                elif self.output:
                    watching.add(self.played)
                done, _ = await asyncio.wait(watching, timeout=max(0, min(limit, self.deadline) - loop.time()),
                                             return_when=asyncio.FIRST_COMPLETED)
                if not done or loop.time() >= limit:
                    return
                if pump in done:
                    pump.result()
                    return
                if reader in done:
                    await self.dispatch(socket, reader.result())
                    reader = asyncio.create_task(socket.receive_json())
                if self.reply_task in done:
                    result = self.reply_task.result()
                    self.reply_task = None
                    self.output.stream.finish()
                    self.announce()
                    self.closing = result.end_conversation
                    self.deadline = loop.time() + self.output.stream.input_bytes / (2 * self.sat.config.rate) + 15
                if self.output and self.reply_task is None and self.played.done():
                    self.completed += 1
                    self.output = None
                    if self.closing or self.completed >= self.sat.config.max_turns:
                        return
                    self.deadline = loop.time() + self.sat.config.followup_seconds
        finally:
            reader.cancel()
            pump.cancel()
            with suppress(Exception):
                self.flush()
            await self.drop_reply()
            await asyncio.gather(reader, pump, return_exceptions=True)