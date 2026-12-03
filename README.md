# Home Assistant Voice PE Realtime Speech MCP Bridge

Connect a stock Home Assistant Voice Preview Edition to your own speech-to-speech pipeline. The bridge streams microphone audio and spoken replies over the OpenAI Realtime protocol. When the model needs to check or control a device, the bridge calls Home Assistant's Model Context Protocol (MCP) server and returns the result to the model. No custom firmware, custom Home Assistant component, or cloud account is needed when your speech server runs locally. Tested with Linux Docker on an ARM64 DGX.

## How it works

The puck handles the wake word, microphone, and speaker. The speech pipeline transcribes, reasons, and synthesizes the reply. The bridge connects them and calls Home Assistant on the model's behalf when a request needs device data or an action.

```mermaid
sequenceDiagram
   participant Puck as Voice PE
   participant Bridge as Voice bridge
   participant Speech as Realtime speech pipeline
   participant HA as Home Assistant MCP server

   Bridge->>HA: Discover available tools (MCP over HTTP)
   Bridge->>Puck: Subscribe to voice events (encrypted ESPHome API)
   Note over Puck: Wake word, then "Is the kitchen lamp on?"
   Puck->>Bridge: Stream microphone audio
   Bridge->>Speech: Open Realtime WebSocket, advertise tools, forward audio

   opt The model needs Home Assistant
      Speech->>Bridge: Request a tool call to check the lamp
      Bridge->>HA: Call the tool
      HA-->>Bridge: Lamp state
      Bridge-->>Speech: Return the tool result
   end

   Speech-->>Bridge: Stream synthesized reply audio (PCM)
   Bridge->>Puck: Start playback from this turn's URL
   Puck->>Bridge: Fetch the reply (HTTP GET)
   Bridge-->>Puck: Stream FLAC as more audio arrives
```

Home Assistant is on the tool-call path, not the audio path. The puck must be able to reach the bridge's playback URL, but it never needs direct access to the speech server.

## Configure

1. In Home Assistant enable the [MCP server](https://www.home-assistant.io/integrations/mcp_server/). Copy the **Device control** URL (`/api/mcp/assist` on current HA). On older versions offering only `/api/mcp`, configure it to expose only Assist/device-control tools. Expose one lamp to Assist for the first test. Use a non-admin account and a long-lived access token from its profile. Do not use an unrestricted administrative MCP endpoint.
2. Have the puck's ESPHome hostname/IP and API encryption key (Noise PSK) ready. Enter secrets locally, not in chat. To run the bridge, temporarily disable **only this puck's ESPHome integration entry** in HA: the stock puck accepts one voice subscriber. No unpairing or reflashing is needed. Leave the HA MCP integration enabled. `--check` does not require disabling the device.
3. Keep your existing `.env` if the bridge is already configured. For a fresh setup only, create it and edit the values:

   ```sh
   git clone https://github.com/nour-fayad/voice-pe-realtime-speech-mcp-bridge.git
   cd voice-pe-realtime-speech-mcp-bridge
   install -m 600 .env.example .env
   ```

   - `HA_MCP_URL`, `HA_TOKEN`: Streamable HTTP MCP endpoint and bearer credential. The token stays on the bridge. Use HTTPS when the network is not trusted.
   - `S2S_REALTIME_URL`: full `ws://` or `wss://` endpoint. The default assumes an inference server listening on the Docker host. `S2S_API_KEY` adds a separate Bearer header. `S2S_MODEL` optionally sets the `model` query parameter.
   - `S2S_PCM_RATE`: `16000` uses your local server's implicit native PCM format. Use `24000` for servers implementing the OpenAI GA 24 kHz PCM format. This setting controls the Realtime connection; the bridge encodes device announcements as 48 kHz, 16-bit mono FLAC. The server must support `session.update`, server VAD, function calling and GA `response.output_audio.delta` events. An OpenAI-compatible *text* or STT endpoint alone is not sufficient.
   - `VOICE_PE_HOST`, `VOICE_PE_NOISE_PSK`: stock device, TCP port 6053, and its base64 API encryption key.
   - `VOICE_MAX_REPLY_SECONDS`: maximum duration of one spoken reply. The default is **3 minutes** (`180`); use `300` for five minutes. Accepts whole seconds from `1` to `600` and applies with or without streaming or barge-in. Exceeding the limit fails the turn rather than silently truncating it. It does not change the model's token limit or how long the mic waits for a follow-up.
   - `VOICE_BARGE_IN` and `VOICE_ECHO_SUPPRESSION`: both default to `false`. See [Barge-in](#barge-in) to enable spoken interruptions and reduce speaker echo.
   - `PLAYBACK_BIND`, `PLAYBACK_PORT`, `PLAYBACK_BASE_URL`: set the bind address and advertised base URL to the DGX LAN IP and an unused port (default 8782), not loopback. The puck must be able to fetch that URL. Allow the puck through the LAN firewall; do not publish the playback listener to the internet. The S2S server can stay on loopback.
   - `VOICE_STREAM_PLAYBACK`: defaults to `true`. The bridge encodes incoming Realtime audio deltas into a single 48 kHz mono FLAC stream and tells the puck to fetch it when audio frames are available. The HTTP body stays open until the final turn decision. Set `false` and restart to serve complete FLAC files instead (useful if your proxy buffers chunked responses or playback stutters).
   - `HA_TOOL_ALLOWLIST`: optional comma-separated exact tool names from `--check`; empty means **all** tools advertised by `HA_MCP_URL`. Use this in addition to HA entity exposure. Avoid exposing locks, alarms, or other sensitive actions to an unauthenticated room microphone.

## Run with Docker on the DGX

From the cloned repository directory:

```sh
docker compose build bridge
docker compose run --rm --no-deps bridge --check
docker compose up -d --no-build
docker compose logs -f --tail=50 bridge
```

The build runs the offline bridge tests. The check briefly opens a Realtime session and discovers HA tools; it doesn't execute tools or subscribe to the puck. Stop any directly launched `bridge.py` with `Ctrl+C` **before `up`**: the bridge needs exclusive use of the playback port and device voice subscription. `Ctrl+C` while following **Compose logs** stops only the log viewer.

The container uses Linux host networking, so keep the working loopback S2S URL and the DGX LAN playback address unchanged. No GPU access, port publishing or changes to your inference container are needed. Settings are mounted read-only from `.env`; they are not copied into the image. Keep file mode `0600`. The service defaults to UID/GID `1000:1000`; on a different host, set `BRIDGE_UID` and `BRIDGE_GID` to the numeric IDs of the file owner. Use a LAN DNS name or IP reachable from the container for the puck and HA.

After editing `.env`, run `docker compose up -d --force-recreate bridge`. After code or dependency changes, run `docker compose up -d --build bridge`. To stop the service or switch back to the local Python launcher, run `docker compose down` first. The service restarts after a host reboot unless manually stopped.

## Run without Docker

For a fresh installation on Linux with Python 3.12 and `uv`, run `uv venv --python 3.12 .venv` and `uv pip install --python .venv/bin/python -r requirements.txt` from this directory.

```sh
.venv/bin/python bridge.py --check
.venv/bin/python bridge.py
```

`--check` initializes MCP, lists the filtered tools and briefly opens a Realtime session. It does not subscribe to the puck, send audio, or call a tool. Allow a free S2S session slot. Use `--env-file /path/to/settings` for another configuration; exported environment variables take precedence.

For your first turn, say the wake word and ask **"Is the kitchen lamp on?"**, using the actual exposed entity name. Then try **"Turn off the kitchen lamp"** and verify its state in HA. A missing or rejected tool result must not be treated as confirmation. If the bridge says it subscribed but no wake/button events arrive, check that HA isn't still the voice subscriber. If a reply is ready but silent, check the playback bind address, advertised URL, port and firewall from the puck's network.

Ask for a long answer to check early playback. `Live reply ready for device playback` means encoded frames are available; `Playback GET from <puck-IP>: serving live FLAC` means the puck requested the stream before generation finished. Short replies and late fetches may show a byte count instead. If there is no GET, the puck must be able to **initiate** a TCP connection to the advertised DGX IP and port. A successful ping or ESPHome connection from the DGX to the puck does not test this path. On separate subnets, check the inter-subnet firewall rule and Wi-Fi client isolation; on the same network as the puck, a request to the playback listener's root should reach it and return HTTP 404. A successful GET proves the request reached the bridge, not that audio was audible.

## Trace a voice turn

Stop the running bridge and start one diagnostic session from this directory:

```sh
VOICE_LOG_TRANSCRIPTS=true .venv/bin/python bridge.py
```

Match `conversation=... turn=...` across the user transcript (what STT heard), assistant transcript (what the model generated), reply-ready messages and failure warning. Assistant text does not prove the puck played it. If the turn fails before a final transcript arrives, any available partial text is labeled `(partial)`; no text is invented when the server supplied none. Warnings report the bridge reason or available Realtime status and error code even when transcript logging is off.

Transcripts can contain private speech and will be visible wherever you capture the bridge's console output. Restart without the override to return to the default (off), or set `VOICE_LOG_TRANSCRIPTS=false` if you enabled it in `.env`.

For Docker, set `VOICE_LOG_TRANSCRIPTS=true` in `.env`, recreate the service and follow `docker compose logs -f bridge`. Set it back to `false` and recreate after tracing. Docker logs are size-limited and rotated; treat captured transcripts as private.

## Follow-up conversations

By default the puck handles one request per wake. To enable hands-free follow-ups, add the following to `.env` and restart the bridge:

```dotenv
VOICE_MAX_TURNS=4
VOICE_FOLLOWUP_SECONDS=8
```

The first question counts as turn one. When the reply finishes playing, the puck listens again without a wake word: ask "Is the kitchen lamp on?", wait for the reply, then ask "Which lamp did I just ask about?" The same Realtime session retains the transcript and HA tool results. The bridge reserves one inference slot until silence, cancellation, the turn limit, or a timeout waiting for the device to resume. Silence is measured from the start of follow-up listening, not from the beginning of playback. A new session starts without the previous session's history. Set `VOICE_MAX_TURNS=1` to restore single-turn behavior. Supported limits: 1-20 turns and 1-30 seconds to start speaking.

In multi-turn mode the agent can call `end_conversation()` whenever it judges the conversation is finished. The bridge plays one short closing reply and returns the puck to its wake word instead of opening another listening turn. There are no stop phrases: "Thank you" may be a farewell in context, while "Thanks, what time is it?" still asks for an answer. The tool runs on the bridge, not in Home Assistant, and does not belong in `HA_TOOL_ALLOWLIST`. Set `VOICE_END_CONVERSATION=false` and restart to hide the tool. Silence, cancellation and the turn limit still end sessions normally.

Each turn has one short-lived FLAC URL. With barge-in off, wait for the puck to finish playing before you speak again. Gaps in TTS generation can cause pauses. Native Assist timer forwarding is not supported. `Ctrl+C` stops a directly launched bridge. Re-enable the puck's ESPHome entry to restore its normal HA pipeline.

## Barge-in

Barge-in lets you speak over a reply without repeating the wake word. For example, while the puck is telling a story, say "Actually, what time is it?" The bridge stops the story, flushes audio the speaker has not played, and handles the new question in the same conversation. This works even if the model has finished generating but the puck is still playing the reply.

> [!WARNING]
> **Barge-in is experimental and can be flaky on the stock Voice PE.** With the mic open during playback, the puck's built-in microphones can pick up its own speaker. The bridge can mistake that echo for your voice and interrupt itself even in a quiet room. Lower the puck's volume and try echo suppression. If it still cuts itself off, set `VOICE_BARGE_IN=false`: multi-turn follow-ups still work after playback, but you cannot interrupt mid-reply.

To try it, add these settings to `.env`, then restart the bridge (Docker: `docker compose up -d --build --force-recreate bridge`). No firmware change is needed. The reply length can also be set independently of barge-in.

```dotenv
VOICE_BARGE_IN=true
VOICE_ECHO_SUPPRESSION=true
VOICE_MAX_REPLY_SECONDS=180
```

The Realtime server must support `server_vad` with `interrupt_response`, response IDs, and `conversation.item.truncate`. On interruption, the server cancels active generation and the bridge reports how much audio it estimates you heard. Stopping playback does **not** undo Home Assistant actions that already ran. Interrupted replies do not count toward `VOICE_MAX_TURNS`. The ten-minute limit on the whole duplex session is separate from `VOICE_MAX_REPLY_SECONDS`.

**Echo suppression** compares mic audio with recent speaker audio to subtract the part that matches the reply, using WebRTC AEC3 when there is no strong match. It works with streamed and buffered playback at either Realtime PCM rate. It has no effect when barge-in is disabled. To turn off only the filter, set `VOICE_ECHO_SUPPRESSION=false` and restart the bridge.

For a room test, use the same speaker volume and location: request a long reply and stay silent, then repeat and speak over it. Success means **no interruption in the first trial and a prompt interruption in the second**. The puck reports playback state, not exact speaker sample timestamps; large Wi-Fi stalls, clipping or loud reflections can still defeat cancellation. Lower speaker volume if echoes persist. The filter does not identify speakers or cancel unrelated TV audio.

If a silent-room trial still interrupts, the `Barge-in: flushed reply` line reports `echo_start` (what started the reference), `player_announced`, and `matched_frames` (matching / processed 10 ms frames). These are diagnostics, not speech or a per-frame recording; transcript logging is not required.

Run offline transport and simulated-device tests with `.venv/bin/python -m unittest -v`.

## Related projects

[voicepe-standalone](https://github.com/ottocoster/voicepe-standalone) and [OpenHAVoice](https://github.com/reisball/OpenHAVoice) demonstrate stock-firmware Voice PE audio over the ESPHome native API. This bridge pairs that approach with a configurable Realtime speech endpoint and Home Assistant's device-control MCP tools.