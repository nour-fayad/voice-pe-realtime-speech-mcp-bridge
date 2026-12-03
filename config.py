import os
from dataclasses import dataclass
from urllib.parse import urlsplit


DEFAULT_MAX_REPLY_SECONDS = 180


def endpoint(env, key, schemes, default=None):
    value = env.get(key, default) or ""
    parsed = urlsplit(value)
    if parsed.scheme not in schemes or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:
        raise ValueError(f"{key} must be an absolute {'/'.join(schemes)} URL without embedded credentials or fragment")
    return value


@dataclass(frozen=True, repr=False)
class Config:
    mcp_url: str
    realtime_url: str
    ha_token: str
    s2s_key: str
    model: str
    rate: int
    allowed_tools: frozenset[str]
    max_turns: int = 1
    followup_seconds: int = 8
    end_conversation: bool = True
    stream_playback: bool = True
    log_transcripts: bool = False
    barge_in: bool = False
    echo_suppression: bool = False
    max_reply_seconds: int = DEFAULT_MAX_REPLY_SECONDS

    @property
    def turn_timeout_seconds(self):
        return max(100, self.max_reply_seconds + 30)

    @property
    def signoff_enabled(self):
        return self.max_turns > 1 and self.end_conversation

    @classmethod
    def load(cls, env=None):
        env = os.environ if env is None else env
        rate = int(env.get("S2S_PCM_RATE", "16000"))
        if rate not in (16000, 24000):
            raise ValueError("S2S_PCM_RATE must be 16000 (local default) or 24000 (OpenAI PCM)")
        max_turns = int(env.get("VOICE_MAX_TURNS", "1"))
        followup_seconds = int(env.get("VOICE_FOLLOWUP_SECONDS", "8"))
        if not 1 <= max_turns <= 20 or not 1 <= followup_seconds <= 30:
            raise ValueError("VOICE_MAX_TURNS must be 1-20 and VOICE_FOLLOWUP_SECONDS must be 1-30")
        signoff = env.get("VOICE_END_CONVERSATION", "true").strip().lower()
        if signoff not in ("true", "false"):
            raise ValueError("VOICE_END_CONVERSATION must be true or false")
        stream = env.get("VOICE_STREAM_PLAYBACK", "true").strip().lower()
        if stream not in ("true", "false"):
            raise ValueError("VOICE_STREAM_PLAYBACK must be true or false")
        transcripts = env.get("VOICE_LOG_TRANSCRIPTS", "false").strip().lower()
        if transcripts not in ("true", "false"):
            raise ValueError("VOICE_LOG_TRANSCRIPTS must be true or false")
        barge = env.get("VOICE_BARGE_IN", "false").strip().lower()
        if barge not in ("true", "false"):
            raise ValueError("VOICE_BARGE_IN must be true or false")
        echo = env.get("VOICE_ECHO_SUPPRESSION", "false").strip().lower()
        if echo not in ("true", "false"):
            raise ValueError("VOICE_ECHO_SUPPRESSION must be true or false")
        try:
            max_reply = int(env.get("VOICE_MAX_REPLY_SECONDS", str(DEFAULT_MAX_REPLY_SECONDS)))
        except ValueError:
            raise ValueError("VOICE_MAX_REPLY_SECONDS must be a whole number from 1 to 600") from None
        if not 1 <= max_reply <= 600:
            raise ValueError("VOICE_MAX_REPLY_SECONDS must be a whole number from 1 to 600")
        return cls(
            endpoint(env, "HA_MCP_URL", ("http", "https")),
            endpoint(env, "S2S_REALTIME_URL", ("ws", "wss"), "ws://127.0.0.1:8765/v1/realtime"),
            env.get("HA_TOKEN", ""), env.get("S2S_API_KEY", ""), env.get("S2S_MODEL", ""), rate,
            frozenset(name.strip() for name in env.get("HA_TOOL_ALLOWLIST", "").split(",") if name.strip()),
            max_turns, followup_seconds, signoff == "true", stream == "true", transcripts == "true", barge == "true", echo == "true",
            max_reply_seconds=max_reply,
        )