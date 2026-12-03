import audioop
import logging
from collections import deque


class PlaybackEchoFilter:
    """Clock the speaker reference from the puck's 16 kHz microphone, not the TTS producer."""

    frame_bytes = 320
    tail_frames = 40
    history_samples = 16000

    def __init__(self, render_rate):
        import numpy as np
        from pywebrtc_audio import AudioProcessor

        self.np = np
        self.processor = AudioProcessor(sample_rate=16000, echo_cancellation=True, stream_delay_ms=0)
        self.render_rate = render_rate
        self.reference = deque()
        self.resampler = None
        self.pending = bytearray()
        self.playing = False
        self.tail = 0
        self.failed = False
        self.history = np.empty(0, dtype=np.float32)
        self.matches = 0
        self.frames = 0

    def render(self, pcm):
        if self.failed:
            return
        if self.render_rate != 16000:
            pcm, self.resampler = audioop.ratecv(pcm, 2, 1, self.render_rate, 16000, self.resampler)
        if pcm:
            self.reference.append(memoryview(pcm))

    def started(self):
        self.playing = True
        self.tail = 0
        self.history = self.np.empty(0, dtype=self.np.float32)
        self.matches = 0
        self.frames = 0

    def stopped(self):
        if self.playing:
            self.tail = self.tail_frames
        self.playing = False
        self.reference.clear()
        self.resampler = None

    def _remove_matched_echo(self, near, far, native):
        np = self.np
        cleaned = native.copy()
        step = self.frame_bytes // 2
        for offset in range(0, len(near), step):
            block = near[offset:offset + step].astype(np.float32)
            self.frames += 1
            self.history = np.concatenate((self.history[-self.history_samples:], far[offset:offset + step])).astype(np.float32, copy=False)
            energy = float(block @ block)
            if energy < len(block) * 32 ** 2:
                continue
            history = self.history
            dots = np.correlate(history, block, mode="valid")
            sums = np.empty(len(history) + 1, dtype=np.float64)
            sums[0] = 0
            np.cumsum(history * history, dtype=np.float64, out=sums[1:])
            power = sums[step:] - sums[:-step]
            strength = dots * dots / (energy * np.maximum(power, step * 64 ** 2))
            index = int(np.argmax(strength))
            if strength[index] < 0.28 or power[index] < step * 64 ** 2:
                continue
            gain = dots[index] / power[index]
            residual = block - gain * history[index:index + step]
            self.matches += 1
            if strength[index] >= 0.88:
                # Almost all mic energy is explained by playback; attenuate the room tail as well.
                residual *= 0.08
            cleaned[offset:offset + step] = np.clip(residual, -32768, 32767).astype(np.int16)
        return cleaned.tobytes()

    def capture(self, pcm):
        if self.failed or not (self.playing or self.tail or self.pending):
            return pcm
        self.pending.extend(pcm)
        size = len(self.pending) // self.frame_bytes * self.frame_bytes
        if not self.playing:
            size = min(size, self.tail * self.frame_bytes)
        cleaned = b""
        if size:
            reference = bytearray(size)
            offset = 0
            while self.playing and self.reference and offset < size:
                chunk = self.reference.popleft()
                count = min(len(chunk), size - offset)
                reference[offset:offset + count] = chunk[:count]
                offset += count
                if count < len(chunk):
                    self.reference.appendleft(chunk[count:])
            try:
                near = self.np.frombuffer(bytes(self.pending[:size]), dtype=self.np.int16)
                far = self.np.frombuffer(reference, dtype=self.np.int16)
                native = self.processor.process(near, far)
                cleaned = self._remove_matched_echo(near, far, native)
            except Exception:
                self.failed = True
                self.stopped()
                self.tail = 0
                logging.warning("Echo suppression failed; passing through microphone audio for this session")
            else:
                del self.pending[:size]
                self.tail = max(0, self.tail - size // self.frame_bytes)
        if not self.playing and not self.tail:
            cleaned += bytes(self.pending)
            self.pending.clear()
        return cleaned