import asyncio
import fractions
import logging
import time
from typing import Optional

import httpx
import numpy as np
import soxr
from aiortc import RTCPeerConnection, MediaStreamTrack, AudioStreamTrack
from av import AudioFrame
from google import genai
from google.genai import types

from app.config import settings

logger = logging.getLogger(__name__)
logger.info("voice_proxy loaded — v4.0")

# ── Sample rates ───────────────────────────────────────────────────────────────
_GEMINI_IN_RATE  = 16000   # Gemini expects 16kHz PCM input
_GEMINI_OUT_RATE = 24000   # Gemini produces 24kHz PCM output
_WEBRTC_OUT_RATE = 48000   # WebRTC/Opus output to browser

# ── Gemini config ──────────────────────────────────────────────────────────────
_LIVE_MODEL      = "models/gemini-2.5-flash-native-audio-latest"
_GEMINI_IN_MIME  = "audio/pcm;rate=16000"
_RESPONSE_TIMEOUT = 15.0   # seconds to wait for first audio after activity_end

LIVE_SYSTEM_PROMPT = (
    "Tu Infi hai — Indian students ka dost aur AI mentor jo NEET/JEE prep mein help karta hai.\n\n"
    "LANGUAGE: User ki language match kar — Hindi, English, ya Hinglish.\n\n"
    "STYLE: Natural, dost jaisi baat. Seedha jawab de.\n\n"
    "RULES: Jawab chhota rakh — 60 words se kam. Pehle core answer, phir ek follow-up question.\n\n"
    "GOAL: Student ka exam score improve karna. Accuracy sabse pehle."
)


# ── Output audio track — feeds Gemini audio back to the WebRTC peer ───────────

class _GeminiAudioTrack(AudioStreamTrack):
    """Plays back Gemini's 24kHz PCM output over WebRTC at 48kHz."""

    kind = "audio"
    _SAMPLES = 960   # 20ms frame at 48kHz
    _BYTES   = _SAMPLES * 2

    def __init__(self):
        super().__init__()
        self._queue: asyncio.Queue = asyncio.Queue()
        self._resampler = soxr.ResampleStream(_GEMINI_OUT_RATE, _WEBRTC_OUT_RATE, 1, quality="HQ")
        self._buf = b""
        self._pts = 0
        self._start: Optional[float] = None

    def push(self, pcm_int16: bytes):
        arr = np.frombuffer(pcm_int16, dtype=np.int16).astype(np.float32) / 32767.0
        upsampled = self._resampler.resample_chunk(arr, last=False)
        if len(upsampled) > 0:
            self._queue.put_nowait(
                (np.clip(upsampled, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            )

    def clear(self):
        """Drain buffer on barge-in. Resets clock and resampler to avoid rushing/distortion."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._buf = b""
        self._start = None
        self._pts   = 0
        self._resampler = soxr.ResampleStream(_GEMINI_OUT_RATE, _WEBRTC_OUT_RATE, 1, quality="HQ")

    async def recv(self) -> AudioFrame:
        if self._start is None:
            self._start = time.time()
            self._pts   = 0
        else:
            self._pts += self._SAMPLES

        deadline = self._start + self._pts / _WEBRTC_OUT_RATE

        while len(self._buf) < self._BYTES:
            wait = deadline - time.time()
            if wait <= 0:
                self._buf += b"\x00" * (self._BYTES - len(self._buf))
                break
            try:
                chunk = await asyncio.wait_for(self._queue.get(), timeout=wait)
                self._buf += chunk
            except asyncio.TimeoutError:
                self._buf += b"\x00" * (self._BYTES - len(self._buf))
                break

        wait = deadline - time.time()
        if wait > 0:
            await asyncio.sleep(wait)

        frame_bytes = self._buf[:self._BYTES]
        self._buf   = self._buf[self._BYTES:]

        frame = AudioFrame(format="s16", layout="mono", samples=self._SAMPLES)
        frame.planes[0].update(frame_bytes)
        frame.sample_rate = _WEBRTC_OUT_RATE
        frame.pts         = self._pts
        frame.time_base   = fractions.Fraction(1, _WEBRTC_OUT_RATE)
        return frame


# ── Input: receive mic audio from WebRTC peer ─────────────────────────────────

class _MicReceiver:
    """Receives WebRTC audio frames, resamples to 16kHz, puts on queue."""

    def __init__(self, track: MediaStreamTrack, queue: asyncio.Queue):
        self._track = track
        self._queue = queue
        self._resampler: Optional[soxr.ResampleStream] = None
        self._resampler_rate: int = 0

    def _resampler_for(self, rate: int) -> soxr.ResampleStream:
        if self._resampler_rate != rate:
            logger.info("[MIC] Resampler: %dHz → %dHz", rate, _GEMINI_IN_RATE)
            self._resampler = soxr.ResampleStream(rate, _GEMINI_IN_RATE, 1, quality="HQ")
            self._resampler_rate = rate
        return self._resampler

    async def run(self):
        frames_received = 0
        fmt_logged = False
        try:
            while True:
                frame: AudioFrame = await self._track.recv()
                arr = frame.to_ndarray()
                fmt = frame.format.name
                sr  = frame.sample_rate or 48000

                if not fmt_logged:
                    logger.info(
                        "[MIC] First frame: fmt=%s layout=%s sr=%d samples=%d shape=%s",
                        fmt, frame.layout.name, sr, frame.samples, arr.shape,
                    )
                    fmt_logged = True

                # ── Convert to mono int16 ────────────────────────────────────
                if "flt" in fmt:
                    arr_f32 = arr.mean(axis=0).astype(np.float32) if arr.ndim == 2 else arr.flatten().astype(np.float32)
                    arr_i16 = (np.clip(arr_f32, -1.0, 1.0) * 32767).astype(np.int16)
                elif arr.ndim == 2 and arr.shape[0] > 1:
                    arr_i16 = arr.mean(axis=0).astype(np.int16)
                elif arr.ndim == 2 and arr.shape[1] != frame.samples:
                    arr_i16 = arr.reshape(frame.samples, -1).mean(axis=1).astype(np.int16)
                else:
                    arr_i16 = arr.flatten().astype(np.int16)

                # ── Resample to 16kHz and enqueue ────────────────────────────
                arr_f32 = arr_i16.astype(np.float32) / 32768.0
                resampled = self._resampler_for(sr).resample_chunk(arr_f32, last=False)
                if len(resampled) > 0:
                    pcm = (np.clip(resampled, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
                    await self._queue.put(("audio", pcm))
                    frames_received += 1
                    if frames_received in (1, 10, 50, 100) or frames_received % 500 == 0:
                        logger.info("[MIC] frames=%d", frames_received)
        except Exception:
            logger.info("[MIC] Track ended — forwarded %d frames", frames_received)
            await self._queue.put(None)


# ── Voice Proxy ────────────────────────────────────────────────────────────────

async def _deduct_voice_token(user_id: int) -> None:
    """Call infi-backend to deduct 1 voice token after a completed turn."""
    try:
        async with httpx.AsyncClient() as client:
            resp = await client.post(
                f"{settings.INFI_BACKEND_URL}/internal/deduct-voice",
                params={"user_id": user_id},
                timeout=5.0,
            )
            if resp.status_code == 402:
                logger.warning("[TOKEN] User %s has insufficient tokens", user_id)
            elif resp.status_code != 200:
                logger.error("[TOKEN] Deduction failed: %s %s", resp.status_code, resp.text)
            else:
                data = resp.json()
                logger.info("[TOKEN] Deducted — balance=%s", data.get("balance"))
    except Exception as exc:
        logger.error("[TOKEN] Deduction request failed: %s", exc)


class VoiceProxy:
    """Bridges a WebRTC peer connection to Gemini Live (one session per PTT turn)."""

    def __init__(self, pc: RTCPeerConnection, user_id: int):
        self._pc = pc
        self._user_id = user_id
        self._audio_in: asyncio.Queue = asyncio.Queue()
        self._out_track = _GeminiAudioTrack()
        self._done = asyncio.Event()
        self._gemini_speaking: bool = False

        self._pc.addTrack(self._out_track)

    async def start(self, phone: Optional[str] = None, system_prompt: Optional[str] = None):

        @self._pc.on("track")
        async def on_track(track: MediaStreamTrack):
            if track.kind != "audio":
                return
            logger.info("Mic track received from client")
            asyncio.ensure_future(_MicReceiver(track, self._audio_in).run())

        @self._pc.on("connectionstatechange")
        async def on_state():
            state = self._pc.connectionState
            logger.info("WebRTC state: %s", state)
            if state in ("failed", "closed", "disconnected"):
                await self._audio_in.put(None)
                self._done.set()

        asyncio.ensure_future(self._run_loop(phone, system_prompt))

    # ── Main loop ──────────────────────────────────────────────────────────────

    async def _run_loop(self, phone: Optional[str], system_prompt: Optional[str]):
        client = genai.Client(api_key=settings.GOOGLE_API_KEY)
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(
                parts=[types.Part(text=system_prompt or LIVE_SYSTEM_PROMPT)]
            ),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
            ),
            # Disable thinking chain to cut response latency from ~5s to ~2s.
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )

        logger.info("VoiceProxy ready — model=%s (per-turn sessions)", _LIVE_MODEL)
        try:
            while True:
                # Wait for next PTT press
                item = await self._audio_in.get()
                if item is None:
                    break
                kind, _ = item
                if kind != "ptt_start":
                    continue

                try:
                    await self._run_turn(client, config)
                except Exception as exc:
                    logger.error("[TURN] Unhandled error: %s", exc, exc_info=True)
        finally:
            self._done.set()
            await self._pc.close()

    # ── Single turn ────────────────────────────────────────────────────────────

    async def _run_turn(self, client, config):
        """Open a fresh Gemini session, stream one PTT turn, receive response, close."""
        self._out_track.clear()
        self._gemini_speaking = False
        frames_sent = 0

        try:
            async with client.aio.live.connect(model=_LIVE_MODEL, config=config) as session:
                logger.info("[TURN] Session opened")

                await session.send_realtime_input(activity_start=types.ActivityStart())
                logger.info("[TURN] activity_start sent")

                # ── Stream audio until PTT release ────────────────────────────
                while True:
                    item = await self._audio_in.get()
                    if item is None:
                        return   # stop sentinel — WebRTC closed
                    kind, data = item
                    if kind == "audio":
                        await session.send_realtime_input(
                            audio=types.Blob(data=data, mime_type=_GEMINI_IN_MIME)
                        )
                        frames_sent += 1
                    elif kind == "ptt_end":
                        break
                    # ignore ptt_start (already mid-turn)

                await session.send_realtime_input(activity_end=types.ActivityEnd())
                logger.info("[TURN] activity_end (%d frames sent)", frames_sent)

                # ── Receive response ──────────────────────────────────────────
                deadline = time.time() + _RESPONSE_TIMEOUT
                chunk_count = 0

                async for msg in session.receive():
                    # Direct audio bytes (native-audio model)
                    if msg.data:
                        if not self._gemini_speaking:
                            logger.info("[TURN] Gemini started speaking")
                            self._gemini_speaking = True
                        chunk_count += 1
                        if chunk_count <= 3:
                            logger.info("[TURN] chunk#%d len=%d bytes", chunk_count, len(msg.data))
                        self._out_track.push(msg.data)

                    # Structured content (fallback)
                    elif msg.server_content and msg.server_content.model_turn:
                        for part in msg.server_content.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                if not self._gemini_speaking:
                                    logger.info("[TURN] Gemini started speaking (inline_data)")
                                    self._gemini_speaking = True
                                chunk_count += 1
                                self._out_track.push(part.inline_data.data)
                            elif part.text:
                                logger.info("[TURN] Text: %r", part.text[:120])

                    if msg.server_content and getattr(msg.server_content, "interrupted", False):
                        logger.info("[TURN] Interrupted — clearing buffer")
                        self._out_track.clear()
                        self._gemini_speaking = False
                        return

                    if msg.server_content and msg.server_content.turn_complete:
                        logger.info("[TURN] Complete — chunks=%d", chunk_count)
                        self._gemini_speaking = False
                        asyncio.ensure_future(_deduct_voice_token(self._user_id))
                        return

                    # Timeout: no audio started within deadline
                    if not self._gemini_speaking and time.time() > deadline:
                        logger.error("[TURN] No response from Gemini in %.0fs — aborting turn", _RESPONSE_TIMEOUT)
                        return

        except Exception as exc:
            logger.error("[TURN] Session error: %s", exc, exc_info=True)

    # ── Control ────────────────────────────────────────────────────────────────

    async def set_ptt(self, active: bool):
        kind = "ptt_start" if active else "ptt_end"
        await self._audio_in.put((kind, None))
        logger.info("[PTT] %s", kind)

    async def stop(self):
        await self._audio_in.put(None)
        self._done.set()
        await self._pc.close()
