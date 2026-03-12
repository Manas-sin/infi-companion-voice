import logging
from typing import Optional

import httpx
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.sdp import candidate_from_sdp
from fastapi import APIRouter, HTTPException, Header
from pydantic import BaseModel

from app.config import settings
from app.services.voice_proxy import VoiceProxy

logger = logging.getLogger(__name__)

router = APIRouter()

# Active sessions keyed by session_id
_sessions: dict[str, VoiceProxy] = {}

# Buffer ICE candidates that arrive before the session is created
_ice_buffer: dict[str, list] = {}


class OfferRequest(BaseModel):
    sdp: str
    type: str
    session_id: str
    system_prompt: Optional[str] = None


class IceCandidateRequest(BaseModel):
    session_id: str
    candidate: str
    sdpMid: Optional[str] = None
    sdpMLineIndex: Optional[int] = None


class PttRequest(BaseModel):
    session_id: str
    active: bool


async def _verify_token(authorization: str) -> dict:
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{settings.INFI_BACKEND_URL}/internal/verify-session",
            headers={"Authorization": authorization},
            timeout=5.0,
        )
    if resp.status_code != 200:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return resp.json()


@router.post("/offer")
async def offer(body: OfferRequest, authorization: str = Header(...)):
    payload = await _verify_token(authorization)
    user_id = payload["user_id"]
    phone = payload.get("phone")

    pc = RTCPeerConnection()
    proxy = VoiceProxy(pc, user_id=user_id)

    await proxy.start(phone=phone, system_prompt=body.system_prompt)  # register on_track before SDP
    await pc.setRemoteDescription(RTCSessionDescription(sdp=body.sdp, type=body.type))

    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    # Store session
    _sessions[body.session_id] = proxy

    # Flush any ICE candidates that arrived before the offer completed
    for buffered in _ice_buffer.pop(body.session_id, []):
        await pc.addIceCandidate(buffered)

    logger.info("Session started: %s user_id=%s", body.session_id, user_id)
    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


@router.post("/ice")
async def ice_candidate(body: IceCandidateRequest):
    raw = body.candidate
    if raw.startswith("candidate:"):
        raw = raw[len("candidate:"):]
    candidate = candidate_from_sdp(raw)
    candidate.sdpMid = body.sdpMid
    candidate.sdpMLineIndex = body.sdpMLineIndex

    proxy = _sessions.get(body.session_id)
    if proxy:
        await proxy._pc.addIceCandidate(candidate)
    else:
        # Session not ready yet — buffer the candidate
        _ice_buffer.setdefault(body.session_id, []).append(candidate)
        logger.debug("Buffered ICE candidate for session %s", body.session_id)

    return {"ok": True}


@router.post("/ptt")
async def ptt(body: PttRequest):
    proxy = _sessions.get(body.session_id)
    if proxy:
        await proxy.set_ptt(body.active)
    return {"ok": True}


@router.delete("/session/{session_id}")
async def end_session(session_id: str):
    proxy = _sessions.pop(session_id, None)
    _ice_buffer.pop(session_id, None)
    if proxy:
        await proxy.stop()
    return {"ok": True}
