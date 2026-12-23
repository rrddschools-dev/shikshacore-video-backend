"""
ShikshaCore OS — Realistic AI Talking-Teacher Video Engine (FastAPI)
Deploy on Hugging Face Spaces (Docker/Gradio) or Render.com
Pipeline: Edge-TTS (Hindi/English Neural Voice) -> FLUX.1-schnell (Teacher Portrait) -> SadTalker (Lip-Sync MP4)
"""
import os, uuid, tempfile, requests, edge_tts
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from gradio_client import Client, handle_file

app = FastAPI(title="ShikshaCore Realistic Video Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HF_TOKEN = os.getenv("HF_TOKEN", "")
FLUX_API = "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell"
SADTALKER_SPACE = os.getenv("SADTALKER_SPACE", "vinthony/SadTalker")

class VideoReq(BaseModel):
    topic: str = "Science"
    script: str
    voice: str = "hi-IN-SwaraNeural"
    avatar_prompt: str = "Friendly Indian school teacher in a modern bright classroom, photorealistic portrait, front facing"

@app.get("/")
def health():
    return {"ok": True, "service": "ShikshaCore Realistic GPU Video Engine", "hf_token_set": bool(HF_TOKEN)}

@app.post("/generate-video")
async def generate_video(req: VideoReq):
    if not req.script.strip():
        raise HTTPException(400, "Script zaroori hai.")
    tmp = tempfile.mkdtemp(prefix="sc_vid_")
    audio_path = os.path.join(tmp, "voice.mp3")
    img_path = os.path.join(tmp, "teacher.png")

    # 1. Generate Natural Hindi / English Voice via Edge-TTS
    communicate = edge_tts.Communicate(req.script.strip(), req.voice)
    await communicate.save(audio_path)

    # 2. Generate Realistic Teacher Portrait via Hugging Face FLUX.1-schnell
    headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
    r = requests.post(FLUX_API, headers=headers, json={"inputs": req.avatar_prompt}, timeout=60)
    if r.status_code != 200:
        raise HTTPException(502, f"FLUX image generation failed ({r.status_code}). HF_TOKEN check karein.")
    with open(img_path, "wb") as f:
        f.write(r.content)

    # 3. Animate Face + Lip-Sync via SadTalker Space
    try:
        client = Client(SADTALKER_SPACE, hf_token=HF_TOKEN or None)
        result = client.predict(
            handle_file(img_path),
            handle_file(audio_path),
            "crop", True, False, 0, 256, 0,
            api_name="/test"
        )
        video_path = result["video"] if isinstance(result, dict) else result
        return FileResponse(video_path, media_type="video/mp4", filename=f"{uuid.uuid4().hex[:8]}_realistic.mp4")
    except Exception as e:
        raise HTTPException(502, f"SadTalker lip-sync error: {str(e)}")
