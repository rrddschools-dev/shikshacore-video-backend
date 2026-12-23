"""
ShikshaCore OS — Realistic AI Talking-Teacher Video Engine v2 (Async Zero-Timeout)
Deploy on Render.com (Python 3)
Fixes Render 502/CORS timeout by running FLUX + Edge-TTS + SadTalker as background jobs.
"""
import os, uuid, tempfile, traceback, asyncio, requests, edge_tts
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from gradio_client import Client, handle_file

app = FastAPI(title="ShikshaCore Realistic Video Engine v2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"ok": False, "error": str(exc)},
        headers={"Access-Control-Allow-Origin": "*"},
    )

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
FLUX_URLS = [
    "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
    "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell",
]
SADTALKER_SPACE = os.getenv("SADTALKER_SPACE", "vinthony/SadTalker")

JOBS = {}

class VideoReq(BaseModel):
    topic: str = "Science"
    script: str
    voice: str = "hi-IN-SwaraNeural"
    avatar_prompt: str = "Friendly Indian school teacher in a modern bright classroom, photorealistic portrait, front facing"

@app.get("/")
@app.head("/")
def health():
    return {
        "ok": True,
        "service": "ShikshaCore Realistic GPU Video Engine v2 (Async)",
        "hf_token_set": bool(HF_TOKEN),
        "active_jobs": len(JOBS),
    }

def run_video_pipeline(job_id: str, req: VideoReq):
    try:
        tmp = tempfile.mkdtemp(prefix=f"sc_{job_id}_")
        audio_path = os.path.join(tmp, "voice.mp3")
        img_path = os.path.join(tmp, "teacher.png")

        # Step 1: Natural Hindi / English Voice via Edge-TTS
        JOBS[job_id]["status"] = "processing"
        JOBS[job_id]["step"] = "1/3 Generating Natural Voice (Edge-TTS)..."
        asyncio.run(edge_tts.Communicate(req.script.strip(), req.voice).save(audio_path))

        # Step 2: Realistic Teacher Portrait via Hugging Face FLUX.1-schnell
        JOBS[job_id]["step"] = "2/3 Generating Realistic Teacher Portrait (FLUX)..."
        headers = {"Authorization": f"Bearer {HF_TOKEN}"} if HF_TOKEN else {}
        img_bytes = None
        last_err = ""
        for url in FLUX_URLS:
            try:
                r = requests.post(url, headers=headers, json={"inputs": req.avatar_prompt}, timeout=75)
                if r.status_code == 200 and len(r.content) > 1000:
                    img_bytes = r.content
                    break
                last_err = f"HTTP {r.status_code}: {r.text[:140]}"
            except Exception as e:
                last_err = str(e)

        if not img_bytes:
            raise RuntimeError(f"FLUX image failed ({last_err}). HF_TOKEN check karein.")

        with open(img_path, "wb") as f:
            f.write(img_bytes)

        # Step 3: Lip-Sync Animation via SadTalker Space
        JOBS[job_id]["step"] = "3/3 Lip-Syncing Realistic Video (SadTalker)..."
        client = Client(SADTALKER_SPACE, hf_token=HF_TOKEN or None)
        result = client.predict(
            handle_file(img_path),
            handle_file(audio_path),
            "crop", True, False, 0, 256, 0,
            api_name="/test",
        )
        video_path = result["video"] if isinstance(result, dict) else result
        if not video_path or not os.path.isfile(video_path):
            raise RuntimeError("SadTalker ne valid MP4 file return nahi ki.")

        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["step"] = "Video Ready!"
        JOBS[job_id]["video_path"] = video_path
    except Exception as e:
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["error"] = str(e)
        JOBS[job_id]["trace"] = traceback.format_exc()[-300:]

@app.post("/generate-video")
async def start_video_job(req: VideoReq, bg: BackgroundTasks):
    if not req.script.strip():
        raise HTTPException(400, "Script zaroori hai.")
    job_id = uuid.uuid4().hex[:10]
    JOBS[job_id] = {"status": "queued", "step": "Starting pipeline...", "video_path": None, "error": None}
    bg.add_task(run_video_pipeline, job_id, req)
    return {"ok": True, "job_id": job_id, "status": "queued"}

@app.get("/status/{job_id}")
def get_job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Job nahi mila.")
    return {
        "ok": True,
        "job_id": job_id,
        "status": job["status"],
        "step": job.get("step", ""),
        "error": job.get("error"),
    }

@app.get("/download/{job_id}")
def download_video(job_id: str):
    job = JOBS.get(job_id)
    if not job or job["status"] != "done" or not job.get("video_path"):
        raise HTTPException(404, "Video abhi ready nahi hai.")
    return FileResponse(job["video_path"], media_type="video/mp4", filename=f"shikshacore_{job_id}.mp4")
