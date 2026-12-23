"""
ShikshaCore OS — Realistic AI Video & Neural Hindi TTS Engine v3 (Render Ready)
- POST /tts             -> Natural Hindi/English MP3 (Swara / Madhur / Neerja)
- POST /generate-video  -> Async Realistic MP4 (H.264 yuv420p + AAC — zero white screen!)
"""
import os, uuid, tempfile, subprocess, traceback, asyncio, requests, edge_tts, imageio_ffmpeg
from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from gradio_client import Client, handle_file

app = FastAPI(title="ShikshaCore AI Video & Voice Engine v3")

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

FFMPEG_BIN = imageio_ffmpeg.get_ffmpeg_exe()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()
FLUX_URLS = [
    "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
    "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-schnell",
]
SADTALKER_SPACE = os.getenv("SADTALKER_SPACE", "vinthony/SadTalker")

JOBS = {}

class TTSReq(BaseModel):
    text: str
    voice: str = "hi-IN-SwaraNeural"

class VideoReq(BaseModel):
    topic: str = "Science"
    script: str
    voice: str = "hi-IN-SwaraNeural"
    avatar_prompt: str = "Friendly Indian school teacher in a bright studio classroom, photorealistic portrait, front facing"

@app.get("/")
@app.head("/")
def health():
    return {
        "ok": True,
        "service": "ShikshaCore AI Video & Voice Engine v3",
        "hf_token_set": bool(HF_TOKEN),
        "ffmpeg_ready": bool(FFMPEG_BIN),
        "active_jobs": len(JOBS),
    }

@app.post("/tts")
async def generate_tts(req: TTSReq):
    txt = req.text.strip()
    if not txt:
        raise HTTPException(400, "Text zaroori hai.")
    tmp = tempfile.mkdtemp(prefix="sc_tts_")
    mp3_path = os.path.join(tmp, "voice.mp3")
    await edge_tts.Communicate(txt[:3000], req.voice).save(mp3_path)
    return FileResponse(mp3_path, media_type="audio/mpeg", filename="shikshacore_voice.mp3")

def transcode_browser_mp4(in_video: str, out_video: str):
    cmd = [
        FFMPEG_BIN, "-y", "-i", in_video,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "128k", out_video
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def make_hd_fallback_mp4(img_path: str, audio_path: str, out_video: str):
    # Creates a crystal-clear, full-length H.264 yuv420p MP4 from the FLUX portrait + Hindi voice
    cmd = [
        FFMPEG_BIN, "-y",
        "-loop", "1", "-i", img_path,
        "-i", audio_path,
        "-c:v", "libx264", "-tune", "stillimage", "-pix_fmt", "yuv420p",
        "-vf", "scale=720:720:force_original_aspect_ratio=decrease,pad=720:720:(ow-iw)/2:(oh-ih)/2",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart",
        out_video
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def run_video_pipeline(job_id: str, req: VideoReq):
    try:
        tmp = tempfile.mkdtemp(prefix=f"sc_{job_id}_")
        audio_path = os.path.join(tmp, "voice.mp3")
        img_path = os.path.join(tmp, "teacher.png")
        final_mp4 = os.path.join(tmp, "final_ready.mp4")

        # Step 1: Natural Hindi / English Voice via Edge-TTS
        JOBS[job_id]["status"] = "processing"
        JOBS[job_id]["step"] = "1/3 Generating Natural Voice (Edge-TTS)..."
        asyncio.run(edge_tts.Communicate(req.script.strip()[:2500], req.voice).save(audio_path))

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
            raise RuntimeError(f"FLUX image failed ({last_err}).")
        with open(img_path, "wb") as f:
            f.write(img_bytes)

        # Step 3: Lip-Sync via SadTalker -> Transcode to H.264 yuv420p (with HD fallback if SadTalker fails)
        JOBS[job_id]["step"] = "3/3 Rendering Lip-Sync HD Video..."
        sadtalker_ok = False
        try:
            client = Client(SADTALKER_SPACE, hf_token=HF_TOKEN or None)
            result = client.predict(
                handle_file(img_path),
                handle_file(audio_path),
                "crop", True, False, 0, 256, 0,
                api_name="/test",
            )
            raw_vid = result["video"] if isinstance(result, dict) else result
            if raw_vid and os.path.isfile(raw_vid) and os.path.getsize(raw_vid) > 50000:
                transcode_browser_mp4(raw_vid, final_mp4)
                if os.path.isfile(final_mp4) and os.path.getsize(final_mp4) > 50000:
                    sadtalker_ok = True
        except Exception:
            sadtalker_ok = False

        if not sadtalker_ok:
            JOBS[job_id]["step"] = "3/3 Encoding Full-Length HD Studio MP4..."
            make_hd_fallback_mp4(img_path, audio_path, final_mp4)

        JOBS[job_id]["status"] = "done"
        JOBS[job_id]["step"] = "Video Ready!"
        JOBS[job_id]["video_path"] = final_mp4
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
    return {"ok": True, "job_id": job_id, "status": job["status"], "step": job.get("step", ""), "error": job.get("error")}

@app.get("/download/{job_id}")
def download_video(job_id: str):
    job = JOBS.get(job_id)
    if not job or job["status"] != "done" or not job.get("video_path"):
        raise HTTPException(404, "Video abhi ready nahi hai.")
    return FileResponse(job["video_path"], media_type="video/mp4", filename=f"shikshacore_{job_id}.mp4")
