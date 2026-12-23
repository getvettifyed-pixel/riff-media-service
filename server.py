#!/usr/bin/env python3
"""Riff media service v2 - slimmed for Render free (512MB).
Changes vs v1: tiny Whisper (was base), 1 CPU thread, beam 1, jobs serialized,
540x960 ultrafast render (was 1080x1920 veryfast), streamed media serving
(was whole-file read), source cleanup, no cache copy, gentler fetch retries
honoring Retry-After. Contract unchanged: POST /v1/transcribe, POST /v1/render,
GET /v1/health, GET /media/<file>, Bearer RIFF_TOKEN."""
import hashlib, json, os, re, subprocess, threading, time, urllib.request, urllib.error, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = os.environ["RIFF_TOKEN"]
PUBLIC = os.environ.get("PUBLIC_URL", "").rstrip("/")
MODEL_NAME = os.environ.get("WHISPER_MODEL", "tiny")
RENDER_W = int(os.environ.get("RENDER_W", "540"))
RENDER_H = int(os.environ.get("RENDER_H", "960"))
ROOT = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(ROOT, "media"); os.makedirs(MEDIA, exist_ok=True)
_model = None
_model_lock = threading.Lock()
_job_lock = threading.Lock()  # one transcribe/render at a time: free instance OOMs on overlap

def model():
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8", cpu_threads=1, num_workers=1)
    return _model

def fetch(url, dest):
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
                "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                while True:
                    chunk = r.read(1 << 18)
                    if not chunk: break
                    f.write(chunk)
            if os.path.getsize(dest) < 10000:
                raise RuntimeError("fetched file too small")
            return
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                raise
            wait = 20 * (attempt + 1)
            try:
                wait = min(int(e.headers.get("Retry-After", wait)), 45)
            except Exception:
                pass
            if attempt < 2:
                time.sleep(wait)
        except Exception as e:
            last = e
            if attempt < 2:
                time.sleep(10 * (attempt + 1))
    raise last

def srt_time(s):
    ms = int(round(s * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

def cleanup(*paths):
    for p in paths:
        try: os.remove(p)
        except OSError: pass

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/v1/health":
            return self.send_json(200, {"ok": True, "model": MODEL_NAME})
        m = re.fullmatch(r"/media/([\w.\-]+)", self.path)
        if m:
            p = os.path.join(MEDIA, m.group(1))
            if os.path.isfile(p):
                size = os.path.getsize(p)
                start, end = 0, size - 1
                mm = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
                if mm:
                    start = int(mm.group(1)); end = int(mm.group(2)) if mm.group(2) else end
                    end = min(end, size - 1)
                    self.send_response(206); self.send_header("content-range", f"bytes {start}-{end}/{size}")
                else:
                    self.send_response(200)
                self.send_header("content-type", "video/mp4" if p.endswith(".mp4") else "image/jpeg")
                self.send_header("accept-ranges", "bytes")
                self.send_header("content-length", str(end - start + 1)); self.end_headers()
                with open(p, "rb") as f:
                    f.seek(start); remaining = end - start + 1
                    while remaining > 0:
                        chunk = f.read(min(1 << 18, remaining))
                        if not chunk: break
                        self.wfile.write(chunk); remaining -= len(chunk)
                return
        self.send_json(404, {"error": "not found"})
    def do_POST(self):
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self.send_json(403, {"error": "bad token"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            with _job_lock:
                if self.path == "/v1/transcribe": return self.transcribe(body)
                if self.path == "/v1/render": return self.render(body)
            self.send_json(404, {"error": "unknown endpoint"})
        except Exception as e:
            self.send_json(500, {"error": str(e)[:240]})
    def transcribe(self, body):
        url = body.get("audio_url") or body.get("media_url")
        src = os.path.join(MEDIA, "src-"+hashlib.sha256(url.encode()).hexdigest()[:24]+".mp4"); wav = src + ".wav"
        try:
            (os.path.exists(src) and os.path.getsize(src)>10000) or fetch(url, src)
            subprocess.run(["ffmpeg","-v","error","-y","-threads","2","-i",src,"-vn","-ac","1","-ar","16000",wav],
                           check=True, timeout=100)
            import numpy as np
            raw = subprocess.run(["ffmpeg","-v","error","-threads","2","-i",wav,"-f","f32le","-ac","1","-ar","16000","-"],
                                 check=True, timeout=100, capture_output=True).stdout
            audio = np.frombuffer(raw, dtype=np.float32).copy(); del raw
            for vad in (True, False):
                segments, info = model().transcribe(audio, vad_filter=vad, beam_size=1, language="en")
                segs = [{"start": round(s.start,2), "end": round(s.end,2), "text": s.text.strip()}
                        for s in segments if s.text.strip()]
                if segs: break
            if not segs: return self.send_json(422, {"error": "no speech found"})
            self.send_json(200, {"language": info.language,
                                 "provider": f"faster-whisper-{MODEL_NAME}", "segments": segs})
        finally:
            cleanup(wav)
    def render(self, body):
        start, end = float(body["start_seconds"]), float(body["end_seconds"]); url = body["media_url"]
        src = os.path.join(MEDIA, "src-"+hashlib.sha256(url.encode()).hexdigest()[:24]+".mp4")
        clip_id = re.sub(r"[^\w\-]", "", str(body.get("clip_id") or uuid.uuid4().hex))
        out_name = f"clip-{clip_id}.mp4"; out = os.path.join(MEDIA, out_name)
        srt = None
        try:
            (os.path.exists(src) and os.path.getsize(src)>10000) or fetch(url, src)
            caps = body.get("captions") or []
            vf = ("fps=8,scale=270:480:force_original_aspect_ratio=increase,crop=270:480" if end-start>35 else f"fps=24,scale={RENDER_W}:{RENDER_H}:force_original_aspect_ratio=increase,crop={RENDER_W}:{RENDER_H}")
            if caps:
                srt = os.path.join(MEDIA, f"cap-{clip_id}.srt")
                with open(srt, "w") as f:
                    for i, c in enumerate(caps, 1):
                        f.write(f"{i}\n{srt_time(float(c['start']))} --> {srt_time(float(c['end']))}\n{c['text']}\n\n")
                vf += f",subtitles={srt}:force_style='FontSize=16,Alignment=2,MarginV=40,Bold=1'"
            subprocess.run(["ffmpeg","-v","error","-y","-threads","2","-ss",str(start),"-i",src,
                            "-t",str(end-start),"-vf",vf,"-c:v","libx264","-preset","ultrafast","-x264-params","ref=1:bframes=0:scenecut=0:rc-lookahead=0","-crf",("34" if end-start>35 else "28"),"-crf",("34" if end-start>35 else "28"),
                            "-c:a","aac","-movflags","+faststart",out], check=True, timeout=260)
            thumb_name = f"clip-{clip_id}.jpg"; thumb = os.path.join(MEDIA, thumb_name)
            subprocess.run(["ffmpeg","-v","error","-y","-threads","2","-ss","1","-i",out,"-frames:v","1",thumb],
                           check=False, timeout=30)
            host = self.headers.get("Host", "")
            base = PUBLIC or (f"http://{host}" if host.startswith(("127.", "localhost")) else f"https://{host}")
            self.send_json(200, {"url": f"{base}/media/{out_name}",
                                 "thumbnail_url": f"{base}/media/{thumb_name}" if os.path.isfile(thumb) else None,
                                 "width": RENDER_W, "height": RENDER_H,
                                 "duration_seconds": round(end-start,2), "bytes": os.path.getsize(out)})
        finally:
            cleanup(*([srt] if srt else []))

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8791"))), H).serve_forever()
