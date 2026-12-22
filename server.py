#!/usr/bin/env python3
import hashlib, json, os, re, subprocess, sys, threading, time, urllib.request, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = os.environ["RIFF_TOKEN"]
PUBLIC = os.environ.get("PUBLIC_URL", "").rstrip("/")
ROOT = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(ROOT, "media"); os.makedirs(MEDIA, exist_ok=True)
_model = None; _lock = threading.Lock()

def model():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel("base", device="cpu", compute_type="int8")
    return _model

def fetch(url, dest):
    cache = os.path.join(MEDIA, "cache-" + hashlib.sha256(url.encode()).hexdigest()[:24] + ".mp4")
    if os.path.isfile(cache) and os.path.getsize(cache) > 10000:
        import shutil; shutil.copyfile(cache, dest); return
    last = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36", "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=100) as r, open(dest, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk: break
                    f.write(chunk)
            import shutil; shutil.copyfile(dest, cache); return
        except Exception as e:
            last = e; time.sleep(5 * (attempt + 1))
    raise last

def srt_time(s):
    ms = int(round(s * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/v1/health": return self.send_json(200, {"ok": True})
        m = re.fullmatch(r"/media/([\w.\-]+)", self.path)
        if m:
            p = os.path.join(MEDIA, m.group(1))
            if os.path.isfile(p):
                data = open(p, "rb").read()
                rng = self.headers.get("Range", "")
                start, end = 0, len(data) - 1
                mm = re.match(r"bytes=(\d+)-(\d*)", rng)
                if mm:
                    start = int(mm.group(1)); end = int(mm.group(2)) if mm.group(2) else end
                    end = min(end, len(data) - 1)
                    self.send_response(206); self.send_header("content-range", f"bytes {start}-{end}/{len(data)}")
                else: self.send_response(200)
                self.send_header("content-type", "video/mp4" if p.endswith(".mp4") else "image/jpeg")
                self.send_header("accept-ranges", "bytes")
                self.send_header("content-length", str(end - start + 1)); self.end_headers()
                self.wfile.write(data[start:end+1]); return
        self.send_json(404, {"error": "not found"})
    def do_POST(self):
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self.send_json(403, {"error": "bad token"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
            if self.path == "/v1/transcribe": return self.transcribe(body)
            if self.path == "/v1/render": return self.render(body)
            self.send_json(404, {"error": "unknown endpoint"})
        except Exception as e:
            self.send_json(500, {"error": str(e)[:240]})
    def transcribe(self, body):
        url = body.get("audio_url") or body.get("media_url")
        src = os.path.join(MEDIA, f"src-{uuid.uuid4().hex}.mp4"); fetch(url, src)
        wav = src + ".wav"
        subprocess.run(["ffmpeg","-v","error","-y","-i",src,"-vn","-ac","1","-ar","16000",wav], check=True, timeout=100)
        # faster-whisper 1.2.1 decode_audio() calls av.open(metadata_errors=...),
        # which PyAV 19 rejects. Feed raw float32 samples instead so PyAV is never used.
        import numpy as np
        raw = subprocess.run(["ffmpeg","-v","error","-i",wav,"-f","f32le","-ac","1","-ar","16000","-"],
                             check=True, timeout=100, capture_output=True).stdout
        audio = np.frombuffer(raw, dtype=np.float32).copy()
        segments, info = model().transcribe(audio, vad_filter=True)
        segs = [{"start": round(s.start,2), "end": round(s.end,2), "text": s.text.strip()} for s in segments if s.text.strip()]
        if not segs:
            # VAD classifies singing / some quiet speech as non-speech and returns
            # zero segments (verified on the 213s test source). Retry without it
            # before honestly reporting no speech.
            segments, info = model().transcribe(audio, vad_filter=False)
            segs = [{"start": round(s.start,2), "end": round(s.end,2), "text": s.text.strip()} for s in segments if s.text.strip()]
        if not segs: return self.send_json(422, {"error": "no speech found"})
        self.send_json(200, {"language": info.language, "provider": "faster-whisper-base", "segments": segs})
    def render(self, body):
        start, end = float(body["start_seconds"]), float(body["end_seconds"])
        src = os.path.join(MEDIA, f"src-{uuid.uuid4().hex}.mp4"); fetch(body["media_url"], src)
        clip_id = re.sub(r"[^\w\-]", "", str(body.get("clip_id") or uuid.uuid4().hex))
        out_name = f"clip-{clip_id}.mp4"; out = os.path.join(MEDIA, out_name)
        caps = body.get("captions") or []
        vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
        if caps:
            srt = os.path.join(MEDIA, f"cap-{clip_id}.srt")
            with open(srt, "w") as f:
                for i, c in enumerate(caps, 1):
                    f.write(f"{i}\n{srt_time(float(c['start']))} --> {srt_time(float(c['end']))}\n{c['text']}\n\n")
            vf += f",subtitles={srt}:force_style='FontSize=16,Alignment=2,MarginV=60,Bold=1'"
        subprocess.run(["ffmpeg","-v","error","-y","-ss",str(start),"-i",src,"-t",str(end-start),
                        "-vf",vf,"-c:v","libx264","-preset","veryfast","-crf","23","-c:a","aac","-movflags","+faststart",out],
                       check=True, timeout=110)
        thumb_name = f"clip-{clip_id}.jpg"; thumb = os.path.join(MEDIA, thumb_name)
        subprocess.run(["ffmpeg","-v","error","-y","-ss","1","-i",out,"-frames:v","1",thumb], check=False, timeout=30)
        host = self.headers.get('Host', '')
        base = PUBLIC or (f"http://{host}" if host.startswith(('127.', 'localhost')) else f"https://{host}")
        self.send_json(200, {"url": f"{base}/media/{out_name}",
                             "thumbnail_url": f"{base}/media/{thumb_name}" if os.path.isfile(thumb) else None,
                             "width": 1080, "height": 1920,
                             "duration_seconds": round(end-start,2), "bytes": os.path.getsize(out)})

if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("PORT", "8791"))), H).serve_forever()
