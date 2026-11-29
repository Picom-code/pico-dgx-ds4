"""glm53f vision encoder: GLM-5.3-Flash's ViT + merger (Glm5NextVisionModel) as a side process.

It turns images into the LLM's embedding rows for an image span using HuggingFace transformers'
Glm5NextImageProcessor + Glm5NextVisionModel so preprocessing, smart_resize, 2D RoPE, spatial
2x2 downsample, and SwiGLU merger match the checkpoint exactly.

Every row of the span is returned (bf16, 4096 wide): one row per merged vision token (the
delimiters <|begin_of_image|> and <|end_of_image|> are ordinary vocabulary tokens emitted around
the <|image|> span by the chat template). The engine overlays these rows in place of the <|image|>
token embeddings during prefill.

Protocol (TCP, 127.0.0.1 only):
  request = u32 len, JSON {"images": [record, ...], "max_rows": N}
            or {"videos": [record, ...], "frame_budget": N}
  reply   = u32 len, JSON {"ok", "error", "images": [{rows, hash, grid, ms, bytes, ...}]},
            u64 len, bf16 rows of every image in order ([total_rows, 4096]).
"""

import argparse
import base64
import hashlib
import io
import ipaddress
import json
import os
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections import OrderedDict
from pathlib import Path

import torch
from PIL import Image

Image.MAX_IMAGE_PIXELS = 40_000_000  # refuse decompression bombs

p = argparse.ArgumentParser()
p.add_argument("--model", default="/model")
p.add_argument("--host", default="127.0.0.1")
p.add_argument("--port", type=int, default=18950)
p.add_argument("--max-images", type=int, default=100)
p.add_argument("--max-rows", type=int, default=40000)
p.add_argument("--max-bytes", type=int, default=32 << 20)
p.add_argument("--max-video-bytes", type=int, default=128 << 20)
p.add_argument("--video-timeout-s", type=float, default=60)
p.add_argument("--idle-unload-s", type=float, default=0)
p.add_argument("--cache-mb", type=int, default=1024)
a = p.parse_args()

_model = None
_processor = None
_merge_size = 2
_out_dim = 4096
_lock = threading.Lock()
_video_lock = threading.Lock()
_last = time.time()

_cache = OrderedDict()
_cache_bytes = 0


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


class MediaError(ValueError):
    """A request-level media error returned to the client (HTTP 400)."""


class TooManyRows(ValueError):
    """The images of one request take more rows than the cap (reply code: too_many_rows)."""


def _load_processor():
    global _processor, _merge_size, _out_dim
    if _processor is not None:
        return _processor
    cfg_path = os.path.join(a.model, "config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
        vc = cfg.get("vision_config") or {}
        _merge_size = int(vc.get("spatial_merge_size", 2))
        _out_dim = int(vc.get("out_hidden_size", 4096))
    proc_path = os.path.join(a.model, "processor_config.json")
    ip_cfg = {}
    if os.path.exists(proc_path):
        ip_cfg = json.load(open(proc_path)).get("image_processor") or {}
        ip_cfg = {k: v for k, v in ip_cfg.items() if k != "image_processor_type"}
    try:
        from transformers.models.glm5_next.image_processing_pil_glm5_next import (
            Glm5NextImageProcessorPil as _ProcCls,
        )
    except ImportError:
        from transformers.models.glm5_next.image_processing_glm5_next import (
            Glm5NextImageProcessor as _ProcCls,
        )
    _processor = _ProcCls(**ip_cfg)
    return _processor


def load():
    """Load Glm5NextVisionModel (BF16 on GPU) from vision.safetensors or sharded checkpoint."""
    global _model, _merge_size, _out_dim
    if _model is not None:
        return _model
    t0 = time.time()
    _load_processor()
    cfg = json.load(open(os.path.join(a.model, "config.json")))
    vc_dict = cfg["vision_config"]
    _merge_size = int(vc_dict.get("spatial_merge_size", 2))
    _out_dim = int(vc_dict.get("out_hidden_size", 4096))

    from safetensors import safe_open
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel

    vcfg = Glm5NextVisionConfig(**vc_dict)
    vcfg._attn_implementation = os.environ.get("GLM53_VISION_ATTN", "sdpa")
    # Instantiate on CPU (not meta+to_empty!) so non-persistent buffers like rotary_pos_emb.inv_freq
    # are properly initialized before loading state_dict.
    vit = Glm5NextVisionModel(vcfg)

    sd = {}
    single = os.path.join(a.model, "vision.safetensors")
    if os.path.exists(single):
        with safe_open(single, framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
    else:
        idx_path = os.path.join(a.model, "model.safetensors.index.json")
        idx = json.load(open(idx_path))["weight_map"]
        by_file = {}
        for k, fn in idx.items():
            if k.startswith("model.visual."):
                by_file.setdefault(fn, []).append(k)
        for fn, keys in sorted(by_file.items()):
            with safe_open(os.path.join(a.model, fn), framework="pt", device="cpu") as f:
                for k in keys:
                    sd[k[len("model.visual."):]] = f.get_tensor(k)

    missing, unexpected = vit.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    vit = vit.to(device="cuda", dtype=torch.bfloat16).eval()
    torch.cuda.synchronize()
    _model = vit
    log(f"loaded glm5_next_vision ({len(sd)} tensors, dim={_out_dim}, attn={vcfg._attn_implementation}) "
        f"in {time.time() - t0:.2f} s")
    # Warm up CUDA/SDPA kernels on a tiny 112x112 synthetic image while GPU is idle at startup
    # so the first user image request runs at steady-state (~150 ms) instead of paying JIT cost.
    try:
        t_w = time.time()
        buf = io.BytesIO()
        Image.new("RGB", (112, 112), (0, 0, 0)).save(buf, format="PNG")
        pv, gthw, n_rows, _ = measure(buf.getvalue())
        with torch.inference_mode():
            _ = vit(pv.to("cuda", dtype=torch.bfloat16), grid_thw=gthw.to("cuda")).pooler_output
        torch.cuda.synchronize()
        log(f"warmed glm5_next_vision ({n_rows} rows) in {time.time() - t_w:.2f} s")
    except Exception as e:  # noqa: BLE001
        log("warmup skipped:", repr(e))
    return _model


def _check_public_url(url):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise MediaError("invalid url")
    infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    for _, _, _, _, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise MediaError("refusing private network url")


def _load_image_bytes(record):
    if not isinstance(record, dict):
        raise MediaError("image record must be an object")
    if record.get("data"):
        return base64.b64decode(record["data"])
    src = record.get("source")
    if isinstance(src, dict) and src.get("data"):
        return base64.b64decode(src["data"])
    url = record.get("url") or (src.get("url") if isinstance(src, dict) else None)
    if isinstance(url, str) and url.startswith("data:"):
        if "," not in url:
            raise MediaError("malformed data URL")
        return base64.b64decode(url.split(",", 1)[1])
    raise MediaError("missing image data")


def fetch(record, limit=None, kind="image"):
    limit = a.max_bytes if limit is None else limit
    if isinstance(record, dict):
        url = record.get("url")
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            _check_public_url(url)
            req = urllib.request.Request(url, headers={"User-Agent": "glm53f-vision/1"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read(limit + 1)
            if len(raw) > limit:
                raise MediaError("%s larger than %d bytes" % (kind, limit))
            return raw
        if isinstance(url, str) and url and not url.startswith("data:"):
            raise MediaError("%s url must be a data: URL or http(s)" % kind)
        src = record.get("source")
        if isinstance(src, dict) and src.get("url") and not src.get("data"):
            return fetch({"url": src["url"]}, limit, kind)
    raw = _load_image_bytes(record)
    if len(raw) > limit:
        raise MediaError("%s larger than %d bytes" % (kind, limit))
    return raw


def fetch_video(record):
    from urllib.error import HTTPError

    try:
        return fetch(record, a.max_video_bytes, "video")
    except MediaError:
        raise
    except HTTPError as e:
        raise MediaError("could not fetch the video: the server answered HTTP %d" % e.code) from e
    except Exception as e:  # noqa: BLE001
        log("video fetch failed:", repr(e))
        url = record.get("url") or (record.get("source") or {}).get("url") if isinstance(record, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            raise MediaError("could not fetch the video from its URL") from e
        raise MediaError("the video data is not valid base64") from e


def decode_videos(req):
    videos = req.get("videos")
    budget = req.get("frame_budget", a.max_images)
    if not isinstance(budget, int) or isinstance(budget, bool) or not 1 <= budget <= a.max_images:
        raise MediaError("invalid video frame budget")
    if not isinstance(videos, list) or not 1 <= len(videos) <= budget:
        raise MediaError("not enough frame budget for the videos")
    results = []
    with _video_lock:
        for record in videos:
            count = record.get("max_frames", 32)
            if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= a.max_images:
                raise MediaError("max_frames must be an integer between 1 and %d" % a.max_images)
            count = min(count, budget // len(videos))
            raw = fetch_video(record)
            with tempfile.TemporaryDirectory(prefix="vision-video-") as tmp:
                clip = Path(tmp) / "clip"
                clip.write_bytes(raw)
                try:
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).with_name("video_frames.py")),
                         str(clip), "--max-frames", str(count)],
                        capture_output=True, timeout=a.video_timeout_s, check=False,
                    )
                except subprocess.TimeoutExpired as e:
                    raise MediaError("video decoding timed out") from e
            if result.stderr.strip():
                log("video decoder stderr:", result.stderr[-400:].decode(errors="replace").strip())
            try:
                decoded = json.loads(result.stdout)
            except (ValueError, UnicodeError):
                decoded = None
            if not isinstance(decoded, dict) or result.returncode or not decoded.get("ok"):
                said = decoded.get("error") if isinstance(decoded, dict) else None
                if not isinstance(said, str) or not said or result.returncode not in (0, 1):
                    log("video decoder failed: exit %s, %d B of output" % (result.returncode, len(result.stdout)))
                    said = "not a readable video"
                raise MediaError(said)
            if not isinstance(decoded.get("duration"), (int, float)) or not isinstance(decoded.get("frames"), list):
                raise MediaError("not a readable video")
            results.append({"duration": decoded["duration"], "frames": decoded["frames"]})
    return results


def measure(raw):
    """Preprocess an image and return (pixel_values, grid_thw, n_rows, grid_tuple)."""
    proc = _load_processor()
    img = Image.open(io.BytesIO(raw))
    img.load()
    if img.mode != "RGB":
        img = img.convert("RGB")
    batch = proc(images=img, return_tensors="pt")
    pv = batch["pixel_values"]
    gthw = batch["image_grid_thw"]  # [1, 3] = (t, h, w)
    t, h, w = [int(v) for v in gthw[0].tolist()]
    n_llm_h = h // _merge_size
    n_llm_w = w // _merge_size
    n_rows = t * n_llm_h * n_llm_w
    return pv, gthw, n_rows, (h, w, n_llm_h, n_llm_w)


@torch.inference_mode()
def encode(pixel_values, grid_thw, n_rows, grid):
    vit = load()
    out = vit(pixel_values.to("cuda", dtype=torch.bfloat16), grid_thw=grid_thw.to("cuda")).pooler_output
    assert out.shape == (n_rows, _out_dim), (out.shape, (n_rows, _out_dim))
    return out.to(torch.bfloat16).contiguous(), grid


def row_limit(req):
    limit = a.max_rows
    asked = req.get("max_rows")
    if isinstance(asked, int) and not isinstance(asked, bool) and asked > 0:
        limit = min(limit, asked)
    return limit


def handle(req):
    global _cache_bytes
    recs = req.get("images") or []
    if not recs or len(recs) > a.max_images:
        raise ValueError("between 1 and %d images per request" % a.max_images)
    limit, total = row_limit(req), 0
    out, blobs = [], []
    with _lock:
        for k, r in enumerate(recs, 1):
            raw = fetch(r)
            key = hashlib.sha256(raw).digest()
            hit = _cache.get(key)
            if hit is not None:
                total += hit["rows"]
                if total > limit:
                    raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                      % (limit, k, len(recs), total))
                _cache.move_to_end(key)
                blobs.append(hit["blob"])
                out.append({"rows": hit["rows"], "hash": hit["hash"], "grid": hit["grid"], "ms": 0.0,
                            "bytes": len(raw), "cached": True})
                log(f"image {len(raw)} B -> {hit['grid'][2]}x{hit['grid'][3]} tokens ({hit['rows']} rows) cached "
                    f"[{len(_cache)} images, {_cache_bytes / 2**20:.0f} MiB]")
                continue
            t0 = time.time()
            pv, gthw, n_rows, grid = measure(raw)
            total += n_rows
            if total > limit:
                raise TooManyRows("at most %d image tokens per request; the first %d of %d images already take %d"
                                  % (limit, k, len(recs), total))
            span, g = encode(pv, gthw, n_rows, grid)
            assert span.shape[0] == n_rows, (span.shape, n_rows)
            torch.cuda.synchronize()
            ms = 1e3 * (time.time() - t0)
            blob = span.view(torch.int16).cpu().numpy().tobytes()
            blobs.append(blob)
            h_u64 = int.from_bytes(key[:8], "little")
            out.append({"rows": span.shape[0], "hash": h_u64, "grid": g, "ms": round(ms, 1),
                        "bytes": len(raw)})
            log(f"image {len(raw)} B -> {g[2]}x{g[3]} tokens ({span.shape[0]} rows) in {ms:.0f} ms")
            if a.cache_mb > 0 and key not in _cache and len(blob) <= (a.cache_mb << 20):
                _cache[key] = {"rows": span.shape[0], "hash": h_u64, "grid": g, "blob": blob}
                _cache_bytes += len(blob)
                while _cache_bytes > (a.cache_mb << 20) and _cache:
                    _, evicted = _cache.popitem(last=False)
                    _cache_bytes -= len(evicted["blob"])
    return out, b"".join(blobs)


def recv_exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(min(1 << 20, n - len(b)))
        if not c:
            raise ConnectionError("closed")
        b += c
    return bytes(b)


class H(socketserver.BaseRequestHandler):
    def handle(self):
        global _last
        s = self.request
        while True:
            try:
                (n,) = struct.unpack("<I", recv_exact(s, 4))
            except ConnectionError:
                return
            if n > (256 << 20):
                return
            try:
                req = json.loads(recv_exact(s, n))
                if "videos" in req:
                    try:
                        hdr, data = {"ok": True, "videos": decode_videos(req)}, b""
                    except MediaError:
                        raise
                    except Exception as e:  # noqa: BLE001
                        log("video error:", repr(e))
                        raise MediaError("the video could not be processed") from e
                else:
                    imgs, data = handle(req)
                    hdr = {"ok": True, "images": imgs}
            except Exception as e:  # noqa: BLE001
                log("error:", repr(e))
                hdr, data = {"ok": False, "error": str(e)[:500]}, b""
                if isinstance(e, TooManyRows):
                    hdr["code"] = "too_many_rows"
            _last = time.time()
            j = json.dumps(hdr).encode()
            s.sendall(struct.pack("<I", len(j)) + j + struct.pack("<Q", len(data)) + data)


class S(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def unloader():
    global _model
    while a.idle_unload_s > 0:
        time.sleep(30)
        with _lock:
            if _model is not None and time.time() - _last > a.idle_unload_s:
                _model = None
                torch.cuda.empty_cache()
                log("idle: weights unloaded")


if __name__ == "__main__":
    if os.environ.get("VISION_PRELOAD", "0") == "1":
        load()
    threading.Thread(target=unloader, daemon=True).start()
    srv = S((a.host, a.port), H)
    log(f"listening on {a.host}:{a.port}; image cache {a.cache_mb} MiB" if a.cache_mb > 0
        else f"listening on {a.host}:{a.port}; image cache off")
    srv.serve_forever()
