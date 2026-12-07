import base64
import contextlib
import http.server
import io
import json
import shutil
import subprocess
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

_PAGES = Path(__file__).parent
_POLL_SECONDS = 0.05
_MAX_POLLS = int(6 * 3600 / _POLL_SECONDS)


class _OneShotServer(http.server.HTTPServer):
    page: bytes = b""
    result: Optional[Dict[str, Any]] = None


class _Handler(http.server.BaseHTTPRequestHandler):
    server: _OneShotServer

    def do_GET(self) -> None:
        assert self.path, "request path must be set"
        body = self.server.page
        assert body, "page must be set before serving"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        assert self.headers.get("Content-Length") is not None, "POST needs a Content-Length"
        n = int(self.headers["Content-Length"])
        assert n >= 0, "Content-Length must be non-negative"
        self.server.result = json.loads(self.rfile.read(n))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *_args: Any) -> None:
        return


def wsl2_ip() -> str:
    try:
        out = subprocess.check_output(["hostname", "-I"], text=True).strip()
        ip = out.split()[0]
    except Exception:
        return "127.0.0.1"
    assert isinstance(ip, str)
    return ip if ip else "127.0.0.1"


def open_browser(url: str) -> None:
    # From WSL, powershell.exe / cmd.exe open the URL in the Windows browser.
    assert " " not in url, "url must not contain spaces"
    assert url.startswith("http"), "url must be http(s)"
    for cmd in (["powershell.exe", "-Command", f'Start-Process "{url}"'], ["cmd.exe", "/c", "start", url]):
        if shutil.which(cmd[0]):
            try:
                subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except Exception:
                pass
    with contextlib.suppress(Exception):
        webbrowser.open(url)


def web_server(html: str) -> Dict[str, Any]:
    assert isinstance(html, str), "html must be text"
    assert html, "html must be non-empty"
    # Bind to all interfaces so a Windows browser can reach WSL2 via its IP.
    srv = _OneShotServer(("0.0.0.0", 0), _Handler)
    srv.page = html.encode()
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    url = f"http://{wsl2_ip()}:{srv.server_address[1]}"
    print(f"  Open in browser → {url}")
    open_browser(url)

    for _ in range(_MAX_POLLS):
        if srv.result is not None:
            break
        time.sleep(_POLL_SECONDS)
    srv.shutdown()
    if srv.result is None:
        raise SystemExit("Timed out waiting for the browser selection.")
    return srv.result


def img_to_b64(pil_img: Image.Image, max_side: int = 1600, quality: int = 82) -> Tuple[str, float]:
    assert max_side > 0, "max_side must be positive"
    assert 0 < quality <= 100, "quality must be in (0, 100]"
    w, h = pil_img.size
    scale = min(1.0, max_side / w, max_side / h)
    dw, dh = max(1, round(w * scale)), max(1, round(h * scale))
    disp = pil_img.resize((dw, dh), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    disp.save(buf, "JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode(), scale


def crop_page(image: Image.Image, crop_w: int, crop_h: int, title: str) -> str:
    assert crop_w > 0 and crop_h > 0, "crop size must be positive"
    assert title, "title must be non-empty"
    ow, oh = image.size
    b64, scale = img_to_b64(image)
    template = (_PAGES / "crop_page.html").read_text(encoding="utf-8")
    return template.format(title=title, crop_w=crop_w, crop_h=crop_h, scale=scale, ow=ow, oh=oh,
                           dcw=max(1, round(crop_w * scale)), dch=max(1, round(crop_h * scale)), b64=b64)


def bbox_page(image: Image.Image, label: str) -> str:
    assert label, "label must be non-empty"
    assert image.width > 0 and image.height > 0, "image must be non-empty"
    ow, oh = image.size
    b64, scale = img_to_b64(image, max_side=1200)
    template = (_PAGES / "bbox_page.html").read_text(encoding="utf-8")
    return template.format(label=label, scale=scale, ow=ow, oh=oh, b64=b64)


def web_select_crop(image: Image.Image, crop_w: int, crop_h: int, title: str) -> List[int]:
    assert crop_w > 0 and crop_h > 0, "crop size must be positive"
    crop = web_server(crop_page(image, crop_w, crop_h, title))["crop"]
    assert len(crop) == 4, "browser must return [x0, y0, x1, y1]"
    print(f"  Crop: {crop}")
    return crop


def web_select_bboxes(image: Image.Image, label: str = "support") -> List[List[int]]:
    assert label, "label must be non-empty"
    bboxes = web_server(bbox_page(image, label))["bboxes"]
    assert isinstance(bboxes, list), "browser must return a list of boxes"
    print(f"  {label} bboxes: {bboxes}")
    return bboxes
