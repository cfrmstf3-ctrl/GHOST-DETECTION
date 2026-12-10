"""Fast browser-based reviewer for test_videolar/cvat_duzeltme -> test_videolar/cvat_onayli.

Runs a local HTTP server (http://127.0.0.1:8799) with an HTML5 canvas so there
are zero Qt/Wayland window glitches.

Controls in browser:
  A / Enter  : Approve frame + boxes -> saves to cvat_onayli/
  D / Space  : Skip frame
  2 / 1 / 0  : Select box class (shoplifting / suspicious / normal), then drag on image
  Z          : Undo last box
  X          : Clear all boxes
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2

ROOT = Path("/home/kpojk/Masaüstü/ghost_5060/test_videolar")
SRC = ROOT / "cvat_duzeltme"
DST = ROOT / "cvat_onayli"
ZIP_OUT = ROOT / "cvat_duzeltme_cvat_yolo11.zip"


def build_cvat_zip() -> Path:
    img_dir = SRC / "images"
    lbl_dir = SRC / "labels"
    imgs = sorted(img_dir.glob("*.jpg"))
    with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("obj.names", "normal\nsuspicious\nshoplifting\n")
        zf.writestr("obj.data", "classes = 3\ntrain = data/train.txt\nnames = data/obj.names\nbackup = backup/\n")
        train_lines = []
        for img in imgs:
            lbl = lbl_dir / f"{img.stem}.txt"
            zf.write(img, f"obj_train_data/{img.name}")
            if lbl.is_file():
                zf.write(lbl, f"obj_train_data/{lbl.name}")
            else:
                zf.writestr(f"obj_train_data/{img.stem}.txt", "")
            train_lines.append(f"data/obj_train_data/{img.name}")
        zf.writestr("train.txt", "\n".join(train_lines) + "\n")
    print(f"CVAT_ZIP_HAZIR: {ZIP_OUT} ({len(imgs)} kare)")
    return ZIP_OUT


def _read_norm_boxes(lbl_path: Path) -> list[dict]:
    out = []
    if not lbl_path.is_file():
        return out
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.split()
        if len(parts) < 5:
            continue
        c = int(float(parts[0]))
        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        out.append({"cls": c, "x1": cx - bw / 2, "y1": cy - bh / 2, "x2": cx + bw / 2, "y2": cy + bh / 2})
    return out


def _write_norm_boxes(lbl_path: Path, boxes: list[dict]) -> None:
    lines = []
    for b in boxes:
        c = int(b["cls"])
        x1, x2 = sorted((max(0.0, min(1.0, float(b["x1"]))), max(0.0, min(1.0, float(b["x2"])))))
        y1, y2 = sorted((max(0.0, min(1.0, float(b["y1"]))), max(0.0, min(1.0, float(b["y2"])))))
        bw, bh = x2 - x1, y2 - y1
        if bw < 0.01 or bh < 0.01:
            continue
        lines.append(f"{c} {(x1+x2)/2:.6f} {(y1+y2)/2:.6f} {bw:.6f} {bh:.6f}")
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


HTML = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8"><title>Ghost CVAT Hizli Onay</title>
<style>
body{margin:0;background:#11151c;color:#e6edf3;font-family:system-ui,sans-serif;display:flex;flex-direction:column;align-items:center;padding:12px;}
.bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px;background:#1b222c;padding:8px 12px;border-radius:8px;}
button{padding:7px 12px;border:0;border-radius:6px;cursor:pointer;font-weight:600;color:#fff;}
.ok{background:#238636;} .skip{background:#6e7681;} .clr{background:#8b3a3a;}
.c2{background:#d93025;} .c1{background:#d29922;} .c0{background:#2ea043;}
.active{outline:2px solid #fff;}
#wrap{position:relative;display:inline-block;border:1px solid #30363d;}
canvas{display:block;max-width:92vw;max-height:76vh;cursor:crosshair;}
#info{font-size:13px;color:#9da7b3;margin-top:6px;}
</style></head><body>
<div class="bar">
  <span id="prog">Yukleniyor...</span>
  <button class="ok" onclick="approve()">Onayla (A / Enter)</button>
  <button class="skip" onclick="skip()">Atla (D / Space)</button>
  <button id="b2" class="c2 active" onclick="setCls(2)">2: Hirsizlik</button>
  <button id="b1" class="c1" onclick="setCls(1)">1: Supheli</button>
  <button id="b0" class="c0" onclick="setCls(0)">0: Normal</button>
  <button class="skip" onclick="undo()">Geri Al (Z)</button>
  <button class="clr" onclick="clearBoxes()">Temizle (X)</button>
</div>
<div id="wrap"><canvas id="cv"></canvas></div>
<div id="info">Fare ile surukleyerek kutu cizebilirsin.</div>
<script>
const COLORS={0:'#3fb950',1:'#e3b341',2:'#f85149'};
const NAMES={0:'normal',1:'suspicious',2:'shoplifting'};
let cur=null, boxes=[], cls=2, img=new Image(), drag=null;
const cv=document.getElementById('cv'), ctx=cv.getContext('2d');
function setCls(c){cls=c; [0,1,2].forEach(i=>document.getElementById('b'+i).classList.toggle('active',i===c));}
function draw(){
  ctx.clearRect(0,0,cv.width,cv.height);
  ctx.drawImage(img,0,0,cv.width,cv.height);
  for(const b of boxes){
    const x=b.x1*cv.width,y=b.y1*cv.height,w=(b.x2-b.x1)*cv.width,h=(b.y2-b.y1)*cv.height;
    ctx.strokeStyle=COLORS[b.cls]||'#fff'; ctx.lineWidth=3; ctx.strokeRect(x,y,w,h);
    ctx.fillStyle=COLORS[b.cls]||'#fff'; ctx.font='bold 14px sans-serif';
    ctx.fillText(NAMES[b.cls]||b.cls, x+2, Math.max(15,y-4));
  }
  if(drag){
    ctx.strokeStyle=COLORS[cls]; ctx.lineWidth=2; ctx.setLineDash([6,4]);
    ctx.strokeRect(drag.x0,drag.y0,drag.x1-drag.x0,drag.y1-drag.y0);
    ctx.setLineDash([]);
  }
}
async function loadNext(){
  const r=await fetch('/next'); const d=await r.json();
  if(d.done){document.getElementById('prog').textContent=`TAMAMLANDI! Onayli: ${d.approved} / ${d.total}`; ctx.clearRect(0,0,cv.width,cv.height); cur=null; return;}
  cur=d; boxes=d.boxes||[];
  document.getElementById('prog').textContent=`Kalan: ${d.remaining} | Onayli: ${d.approved}/${d.total} | ${d.name}`;
  img.onload=()=>{cv.width=img.naturalWidth; cv.height=img.naturalHeight; draw();};
  img.src='/img?name='+encodeURIComponent(d.name);
}
async function approve(){
  if(!cur) return;
  await fetch('/approve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:cur.name,boxes})});
  loadNext();
}
async function skip(){
  if(!cur) return;
  await fetch('/skip',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:cur.name})});
  loadNext();
}
function undo(){boxes.pop(); draw();}
function clearBoxes(){boxes=[]; draw();}
function pos(e){const r=cv.getBoundingClientRect(); return {x:(e.clientX-r.left)*(cv.width/r.width), y:(e.clientY-r.top)*(cv.height/r.height)};}
cv.onmousedown=e=>{const p=pos(e); drag={x0:p.x,y0:p.y,x1:p.x,y1:p.y};};
cv.onmousemove=e=>{if(!drag)return; const p=pos(e); drag.x1=p.x; drag.y1=p.y; draw();};
cv.onmouseup=e=>{
  if(!drag) return;
  const x1=Math.min(drag.x0,drag.x1)/cv.width, x2=Math.max(drag.x0,drag.x1)/cv.width;
  const y1=Math.min(drag.y0,drag.y1)/cv.height, y2=Math.max(drag.y0,drag.y1)/cv.height;
  drag=null;
  if(x2-x1>0.015 && y2-y1>0.015) boxes.push({cls,x1,y1,x2,y2});
  draw();
};
window.onkeydown=e=>{
  if(e.key==='a'||e.key==='A'||e.key==='Enter'){e.preventDefault();approve();}
  else if(e.key==='d'||e.key==='D'||e.key===' '){e.preventDefault();skip();}
  else if(e.key==='z'||e.key==='Z'){undo();}
  else if(e.key==='x'||e.key==='X'){clearBoxes();}
  else if(e.key==='0'||e.key==='1'||e.key==='2'){setCls(Number(e.key));}
};
loadNext();
</script></body></html>"""


def run_web(port: int = 8799) -> None:
    (DST / "images").mkdir(parents=True, exist_ok=True)
    (DST / "labels").mkdir(parents=True, exist_ok=True)
    skipped_file = DST / ".skipped.json"
    skipped: set[str] = set(json.loads(skipped_file.read_text())) if skipped_file.is_file() else set()
    all_imgs = sorted((SRC / "images").glob("*.jpg"))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self._send(200, HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if u.path == "/next":
                done_set = {p.name for p in (DST / "images").glob("*.jpg")}
                todo = [p for p in all_imgs if p.name not in done_set and p.name not in skipped]
                if not todo:
                    self._send(200, json.dumps({"done": True, "approved": len(done_set), "total": len(all_imgs)}).encode())
                    return
                p = todo[0]
                boxes = _read_norm_boxes(SRC / "labels" / f"{p.stem}.txt")
                self._send(200, json.dumps({
                    "done": False, "name": p.name, "boxes": boxes,
                    "remaining": len(todo), "approved": len(done_set), "total": len(all_imgs),
                }).encode())
                return
            if u.path == "/img":
                name = parse_qs(u.query).get("name", [""])[0]
                p = (SRC / "images" / Path(name).name)
                if p.is_file():
                    self._send(200, p.read_bytes(), "image/jpeg")
                else:
                    self._send(404, b"not found", "text/plain")
                return
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            name = Path(str(data.get("name", ""))).name
            if self.path == "/approve" and name:
                img_p = SRC / "images" / name
                if img_p.is_file():
                    shutil.copy2(img_p, DST / "images" / name)
                    _write_norm_boxes(DST / "labels" / f"{img_p.stem}.txt", data.get("boxes", []))
                self._send(200, b'{"ok":true}')
                return
            if self.path == "/skip" and name:
                skipped.add(name)
                skipped_file.write_text(json.dumps(sorted(skipped)), encoding="utf-8")
                self._send(200, b'{"ok":true}')
                return
            self._send(400, b'{"ok":false}')

    srv = HTTPServer(("127.0.0.1", port), Handler)
    print(f"TARAYICIDA AC: http://127.0.0.1:{port}  (Durdurmak icin Ctrl+C)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-only", action="store_true")
    parser.add_argument("--port", type=int, default=8799)
    args = parser.parse_args()
    build_cvat_zip()
    if not args.zip_only:
        run_web(port=args.port)


if __name__ == "__main__":
    main()
