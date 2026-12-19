"""Latency-budget explorer. Stdlib HTTP server + one HTML page; no extra dependencies beyond the `ofa` extra.

    python ofa_transformer/demo/app.py [--host 127.0.0.1] [--port 8000] [--onnx-dir DIR ...]

Shows, for a latency budget in ms, the candidate sub-network with the most parameters whose predicted latency fits,
read from the committed results/ofa/ files. Runs the ONNX subnet only if a matching .onnx file is found in
--onnx-dir (default: runs/ofa_latency_v2/onnx, runs/ofa_latency/onnx; ONNX files are gitignored). Otherwise only
metadata is shown. Accuracy is never shown.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ofa_demo  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>OFA sEMG latency-budget explorer</title>
<style>body{font:15px system-ui;max-width:860px;margin:2em auto;padding:0 1em}pre{background:#f3f3f3;padding:4px}
.warn{background:#fff6e0;border:1px solid #e0c070;padding:.5em 1em}table{border-collapse:collapse}
td,th{border:1px solid #ccc;padding:3px 8px;text-align:right}</style>
<h2>Latency-budget explorer (sEMG gesture sub-networks)</h2>
<div class="warn"><b>Read before quoting anything:</b><ul>__CAVEATS__</ul></div>
<p>Latency budget: <input id="b" type="range" min="__MIN__" max="__MAX__" step="0.01" value="1.0">
<b id="bv"></b> ms (predicted, CPU proxy)</p>
<div id="out"></div><h3>All candidates</h3><div id="all"></div>
<script>
const b=document.getElementById('b'),bv=document.getElementById('bv');
function row(c){return `<tr><td>${c.id}</td><td>${c.tags.join(',')}</td><td>${c.params.toLocaleString('en-US')}</td>
<td>${c.predicted_ms.toFixed(3)}</td><td>${c.measured_ms==null?'n/a (not in table)':c.measured_ms.toFixed(3)}</td></tr>`}
async function go(){bv.textContent=(+b.value).toFixed(2);
 const r=await (await fetch('/api/select?budget='+b.value)).json();let h='';
 if(r.status=='ok'){const c=r.best;h=`<h3>Largest candidate within budget: ${c.id} (${c.tags.join(', ')})</h3>
 <p>Parameters: <b>${c.params.toLocaleString('en-US')}</b>; predicted latency: <b>${c.predicted_ms.toFixed(3)} ms</b>;
 measured latency: ${c.measured_ms==null?'not in the 150-arch table':c.measured_ms.toFixed(3)+' ms (noise '+(100*c.noise_rel).toFixed(0)+'%)'}</p>
 <pre>${JSON.stringify(c.arch)}</pre><p>${r.onnx_status}</p>
 <p>${r.feasible.length} candidate(s) fit; ordered by parameter count, not accuracy.</p>`}
 else{h=`<h3>No candidate fits ${(+b.value).toFixed(2)} ms</h3><p>Fastest candidate: ${r.fastest.id}, predicted
 ${r.fastest.predicted_ms.toFixed(3)} ms, ${r.fastest.params.toLocaleString('en-US')} params.</p>`}
 document.getElementById('out').innerHTML=h}
b.oninput=go;go();
fetch('/api/candidates').then(r=>r.json()).then(cs=>{document.getElementById('all').innerHTML=
'<table><tr><th>id</th><th>tags</th><th>params</th><th>predicted ms</th><th>measured ms</th></tr>'+cs.map(row).join('')+'</table>'});
</script>"""  # noqa: E501


def make_handler(res: dict, onnx_dirs: list[Path]):
    lo, hi = res["table_range_ms"]
    page = (PAGE.replace("__CAVEATS__", "".join(f"<li>{html.escape(c)}</li>" for c in ofa_demo.CAVEATS))
            .replace("__MIN__", f"{lo:.2f}").replace("__MAX__", f"{hi:.2f}"))

    def answer(budget: float) -> dict:
        r = ofa_demo.select(res["candidates"], budget)
        if r["status"] == "ok":
            path = ofa_demo.find_onnx(r["best"], onnx_dirs)
            if path is None:
                r["onnx_status"] = ("No ONNX file for this candidate is available locally (ONNX files are gitignored "
                                    "and none are shipped): only metadata is shown.")
            else:
                try:
                    o = ofa_demo.run_onnx(path, res["space"])
                    r["onnx_status"] = (f"Ran {path.name} on CPU with a synthetic input: output shape "
                                        f"{o['output_shape']}, finite={o['finite']}, local median "
                                        f"{o['local_median_ms']:.3f} ms ({o['note']}).")
                except Exception as e:  # noqa: BLE001 - show the failure in the UI instead of crashing
                    r["onnx_status"] = f"Found {path.name} but could not run it ({type(e).__name__}): metadata only."
        return r

    class H(BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path == "/":
                self._send(page.encode(), "text/html; charset=utf-8")
            elif u.path == "/api/candidates":
                self._send(json.dumps(res["candidates"]).encode(), "application/json")
            elif u.path == "/api/select":
                try:
                    budget = float(parse_qs(u.query).get("budget", ["nan"])[0])
                    self._send(json.dumps(answer(budget)).encode(), "application/json")
                except ValueError as e:
                    self._send(json.dumps({"error": str(e)}).encode(), "application/json", 400)
            else:
                self._send(b"not found", "text/plain", 404)

        def log_message(self, *a):
            pass

    return H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--results", default=str(ofa_demo.RESULTS))
    ap.add_argument("--onnx-dir", action="append", default=None)
    a = ap.parse_args(argv)
    dirs = [Path(d) for d in (a.onnx_dir or [ofa_demo.ROOT / "runs/ofa_latency_v2/onnx",
                                              ofa_demo.ROOT / "runs/ofa_latency/onnx"])]
    res = ofa_demo.load_resources(a.results)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(res, dirs))
    print(f"serving http://{a.host}:{a.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
