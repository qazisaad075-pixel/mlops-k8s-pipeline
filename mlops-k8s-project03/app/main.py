import os
import socket
import joblib
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="AIOps Kubernetes Cluster Health Predictor", version="5.0.0")
model = joblib.load("aiops_model.joblib")
STATUS_LABELS = ["Healthy", "Degraded Warning", "Critical Crash Risk"]

class TelemetryInput(BaseModel):
    cpu_usage: float
    memory_usage: float
    latency_ms: float
    pod_restarts: int

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AIOps Sentinel | K8s Failure Predictor</title>
  <style>
    :root {
      --bg: #090d16;
      --card: #111827;
      --card-alt: #1f2937;
      --border: rgba(255, 255, 255, 0.1);
      --text: #f9fafb;
      --muted: #9ca3af;
      --green: #10b981;
      --amber: #f59e0b;
      --red: #ef4444;
      --blue: #3b82f6;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
    body {
      background: radial-gradient(circle at top left, #172554 0%, var(--bg) 50%);
      color: var(--text); min-height: 100vh; padding: 24px;
    }
    .wrap { max-width: 1160px; margin: 0 auto; }
    .header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 14px; background: rgba(17, 24, 39, 0.9); border: 1px solid var(--border);
      padding: 18px 24px; border-radius: 16px; margin-bottom: 24px;
    }
    .header h1 { font-size: 20px; font-weight: 700; }
    .header p { font-size: 13px; color: var(--muted); margin-top: 2px; }
    .badges { display: flex; gap: 8px; flex-wrap: wrap; }
    .badge {
      padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
      background: var(--card-alt); border: 1px solid var(--border); color: #e5e7eb;
    }
    .layout { display: grid; grid-template-columns: 1fr 1.2fr; gap: 24px; }
    @media (max-width: 880px) { .layout { grid-template-columns: 1fr; } }
    .panel {
      background: rgba(17, 24, 39, 0.92); border: 1px solid var(--border);
      border-radius: 18px; padding: 24px; box-shadow: 0 20px 35px rgba(0,0,0,0.4);
    }
    .sec-title { font-size: 13px; text-transform: uppercase; letter-spacing: 0.7px; color: var(--muted); font-weight: 700; margin-bottom: 16px; }
    .scenarios { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 22px; }
    .sc-btn {
      background: var(--card-alt); border: 1px solid var(--border); color: var(--text);
      padding: 10px 8px; border-radius: 12px; cursor: pointer; font-size: 12.5px; font-weight: 600; transition: 0.2s;
    }
    .sc-btn small { display: block; font-size: 11px; color: var(--muted); font-weight: 400; margin-top: 3px; }
    .sc-btn:hover { border-color: var(--blue); transform: translateY(-1px); }
    .control { margin-bottom: 18px; }
    .control-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; font-size: 13.5px; }
    .val-box {
      width: 76px; padding: 5px 8px; border-radius: 8px; border: 1px solid var(--border);
      background: #090d16; color: #60a5fa; font-weight: 700; text-align: right;
    }
    input[type="range"] { width: 100%; accent-color: var(--blue); cursor: pointer; }
    .run-btn {
      width: 100%; padding: 14px; border: none; border-radius: 12px; margin-top: 6px;
      background: linear-gradient(90deg, #2563eb, #0891b2); color: #fff;
      font-size: 15px; font-weight: 700; cursor: pointer; transition: 0.2s;
    }
    .run-btn:hover { opacity: 0.93; }
    .status-banner {
      padding: 20px; border-radius: 16px; margin-bottom: 20px;
      border: 1px solid var(--border); background: var(--card-alt);
    }
    .status-top { display: flex; justify-content: space-between; align-items: center; gap: 12px; }
    .status-title { font-size: 28px; font-weight: 800; }
    .conf-pill { padding: 6px 12px; border-radius: 10px; font-size: 13px; font-weight: 700; background: rgba(255,255,255,0.08); }
    .action-advice {
      margin-top: 12px; padding: 12px 14px; border-radius: 10px;
      background: rgba(9, 13, 22, 0.65); font-size: 13.5px; line-height: 1.55; color: #e5e7eb;
    }
    .bars { margin-bottom: 20px; }
    .bar-item { margin-bottom: 12px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; }
    .track { width: 100%; height: 10px; background: var(--card-alt); border-radius: 999px; overflow: hidden; }
    .fill { height: 100%; border-radius: 999px; transition: width 0.35s ease; }
    .k8s-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-bottom: 18px; }
    .kpi { background: var(--card-alt); border: 1px solid var(--border); padding: 12px; border-radius: 12px; }
    .kpi span { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .kpi strong { display: block; font-size: 13px; color: #93c5fd; margin-top: 4px; font-family: monospace; word-break: break-all; }
    table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    th { text-align: left; color: var(--muted); padding-bottom: 8px; border-bottom: 1px solid var(--border); }
    td { padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,0.06); }
    .links { margin-top: 14px; display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); }
    .links a { color: #60a5fa; text-decoration: none; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div>
        <h1>AIOps Sentinel — Kubernetes Pod Health & Crash Predictor</h1>
        <p>Real-time infrastructure anomaly detection served across 3 Kubernetes replicas</p>
      </div>
      <div class="badges">
        <span class="badge">Namespace: mlops-prod</span>
        <span class="badge">Stage: __MODEL_STAGE__</span>
        <span class="badge">Engine: RandomForest AIOps</span>
      </div>
    </div>

    <div class="layout">
      <div class="panel">
        <div class="sec-title">1. Simulate Live Pod Telemetry</div>
        <div class="scenarios">
          <button type="button" class="sc-btn" onclick="setScenario(28, 42, 18, 0)">Normal Pod<small>Low Load</small></button>
          <button type="button" class="sc-btn" onclick="setScenario(74, 78, 95, 2)">Traffic Spike<small>High Latency</small></button>
          <button type="button" class="sc-btn" onclick="setScenario(95, 93, 310, 6)">OOM / Crash<small>Critical Risk</small></button>
        </div>

        <div class="control">
          <div class="control-top"><label>CPU Utilization (%)</label><input type="number" id="cpu_n" min="1" max="100" value="28" class="val-box" oninput="sync('cpu', this.value, true)" /></div>
          <input type="range" id="cpu_r" min="1" max="100" value="28" oninput="sync('cpu', this.value, false)" />
        </div>

        <div class="control">
          <div class="control-top"><label>Memory Usage (%)</label><input type="number" id="mem_n" min="1" max="100" value="42" class="val-box" oninput="sync('mem', this.value, true)" /></div>
          <input type="range" id="mem_r" min="1" max="100" value="42" oninput="sync('mem', this.value, false)" />
        </div>

        <div class="control">
          <div class="control-top"><label>API Response Latency (ms)</label><input type="number" id="lat_n" min="1" max="500" value="18" class="val-box" oninput="sync('lat', this.value, true)" /></div>
          <input type="range" id="lat_r" min="1" max="500" value="18" oninput="sync('lat', this.value, false)" />
        </div>

        <div class="control">
          <div class="control-top"><label>Container Restarts (Last 1h)</label><input type="number" id="rst_n" min="0" max="12" value="0" class="val-box" oninput="sync('rst', this.value, true)" /></div>
          <input type="range" id="rst_r" min="0" max="12" value="0" oninput="sync('rst', this.value, false)" />
        </div>

        <button type="button" class="run-btn" onclick="analyzeTelemetry()">Predict Cluster Health</button>

        <div class="links">
          <span>API Docs: <a href="/docs" target="_blank">/docs</a></span>
          <span>Health Check: <a href="/health" target="_blank">/health</a></span>
        </div>
      </div>

      <div class="panel">
        <div class="sec-title">2. AI Risk Assessment & Automated Recommendation</div>

        <div class="status-banner" id="banner">
          <div class="status-top">
            <div>
              <div style="font-size:11px; color:#9ca3af; letter-spacing:0.6px;">PREDICTED CLUSTER STATE</div>
              <div class="status-title" id="statusOut">Healthy</div>
            </div>
            <div class="conf-pill" id="confOut">Confidence: —</div>
          </div>
          <div class="action-advice" id="adviceOut">
            Adjust telemetry sliders or pick a scenario to evaluate Kubernetes pod stability.
          </div>
        </div>

        <div class="bars">
          <div class="bar-item">
            <div class="bar-head"><span>Healthy State</span><span id="p0">0%</span></div>
            <div class="track"><div class="fill" id="b0" style="width:0%; background:#10b981;"></div></div>
          </div>
          <div class="bar-item">
            <div class="bar-head"><span>Degraded Warning</span><span id="p1">0%</span></div>
            <div class="track"><div class="fill" id="b1" style="width:0%; background:#f59e0b;"></div></div>
          </div>
          <div class="bar-item">
            <div class="bar-head"><span>Critical Crash Risk</span><span id="p2">0%</span></div>
            <div class="track"><div class="fill" id="b2" style="width:0%; background:#ef4444;"></div></div>
          </div>
        </div>

        <div class="k8s-grid">
          <div class="kpi"><span>Serving Pod</span><strong id="podOut">—</strong></div>
          <div class="kpi"><span>Inference Time</span><strong id="msOut">—</strong></div>
          <div class="kpi"><span>Checks Run</span><strong id="cntOut">0</strong></div>
        </div>

        <div class="sec-title" style="margin-bottom:10px;">Live Audit Log (Load-Balanced Replicas)</div>
        <table>
          <thead>
            <tr><th>Time</th><th>Diagnosis</th><th>Conf.</th><th>Pod Replica</th></tr>
          </thead>
          <tbody id="logBody">
            <tr><td colspan="4" style="color:#6b7280;">Running initial check...</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    let count = 0;

    function sync(k, v, fromNum) {
      document.getElementById(k + (fromNum ? '_r' : '_n')).value = v;
    }

    function setScenario(cpu, mem, lat, rst) {
      sync('cpu', cpu, true); sync('cpu', cpu, false);
      sync('mem', mem, true); sync('mem', mem, false);
      sync('lat', lat, true); sync('lat', lat, false);
      sync('rst', rst, true); sync('rst', rst, false);
      analyzeTelemetry();
    }

    function getRecommendation(code, cpu, mem, lat, rst) {
      if (code === 0) {
        return `<strong>Action: No intervention needed.</strong> CPU (${cpu}%), RAM (${mem}%), and latency (${lat} ms) are well within SLA thresholds.`;
      } else if (code === 1) {
        return `<strong>Action: Enable Horizontal Pod Autoscaler (HPA).</strong> Elevated resource usage (${cpu}% CPU / ${mem}% RAM) or ${lat} ms latency detected; scale replicas before throttling occurs.`;
      } else {
        return `<strong>Action: Immediate Failover & Memory Limit Increase!</strong> High OOMKill / CrashLoopBackOff probability (${rst} restarts, ${mem}% RAM, ${lat} ms latency). Drain node or trigger rollback.`;
      }
    }

    async function analyzeTelemetry() {
      const cpu = parseFloat(document.getElementById('cpu_n').value);
      const mem = parseFloat(document.getElementById('mem_n').value);
      const lat = parseFloat(document.getElementById('lat_n').value);
      const rst = parseInt(document.getElementById('rst_n').value, 10);

      const t0 = performance.now();
      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ cpu_usage: cpu, memory_usage: mem, latency_ms: lat, pod_restarts: rst })
      });
      const data = await res.json();
      const elapsed = (performance.now() - t0).toFixed(1);

      count++;
      const colors = ['#10b981', '#f59e0b', '#ef4444'];
      const color = colors[data.prediction] || '#10b981';

      document.getElementById('statusOut').innerText = data.status;
      document.getElementById('statusOut').style.color = color;
      document.getElementById('banner').style.borderColor = color;
      document.getElementById('confOut').innerText = 'Confidence: ' + (data.confidence * 100).toFixed(1) + '%';
      document.getElementById('adviceOut').innerHTML = getRecommendation(data.prediction, cpu, mem, lat, rst);
      document.getElementById('podOut').innerText = data.served_by_pod;
      document.getElementById('msOut').innerText = elapsed + ' ms';
      document.getElementById('cntOut').innerText = count;

      data.probabilities.forEach((p, idx) => {
        const pct = (p * 100).toFixed(1) + '%';
        document.getElementById('p' + idx).innerText = pct;
        document.getElementById('b' + idx).style.width = pct;
      });

      const tbody = document.getElementById('logBody');
      if (count === 1) tbody.innerHTML = '';
      const shortPod = data.served_by_pod.split('-').slice(-2).join('-');
      const row = `<tr>
        <td>${new Date().toLocaleTimeString()}</td>
        <td style="color:${color}; font-weight:700;">${data.status}</td>
        <td>${(data.confidence * 100).toFixed(1)}%</td>
        <td style="font-family:monospace; color:#93c5fd;">...-${shortPod}</td>
      </tr>`;
      tbody.insertAdjacentHTML('afterbegin', row);
      if (tbody.children.length > 5) tbody.removeChild(tbody.lastChild);
    }

    window.addEventListener('DOMContentLoaded', analyzeTelemetry);
  </script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE.replace("__MODEL_STAGE__", os.getenv("MODEL_STAGE", "Production"))

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "aiops-k8s-predictor",
        "stage": os.getenv("MODEL_STAGE", "Production"),
        "served_by_pod": socket.gethostname()
    }

@app.post("/predict")
def predict(data: TelemetryInput):
    features = np.array([[data.cpu_usage, data.memory_usage, data.latency_ms, data.pod_restarts]])
    pred = int(model.predict(features)[0])
    probs = [round(float(x), 4) for x in model.predict_proba(features)[0]]
    return {
        "prediction": pred,
        "status": STATUS_LABELS[pred],
        "confidence": round(max(probs), 4),
        "probabilities": probs,
        "served_by_pod": socket.gethostname()
    }
