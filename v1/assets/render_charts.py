#!/usr/bin/env python3
"""Render high-DPI publication-grade PNG graphics for LocalSpark using headless Chrome."""
from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile

ASSETS = pathlib.Path(__file__).resolve().parent
RESULTS = ASSETS.parent / "results"
CHROME = "/usr/bin/google-chrome"

BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: radial-gradient(1200px 600px at 15% -10%, #162238 0%, #0b1120 55%, #070b14 100%);
  color: #e6edf7;
  font-family: 'Inter', 'SF Pro Display', 'Segoe UI', system-ui, -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
  padding: 26px 34px 22px 34px;
}
.canvas {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.16);
  padding-bottom: 13px;
}
.title-block h1 {
  font-size: 24px;
  font-weight: 800;
  letter-spacing: -0.02em;
  background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 55%, #34d399 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.title-block .sub {
  font-size: 12.5px;
  color: #94a3b8;
  margin-top: 4px;
  font-weight: 500;
}
.badge {
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.02em;
  white-space: nowrap;
  padding: 7px 14px;
  border-radius: 999px;
  background: rgba(56, 189, 248, 0.12);
  border: 1px solid rgba(56, 189, 248, 0.35);
  color: #7dd3fc;
}
.badge.green {
  background: rgba(52, 211, 153, 0.12);
  border-color: rgba(52, 211, 153, 0.38);
  color: #6ee7b7;
}
.card {
  background: linear-gradient(180deg, rgba(22, 33, 55, 0.84) 0%, rgba(15, 23, 42, 0.92) 100%);
  border: 1px solid rgba(148, 163, 184, 0.15);
  border-radius: 14px;
  padding: 16px 20px;
  box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
}
.card-title {
  font-size: 13px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.045em;
  color: #cbd5e1;
  margin-bottom: 10px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}
.pill {
  font-size: 10.8px;
  font-weight: 700;
  white-space: nowrap;
  text-transform: none;
  letter-spacing: 0.01em;
  padding: 3px 10px;
  border-radius: 999px;
  background: rgba(52, 211, 153, 0.16);
  color: #34d399;
  border: 1px solid rgba(52, 211, 153, 0.35);
}
.pill.cyan {
  background: rgba(56, 189, 248, 0.15);
  color: #38bdf8;
  border-color: rgba(56, 189, 248, 0.35);
}
.pill.amber {
  background: rgba(251, 191, 36, 0.15);
  color: #fbbf24;
  border-color: rgba(251, 191, 36, 0.35);
}
.footer {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  font-size: 11px;
  color: #64748b;
  border-top: 1px solid rgba(148, 163, 184, 0.12);
  padding-top: 9px;
  margin-top: auto;
}
.mono { font-family: 'JetBrains Mono', 'Fira Code', ui-monospace, monospace; }
"""


def render_html_to_png(html: str, out_png: pathlib.Path, width: int, height: int) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html)
        html_path = pathlib.Path(tf.name)
    try:
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            f"--screenshot={out_png}",
            f"file://{html_path}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        html_path.unlink(missing_ok=True)


def render_architecture() -> None:
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 800px; overflow: hidden; }}
    .top-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
    .cmp {{ border-radius: 12px; padding: 14px 16px; border: 1px solid rgba(148,163,184,0.16); background: rgba(15,23,42,0.85); }}
    .cmp.highlight {{ border-color: rgba(52,211,153,0.55); background: linear-gradient(180deg, rgba(16,46,56,0.75) 0%, rgba(15,23,42,0.94) 100%); box-shadow: 0 0 28px rgba(52,211,153,0.14); }}
    .cmp h3 {{ font-size: 15px; font-weight: 800; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
    .cmp p {{ font-size: 12px; line-height: 1.46; color: #94a3b8; }}
    .cmp.highlight p {{ color: #cbd5e1; }}
    .tag-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 9px; }}
    .chip {{ font-size: 10.5px; font-weight: 600; padding: 2px 8px; border-radius: 6px; background: rgba(148,163,184,0.12); color: #cbd5e1; }}
    .cmp.highlight .chip {{ background: rgba(52,211,153,0.16); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.28); }}
    .pipe-card {{ flex: 1; display: flex; flex-direction: column; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>LocalSpark: Hybrid GlobalKVTap + Markov-Fused LiteTree Speculator</h1>
          <div class="sub">Zero-base-weight-change, mathematically lossless speculative decoding on DeepSeek-V4.1-Flash-1214 (4x RTX PRO 6000 Blackwell SM120 TP4)</div>
        </div>
        <div class="badge green">100% Frozen Target · Exact Rejection Sampling</div>
      </div>

      <div class="top-grid">
        <div class="cmp">
          <h3>NVIDIA SoloSpec <span class="pill cyan">Upstream Foundation</span></h3>
          <p>Adapts a dense base model via LoRA so shared weights draft and verify (two-pass or one-pass), paired with a LiteTree branching head on SGLang/vLLM.</p>
          <div class="tag-row"><span class="chip">Base-Model LoRA</span><span class="chip">LiteTree Head</span><span class="chip">Dense Targets</span></div>
        </div>
        <div class="cmp">
          <h3>Stock DSpark (1214) <span class="pill amber">Baseline</span></h3>
          <p>Runs an unmodified MTP draft layer + Markov transition head to propose a flat linear chain without global KV cross-attention or tree-specific SM120 fusions.</p>
          <div class="tag-row"><span class="chip">Frozen MTP Head</span><span class="chip">Linear Chain</span><span class="chip">No GlobalKVTap</span></div>
        </div>
        <div class="cmp highlight">
          <h3>LocalSpark (Original) <span class="pill">SM120 TP4 Winner</span></h3>
          <p>Adds a read-only 16-head GlobalKVTap cross-attention bridge into layer-20 global KV (via layer-36 top-512 sparse indices) + online-distilled MTP + 16-node Markov-fused LiteTree + 9 SM120 fusions.</p>
          <div class="tag-row"><span class="chip">GlobalKVTap O-Up</span><span class="chip">Markov-Fused Tree</span><span class="chip">SM120 DSMEM PDL</span></div>
        </div>
      </div>

      <div class="card pipe-card">
        <div class="card-title">
          <span>End-to-End Inference &amp; SM120 Kernel Fusion Pipeline (TP4 PCIe, FP8 KV + CSF MXFP4 Experts)</span>
          <span class="pill cyan">9 Custom Fusions Verified in Rank-0 kernels.safetensors</span>
        </div>
        <svg viewBox="0 0 1200 366" style="width:100%;height:366px;" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="gBlue" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#1e3a5f"/><stop offset="100%" stop-color="#0f1f38"/></linearGradient>
            <linearGradient id="gTeal" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0f3d3e"/><stop offset="100%" stop-color="#0c2630"/></linearGradient>
            <linearGradient id="gCyan" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#113654"/><stop offset="100%" stop-color="#0c1d36"/></linearGradient>
            <linearGradient id="gGreen" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0d3b2e"/><stop offset="100%" stop-color="#0a2420"/></linearGradient>
            <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
            </marker>
            <marker id="arrG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399"/>
            </marker>
          </defs>

          <rect x="14" y="16" width="230" height="202" rx="14" fill="url(#gBlue)" stroke="#38bdf8" stroke-width="1.6"/>
          <text x="30" y="44" fill="#7dd3fc" font-size="13" font-weight="800" letter-spacing="0.04em">1. FROZEN TARGET (40L)</text>
          <text x="30" y="66" fill="#f1f5f9" font-size="12.5" font-weight="600">DeepSeek-V4.1-Flash-1214</text>
          <text x="30" y="90" fill="#94a3b8" font-size="11.5">• 100% frozen weights (MIT)</text>
          <text x="30" y="110" fill="#94a3b8" font-size="11.5">• Sparse-MLA BF16 + FP8 KV</text>
          <text x="30" y="130" fill="#94a3b8" font-size="11.5">• CSF MXFP4 Experts (TP4)</text>
          <text x="30" y="150" fill="#94a3b8" font-size="11.5">• Engram RAM Tables (189 GiB)</text>
          <rect x="28" y="168" width="202" height="32" rx="8" fill="rgba(56,189,248,0.16)" stroke="rgba(56,189,248,0.4)"/>
          <text x="129" y="188" text-anchor="middle" fill="#bae6fd" font-size="10.8" font-weight="700" font-family="monospace">FusedRouterTopK DSMEM+PDL</text>

          <line x1="244" y1="117" x2="284" y2="117" stroke="#38bdf8" stroke-width="2.2" marker-end="url(#arr)"/>

          <rect x="290" y="16" width="230" height="202" rx="14" fill="url(#gTeal)" stroke="#34d399" stroke-width="1.8"/>
          <text x="306" y="44" fill="#6ee7b7" font-size="13" font-weight="800" letter-spacing="0.04em">2. GLOBALKVTAP BRIDGE</text>
          <text x="306" y="66" fill="#f1f5f9" font-size="12.2" font-weight="600">L20 Global KV Cross-Attn</text>
          <text x="306" y="90" fill="#cbd5e1" font-size="11.3">• 16-head, rank-256 in mtp.2</text>
          <text x="306" y="110" fill="#cbd5e1" font-size="11.3">• Reads L20 KV via L36 top-512</text>
          <text x="306" y="130" fill="#cbd5e1" font-size="11.3">• 0 KV VRAM · 0 TP AllReduce</text>
          <text x="306" y="150" fill="#cbd5e1" font-size="11.3">• Zero-init o_up (0 → 0.5375)</text>
          <rect x="304" y="168" width="202" height="32" rx="8" fill="rgba(52,211,153,0.16)" stroke="rgba(52,211,153,0.42)"/>
          <text x="405" y="188" text-anchor="middle" fill="#a7f3d0" font-size="10.4" font-weight="700" font-family="monospace">_global_kv_tap_o_up_epilogue</text>

          <line x1="520" y1="117" x2="560" y2="117" stroke="#34d399" stroke-width="2.2" marker-end="url(#arrG)"/>

          <rect x="566" y="16" width="290" height="202" rx="14" fill="url(#gCyan)" stroke="#38bdf8" stroke-width="1.8"/>
          <text x="582" y="44" fill="#7dd3fc" font-size="13" font-weight="800" letter-spacing="0.04em">3. DISTILLED MTP + LITETREE</text>
          <text x="582" y="66" fill="#f1f5f9" font-size="12.5" font-weight="600">16-Node Depth-8 Markov Tree</text>
          <text x="582" y="90" fill="#cbd5e1" font-size="11.5">• Online-distilled MTP (FP8-E8M0 + NVFP4)</text>
          <text x="582" y="110" fill="#cbd5e1" font-size="11.5">• Joint q_markov EL + CE coupled loss</text>
          <text x="582" y="130" fill="#cbd5e1" font-size="11.5">• Markov-coupled lattice + 17-tensor LiteTree</text>
          <text x="582" y="150" fill="#cbd5e1" font-size="11.5">• Single-pass fused draft collapse + RMSNorm</text>
          <rect x="580" y="168" width="262" height="32" rx="8" fill="rgba(56,189,248,0.16)" stroke="rgba(56,189,248,0.4)"/>
          <text x="711" y="188" text-anchor="middle" fill="#bae6fd" font-size="10.2" font-weight="700" font-family="monospace">_fused_score_and_merge_tree_ancestors</text>

          <line x1="856" y1="117" x2="896" y2="117" stroke="#34d399" stroke-width="2.2" marker-end="url(#arrG)"/>

          <rect x="902" y="16" width="284" height="202" rx="14" fill="url(#gGreen)" stroke="#34d399" stroke-width="1.8"/>
          <text x="918" y="44" fill="#6ee7b7" font-size="13" font-weight="800" letter-spacing="0.04em">4. EXACT FLARE VERIFIER</text>
          <text x="918" y="66" fill="#f1f5f9" font-size="12.5" font-weight="600">Mathematically Lossless Output</text>
          <text x="918" y="90" fill="#cbd5e1" font-size="11.5">• Parallel packed tree verification (W=1..8)</text>
          <text x="918" y="110" fill="#cbd5e1" font-size="11.5">• Vocab-parallel exact rejection sampling</text>
          <text x="918" y="130" fill="#cbd5e1" font-size="11.5">• Target distribution preserved at T=1.0</text>
          <text x="918" y="150" fill="#cbd5e1" font-size="11.5">• Zero cross-rank divergence (4,893 reqs)</text>
          <rect x="916" y="168" width="256" height="32" rx="8" fill="rgba(52,211,153,0.18)" stroke="rgba(52,211,153,0.48)"/>
          <text x="1044" y="188" text-anchor="middle" fill="#a7f3d0" font-size="11" font-weight="700">100% Exact Target Distribution</text>

          <rect x="14" y="238" width="1172" height="112" rx="12" fill="rgba(15,23,42,0.9)" stroke="rgba(148,163,184,0.22)"/>
          <text x="32" y="264" fill="#e2e8f0" font-size="12.2" font-weight="800" letter-spacing="0.05em">SM120 BLACKWELL KERNEL FUSIONS PACKED INTO THE PREPARED FLARE GRAPH CATALOG (135 GRAPHS / RANK)</text>
          <g font-family="monospace" font-size="10.8" font-weight="600">
            <rect x="32" y="278" width="215" height="26" rx="6" fill="rgba(56,189,248,0.14)" stroke="rgba(56,189,248,0.32)"/>
            <text x="139" y="295" text-anchor="middle" fill="#7dd3fc">FusedRouterTopK (DSMEM+PDL)</text>

            <rect x="259" y="278" width="225" height="26" rx="6" fill="rgba(52,211,153,0.14)" stroke="rgba(52,211,153,0.32)"/>
            <text x="371" y="295" text-anchor="middle" fill="#6ee7b7">_pin_hierarchical_tree_newest</text>

            <rect x="496" y="278" width="235" height="26" rx="6" fill="rgba(52,211,153,0.14)" stroke="rgba(52,211,153,0.32)"/>
            <text x="613" y="295" text-anchor="middle" fill="#6ee7b7">_fused_tree_engram_hash_copy</text>

            <rect x="743" y="278" width="210" height="26" rx="6" fill="rgba(56,189,248,0.14)" stroke="rgba(56,189,248,0.32)"/>
            <text x="848" y="295" text-anchor="middle" fill="#7dd3fc">_tree_broadcast_pack/unpack</text>

            <rect x="965" y="278" width="205" height="26" rx="6" fill="rgba(251,191,36,0.14)" stroke="rgba(251,191,36,0.34)"/>
            <text x="1067" y="295" text-anchor="middle" fill="#fcd34d">_final_collapse_rmsnorm</text>

            <rect x="32" y="312" width="250" height="25" rx="6" fill="rgba(52,211,153,0.11)" stroke="rgba(52,211,153,0.28)"/>
            <text x="157" y="329" text-anchor="middle" fill="#a7f3d0">_global_kv_index_gather_term</text>

            <rect x="294" y="312" width="290" height="25" rx="6" fill="rgba(52,211,153,0.11)" stroke="rgba(52,211,153,0.28)"/>
            <text x="439" y="329" text-anchor="middle" fill="#a7f3d0">_global_kv_index_scatter_from_gathered</text>

            <rect x="596" y="312" width="260" height="25" rx="6" fill="rgba(56,189,248,0.11)" stroke="rgba(56,189,248,0.28)"/>
            <text x="726" y="329" text-anchor="middle" fill="#bae6fd">_draft_collapse_and_rmsnorm</text>

            <rect x="868" y="312" width="302" height="25" rx="6" fill="rgba(167,139,250,0.14)" stroke="rgba(167,139,250,0.35)"/>
            <text x="1019" y="329" text-anchor="middle" fill="#ddd6fe">Split-Lagged mHC + PCIe RO=1 AllReduce</text>
          </g>
        </svg>
      </div>

      <div class="footer">
        <span>LocalSpark · Architecture &amp; SM120 kernel stack by Brandon M. Music / Local Inference Lab</span>
        <span>Built on DeepSeek-V4.1-Flash-1214 (MIT), NVIDIA Hyperflare (Apache-2.0), NVLabs SoloSpec (MIT), b12x / FlashInfer (Apache-2.0)</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "localspark_architecture.png", 1280, 800)


def render_tetris_1s() -> None:
    d_off_v4 = [97.8, 93.6, 89.7, 83.9, 80.4, 74.8, 67.8]
    d_off_st = [97.1, 94.1, 89.2, 83.4, 78.1, 66.6, 52.7]
    d_hi_v4 = [93.9, 79.3, 73.7, 75.8, 77.1, 77.8, 70.8]
    d_hi_st = [89.4, 78.6, 68.8, 61.1, 54.1, 54.0, 45.1]
    d_mx_v4 = [93.3, 75.1, 67.1, 69.0, 72.8, 73.6, 68.1]
    d_mx_st = [88.3, 76.4, 65.5, 56.3, 49.2, 47.3, 36.9]

    def poly(vals, x0=52, w=456, y0=252, h=208, ymin=30, ymax=100):
        pts = []
        for i, v in enumerate(vals):
            x = x0 + i * (w / (len(vals) - 1))
            y = y0 - (v - ymin) / (ymax - ymin) * h
            pts.append((x, y, v))
        return pts

    def path_d(pts):
        return " ".join(("M" if i == 0 else "L") + f" {x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(pts))

    p_hi_v4 = poly(d_hi_v4)
    p_hi_st = poly(d_hi_st)
    p_off_v4 = poly(d_off_v4)
    p_off_st = poly(d_off_st)
    p_mx_v4 = poly(d_mx_v4)
    p_mx_st = poly(d_mx_st)

    bars = [
        ("Think-ON High", "1s Burst Best", 1024.11, 998.38, "+25.7 t/s"),
        ("Think-ON High", "1s Burst Med", 1017.10, 978.00, "+39.1 t/s"),
        ("Think-ON High", "Full-Run Med", 729.97, 722.21, "+7.8 t/s"),
        ("Think-OFF", "1s Burst Best", 1003.47, 1007.33, "-3.9 t/s"),
        ("Think-OFF", "Full-Run Best", 957.76, 944.78, "+13.0 t/s"),
    ]
    bar_svg = []
    for idx, (l0, l1, v4v, stv, delta) in enumerate(bars):
        y = 22 + idx * 62
        bar_svg.append(f'<text x="4" y="{y+14}" fill="#e2e8f0" font-size="11.5" font-weight="700">{l0}</text>')
        bar_svg.append(f'<text x="4" y="{y+29}" fill="#94a3b8" font-size="10.5">{l1}</text>')
        x0 = 122.0
        scale = 262.0 / 1080.0
        w_v4 = v4v * scale
        w_st = stv * scale
        bar_svg.append(f'<rect x="{x0}" y="{y}" width="{w_v4:.1f}" height="17" rx="4" fill="url(#barG)"/>')
        bar_svg.append(f'<text x="{x0+w_v4+7:.1f}" y="{y+12.5}" fill="#6ee7b7" font-size="11" font-weight="800" font-family="monospace">{v4v:.1f}</text>')
        bar_svg.append(f'<rect x="{x0}" y="{y+21}" width="{w_st:.1f}" height="14" rx="4" fill="#334155"/>')
        bar_svg.append(f'<text x="{x0+w_st+7:.1f}" y="{y+32}" fill="#94a3b8" font-size="10.5" font-family="monospace">{stv:.1f}</text>')
        d_col = "#34d399" if delta.startswith("+") else "#94a3b8"
        bar_svg.append(f'<text x="556" y="{y+22}" text-anchor="end" fill="{d_col}" font-size="11.5" font-weight="800" font-family="monospace">{delta}</text>')

    grid_svg = []
    for yv in [40, 50, 60, 70, 80, 90, 100]:
        yy = 252 - (yv - 30) / 70.0 * 208
        grid_svg.append(f'<line x1="52" y1="{yy:.1f}" x2="508" y2="{yy:.1f}" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 4"/>')
        grid_svg.append(f'<text x="44" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="10.5" font-family="monospace">{yv}%</text>')
    for i in range(7):
        xx = 52 + i * (456 / 6)
        grid_svg.append(f'<text x="{xx:.1f}" y="274" text-anchor="middle" fill="#cbd5e1" font-size="11.5" font-weight="700" font-family="monospace">d{i+1}</text>')

    dots = []
    for pts, col in [(p_hi_v4, "#34d399"), (p_hi_st, "#64748b"), (p_off_v4, "#38bdf8"), (p_off_st, "#475569"), (p_mx_v4, "#c084fc"), (p_mx_st, "#475569")]:
        for x, y, _ in pts:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}" stroke="#0b1120" stroke-width="1.3"/>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 740px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.03fr 1fr; gap: 16px; flex: 1; }}
    .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
    .kpi {{ background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.16); border-radius: 12px; padding: 12px 15px; }}
    .kpi .k-lbl {{ font-size: 11px; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .k-val {{ font-size: 23px; font-weight: 800; color: #34d399; margin-top: 3px; font-family: 'JetBrains Mono', monospace; }}
    .kpi .k-sub {{ font-size: 11px; color: #cbd5e1; margin-top: 2px; }}
    .legend {{ display: flex; gap: 14px; font-size: 11px; color: #cbd5e1; align-items: center; margin-top: 6px; flex-wrap: wrap; }}
    .sw {{ display: inline-block; width: 12px; height: 4px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>HTML Tetris Coding Peak: 1-Second Burst &amp; Depth-1..7 Acceptance</h1>
          <div class="sub">Identical 5-run benchmark harness (T=1.0, 4x RTX PRO 6000 SM120 TP4, alpha=1.0) · LocalSpark vs Stock DeepSeek-V4.1-Flash-1214</div>
        </div>
        <div class="badge green">Peak 1,024.1 tok/s · -192 µs/step</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">Think-ON High 1s Peak</div><div class="k-val">1,024.1 t/s</div><div class="k-sub">Med 1,017.1 vs 978.0 (+39.1)</div></div>
        <div class="kpi"><div class="k-lbl">Step Time (Think-ON High)</div><div class="k-val">6.757 ms</div><div class="k-sub">vs Stock 6.949 ms (-192 µs)</div></div>
        <div class="kpi"><div class="k-lbl">Depth-7 Acceptance (High)</div><div class="k-val">70.8%</div><div class="k-sub">vs Stock 45.1% (+25.7 pp)</div></div>
        <div class="kpi"><div class="k-lbl">C=30 Tetris Stress (60/60)</div><div class="k-val">4,483 t/s</div><div class="k-sub">OFF 4,483 · High 3,262 t/s</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>1-Second Rolling Burst &amp; Full-Run Throughput (tok/s)</span><span class="pill">5/5 Complete HTML</span></div>
          <svg viewBox="0 0 564 335" style="width:100%;height:335px;">
            <defs><linearGradient id="barG" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0ea5e9"/><stop offset="100%" stop-color="#34d399"/></linearGradient></defs>
            {"".join(bar_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:linear-gradient(90deg,#0ea5e9,#34d399);height:8px;"></i>LocalSpark</span>
            <span><i class="sw" style="background:#334155;height:8px;"></i>Stock 1214 DSpark</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Per-Depth Draft Acceptance Rate (Depth 1 to Depth 7)</span><span class="pill cyan">+15 to +31 pp at d7</span></div>
          <svg viewBox="0 0 572 292" style="width:100%;height:335px;">
            {"".join(grid_svg)}
            <path d="{path_d(p_off_st)}" fill="none" stroke="#64748b" stroke-width="2" stroke-dasharray="5 4"/>
            <path d="{path_d(p_hi_st)}" fill="none" stroke="#64748b" stroke-width="2.2" stroke-dasharray="5 4"/>
            <path d="{path_d(p_mx_st)}" fill="none" stroke="#475569" stroke-width="1.8" stroke-dasharray="2 3"/>
            <path d="{path_d(p_off_v4)}" fill="none" stroke="#38bdf8" stroke-width="2.8"/>
            <path d="{path_d(p_hi_v4)}" fill="none" stroke="#34d399" stroke-width="3.2"/>
            <path d="{path_d(p_mx_v4)}" fill="none" stroke="#c084fc" stroke-width="2.4"/>
            {"".join(dots)}
            <text x="516" y="{p_hi_v4[-1][1]+1:.1f}" fill="#34d399" font-size="11.5" font-weight="800" font-family="monospace">70.8%</text>
            <text x="516" y="{p_off_v4[-1][1]+13:.1f}" fill="#38bdf8" font-size="11" font-weight="700" font-family="monospace">67.8%</text>
            <text x="516" y="{p_off_st[-1][1]+4:.1f}" fill="#94a3b8" font-size="11" font-family="monospace">52.7%</text>
            <text x="516" y="{p_hi_st[-1][1]+4:.1f}" fill="#94a3b8" font-size="11" font-family="monospace">45.1%</text>
            <text x="516" y="{p_mx_st[-1][1]+4:.1f}" fill="#64748b" font-size="10.5" font-family="monospace">36.9%</text>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;"></i>LocalSpark High</span>
            <span><i class="sw" style="background:#38bdf8;"></i>LocalSpark OFF</span>
            <span><i class="sw" style="background:#c084fc;"></i>LocalSpark Max (68.1% d7)</span>
            <span><i class="sw" style="background:#64748b;"></i>Stock 1214 (dashed)</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Think-ON max hits the 16,384-token cap on both builds (0/5 HTML): LocalSpark 1,011.5 best / 979.8 med burst vs Stock 1,035.2 / 993.1 (-197 µs/step, d7 68.1% vs 36.9%)</span>
        <span>Default sampling T=1.0 · Measured live on Flare SM120 TP4</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "tetris_1s_burst.png", 1280, 740)


def render_lossless_gate() -> None:
    bfcl = [
        ("multiple", 94.00, 90.50),
        ("simple_python", 91.00, 92.00),
        ("parallel", 90.50, 89.50),
        ("parallel_multiple", 83.00, 82.00),
        ("live_simple", 79.84, 77.91),
        ("multi_turn_base", 72.50, 70.50),
        ("irrelevance", 68.75, 68.75),
        ("7-Category Mean", 82.80, 81.59),
    ]
    rows = []
    for idx, (cat, v4v, stv) in enumerate(bfcl):
        y = 14 + idx * 43
        is_mean = idx == len(bfcl) - 1
        if is_mean:
            rows.append(f'<line x1="6" y1="{y-6}" x2="544" y2="{y-6}" stroke="rgba(148,163,184,0.28)"/>')
        fw = "800" if is_mean else "600"
        col = "#f8fafc" if is_mean else "#cbd5e1"
        rows.append(f'<text x="8" y="{y+18}" fill="{col}" font-size="11.5" font-weight="{fw}" font-family="monospace">{cat}</text>')
        x0 = 152
        sc = 2.95
        w_v4 = v4v * sc
        w_st = stv * sc
        fill_v4 = "url(#bfclM)" if is_mean else "url(#bfclG)"
        rows.append(f'<rect x="{x0}" y="{y+2}" width="{w_v4:.1f}" height="14" rx="4" fill="{fill_v4}"/>')
        rows.append(f'<text x="{x0+w_v4+6:.1f}" y="{y+13}" fill="#6ee7b7" font-size="10.8" font-weight="800" font-family="monospace">{v4v:.2f}%</text>')
        rows.append(f'<rect x="{x0}" y="{y+19}" width="{w_st:.1f}" height="11" rx="3" fill="#334155"/>')
        rows.append(f'<text x="{x0+w_st+6:.1f}" y="{y+28}" fill="#94a3b8" font-size="10" font-family="monospace">{stv:.2f}%</text>')
        d = 1.20 if is_mean else (v4v - stv)
        d_col = "#34d399" if d > 0 else ("#94a3b8" if d == 0 else "#f87171")
        rows.append(f'<text x="540" y="{y+20}" text-anchor="end" fill="{d_col}" font-size="11" font-weight="700" font-family="monospace">{d:+.2f}</text>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 700px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 16px; flex: 1; }}
    .score-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 11px; margin-top: 6px; }}
    .scard {{ background: rgba(11,17,32,0.8); border: 1px solid rgba(52,211,153,0.28); border-radius: 11px; padding: 11px 14px; }}
    .scard.cyan {{ border-color: rgba(56,189,248,0.3); }}
    .scard .s-top {{ display: flex; justify-content: space-between; align-items: baseline; }}
    .scard .s-name {{ font-size: 12px; font-weight: 700; color: #e2e8f0; }}
    .scard .s-conc {{ font-size: 10.5px; font-weight: 700; color: #7dd3fc; font-family: monospace; }}
    .scard .s-val {{ font-size: 22px; font-weight: 800; color: #34d399; margin: 4px 0 2px; font-family: 'JetBrains Mono', monospace; }}
    .scard.cyan .s-val {{ color: #38bdf8; }}
    .scard .s-det {{ font-size: 10.8px; color: #94a3b8; line-height: 1.35; }}
    .audit-bar {{ margin-top: 10px; background: linear-gradient(90deg, rgba(16,185,129,0.16), rgba(14,165,233,0.16)); border: 1px solid rgba(52,211,153,0.42); border-radius: 10px; padding: 10px 14px; display: flex; justify-content: space-between; align-items: center; gap: 10px; }}
    .audit-bar .a-left {{ font-size: 12px; font-weight: 800; color: #6ee7b7; white-space: nowrap; }}
    .audit-bar .a-right {{ font-size: 11.2px; color: #e2e8f0; font-family: monospace; white-space: nowrap; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Lossless Quality, Tool-Calling &amp; High-Concurrency Stress Verification</h1>
          <div class="sub">All evaluations run at default T=1.0 sampling on 4x RTX PRO 6000 Blackwell (SM120 TP4) with exact target rejection sampling</div>
        </div>
        <div class="badge green">4,893 / 4,893 Requests · 0 Server Errors</div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>BFCL v4 7-Category Gate @ C=30 (T=1.0)</span><span class="pill">82.80% vs 81.59% (+1.20 pp)</span></div>
          <svg viewBox="0 0 550 364" style="width:100%;height:370px;">
            <defs>
              <linearGradient id="bfclG" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0ea5e9"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="bfclM" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#a7f3d0"/></linearGradient>
            </defs>
            {"".join(rows)}
          </svg>
          <div style="font-size:11px;color:#94a3b8;margin-top:6px;">Green/cyan: LocalSpark (0 inference errors, 504s wall) · Slate: Stock DeepSeek-V4.1-Flash-1214 baseline</div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div class="card-title"><span>High-Concurrency Reasoning, Agentic &amp; Vision</span><span class="pill cyan">90/90 Reasoning · 240/240 Agentic</span></div>
            <div class="score-grid">
              <div class="scard"><div class="s-top"><span class="s-name">LAVD Long-Context</span><span class="s-conc">C=30</span></div><div class="s-val">30 / 30</div><div class="s-det">EXACT · 0 trunc · 9,017 avg tok · 125.2 t/s req</div></div>
              <div class="scard"><div class="s-top"><span class="s-name">Estonia Reasoning</span><span class="s-conc">C=30</span></div><div class="s-val">30 / 30</div><div class="s-det">PASS · 0 decoys · 891 avg tok · 111.0 t/s req</div></div>
              <div class="scard"><div class="s-top"><span class="s-name">Hotel Lights Logic</span><span class="s-conc">C=30</span></div><div class="s-val">30 / 30</div><div class="s-det">EXACT · 0 trunc · 7,781 avg tok · 98.1 t/s req</div></div>
              <div class="scard"><div class="s-top"><span class="s-name">Agentic Tool-Call</span><span class="s-conc">C=30</span></div><div class="s-val">240 / 240</div><div class="s-det">100% tool calls · 8 cases incl. streamed edges · 74.4s</div></div>
              <div class="scard cyan"><div class="s-top"><span class="s-name">MMLU-Pro 200</span><span class="s-conc">C=64</span></div><div class="s-val">89.50%</div><div class="s-det">179/200 (CI 84.5–93.0%) · 100% bio/chem/phil/psych</div></div>
              <div class="scard cyan"><div class="s-top"><span class="s-name">Multimodal Vision</span><span class="s-conc">C=1 &amp; C=4</span></div><div class="s-val">8/8 C4</div><div class="s-det">12/13 overall (1024p/2048p/multi-img PASS; 0 errors)</div></div>
            </div>
          </div>
          <div class="audit-bar">
            <span class="a-left">SERVER AUDIT: CLEAN</span>
            <span class="a-right">2,382,484 tok · 0 panics · 0 CUDA errs · 0 rank drift</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Exact target weights remain untouched; Flare performs exact multi-rank speculative rejection sampling at every verification step</span>
        <span>Wilson 95% CI reported for MMLU-Pro 200 · Zero max_tokens truncations across all 290 reasoning &amp; MMLU-Pro items</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "lossless_quality_gate.png", 1280, 700)


def render_training_dynamics() -> None:
    d = json.loads((RESULTS / "training_curves.json").read_text())
    steps = d["mtp_steps"]
    lt = d["litetree_epochs"]

    def smooth(vals, k=5):
        out = []
        for i in range(len(vals)):
            lo = max(0, i - k // 2)
            hi = min(len(vals), i + k // 2 + 1)
            out.append(sum(vals[lo:hi]) / (hi - lo))
        return out

    def make_line(xs, ys, x_min, x_max, y_min, y_max, x0=52, w=452, y0=252, h=208):
        pts = []
        for xv, yv in zip(xs, ys):
            px = x0 + (xv - x_min) / max(x_max - x_min, 1e-9) * w
            py = y0 - (yv - y_min) / max(y_max - y_min, 1e-9) * h
            pts.append((px, py))
        return " ".join(("M" if i == 0 else "L") + f" {px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts)), pts

    xs_m = [p["step"] for p in steps]
    raw_loss = [p["loss"] for p in steps]
    raw_ce = [p["ce"] for p in steps]
    raw_al = [p["accept_len"] for p in steps]

    loss_raw_path, _ = make_line(xs_m, raw_loss, 10, 400, 1.2, 2.6)
    loss_sm_path, _ = make_line(xs_m, smooth(raw_loss, 5), 10, 400, 1.2, 2.6)
    ce_sm_path, _ = make_line(xs_m, smooth(raw_ce, 5), 10, 400, 1.2, 2.6)
    al_raw_path, _ = make_line(xs_m, raw_al, 10, 400, 2.8, 4.4)
    al_sm_path, _ = make_line(xs_m, smooth(raw_al, 5), 10, 400, 2.8, 4.4)

    tap_path, _ = make_line(xs_m, [p["tap_o_up_norm"] for p in steps], 10, 400, 0.0, 0.62, x0=52, w=486, y0=120, h=82)

    xs_lt = [p["epoch"] for p in lt]
    lt_path, lt_pts = make_line(xs_lt, [p["val_al"] for p in lt], 1, 36, 3.65, 3.94, x0=52, w=486, y0=260, h=102)
    stock_y = 260 - (3.7159 - 3.65) / (3.94 - 3.65) * 102
    best_x, best_y = lt_pts[5]

    left_grid = []
    for yv in [1.2, 1.55, 1.9, 2.25, 2.6]:
        yy = 252 - (yv - 1.2) / 1.4 * 208
        left_grid.append(f'<line x1="52" y1="{yy:.1f}" x2="504" y2="{yy:.1f}" stroke="rgba(148,163,184,0.12)" stroke-dasharray="3 4"/>')
        left_grid.append(f'<text x="44" y="{yy+4:.1f}" text-anchor="end" fill="#7dd3fc" font-size="10" font-family="monospace">{yv:.2f}</text>')
    for alv in [2.8, 3.2, 3.6, 4.0, 4.4]:
        yy = 252 - (alv - 2.8) / 1.6 * 208
        left_grid.append(f'<text x="512" y="{yy+4:.1f}" text-anchor="start" fill="#6ee7b7" font-size="10" font-family="monospace">{alv:.1f}</text>')
    for xv in [50, 100, 150, 200, 250, 300, 350, 400]:
        xx = 52 + (xv - 10) / 390.0 * 452
        left_grid.append(f'<text x="{xx:.1f}" y="274" text-anchor="middle" fill="#94a3b8" font-size="10" font-family="monospace">{xv}</text>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 720px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; flex: 1; }}
    .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
    .kpi {{ background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.16); border-radius: 12px; padding: 11px 14px; }}
    .kpi .k-lbl {{ font-size: 11px; color: #94a3b8; font-weight: 600; text-transform: uppercase; }}
    .kpi .k-val {{ font-size: 21px; font-weight: 800; color: #38bdf8; margin-top: 3px; font-family: 'JetBrains Mono', monospace; }}
    .kpi .k-val.g {{ color: #34d399; }}
    .kpi .k-sub {{ font-size: 11px; color: #cbd5e1; margin-top: 2px; }}
    .legend {{ display: flex; gap: 14px; font-size: 11px; color: #cbd5e1; margin-top: 6px; flex-wrap: wrap; }}
    .sw {{ display: inline-block; width: 12px; height: 4px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Online Distillation &amp; LiteTree Training Dynamics (8x B300 SXM)</h1>
          <div class="sub">Joint Markov-coupled Expected-Length + CE loss (DP4xTP2, block_len=8, 400 steps, 44.4 min) + 16-node depth-8 LiteTree optimization</div>
        </div>
        <div class="badge">Peak 193.7 GiB/GPU · Frozen Target Backbone</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">MTP Distillation Wall</div><div class="k-val">44.4 min</div><div class="k-sub">400 steps · 512 units/step</div></div>
        <div class="kpi"><div class="k-lbl">Peak In-Batch AL</div><div class="k-val g">4.20 tok</div><div class="k-sub">Loss 2.52 → 1.83 min (step 380)</div></div>
        <div class="kpi"><div class="k-lbl">GlobalKVTap O-Up Norm</div><div class="k-val">0.5375</div><div class="k-sub">Converged smoothly from 0.035</div></div>
        <div class="kpi"><div class="k-lbl">LiteTree Val AL</div><div class="k-val g">3.8920</div><div class="k-sub">vs Stock 3.7159 (+0.1761, ep 6)</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>MTP + GlobalKVTap Loss &amp; Acceptance (5-Step MA)</span><span class="pill cyan">Cosine LR 5e-5 → 0</span></div>
          <svg viewBox="0 0 564 290" style="width:100%;height:305px;">
            <text x="52" y="28" fill="#7dd3fc" font-size="10" font-weight="700">Loss / CE (left)</text>
            <text x="504" y="28" text-anchor="end" fill="#6ee7b7" font-size="10" font-weight="700">In-Batch AL (right)</text>
            {"".join(left_grid)}
            <path d="{loss_raw_path}" fill="none" stroke="rgba(56,189,248,0.22)" stroke-width="1.3"/>
            <path d="{al_raw_path}" fill="none" stroke="rgba(52,211,153,0.22)" stroke-width="1.3"/>
            <path d="{loss_sm_path}" fill="none" stroke="#38bdf8" stroke-width="2.8"/>
            <path d="{ce_sm_path}" fill="none" stroke="#818cf8" stroke-width="2.1" stroke-dasharray="5 3"/>
            <path d="{al_sm_path}" fill="none" stroke="#34d399" stroke-width="2.8"/>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8;"></i>Total Loss (MA)</span>
            <span><i class="sw" style="background:#818cf8;"></i>CE Loss (MA)</span>
            <span><i class="sw" style="background:#34d399;"></i>In-Batch Accept Len (MA)</span>
            <span style="color:#64748b;">Faint: raw 10-step logs</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>GlobalKVTap Convergence &amp; LiteTree Val AL</span><span class="pill">Best Epoch 6: 3.8920</span></div>
          <svg viewBox="0 0 564 290" style="width:100%;height:305px;">
            <text x="52" y="22" fill="#94a3b8" font-size="10.5" font-weight="700">GlobalKVTap O-up Frobenius Norm (Steps 10–400)</text>
            <line x1="52" y1="38" x2="538" y2="38" stroke="rgba(148,163,184,0.12)"/>
            <line x1="52" y1="120" x2="538" y2="120" stroke="rgba(148,163,184,0.2)"/>
            <text x="44" y="42" text-anchor="end" fill="#64748b" font-size="9.5" font-family="monospace">0.62</text>
            <text x="44" y="123" text-anchor="end" fill="#64748b" font-size="9.5" font-family="monospace">0.00</text>
            <path d="{tap_path}" fill="none" stroke="#fbbf24" stroke-width="2.6"/>
            <text x="534" y="70" text-anchor="end" fill="#fcd34d" font-size="11" font-weight="800" font-family="monospace">Converged: 0.5375</text>

            <text x="52" y="148" fill="#94a3b8" font-size="10.5" font-weight="700">16-Node Depth-8 Markov-Fused LiteTree Validation AL (Epochs 1–36)</text>
            <line x1="52" y1="158" x2="538" y2="158" stroke="rgba(148,163,184,0.12)"/>
            <line x1="52" y1="260" x2="538" y2="260" stroke="rgba(148,163,184,0.2)"/>
            <line x1="52" y1="{stock_y:.1f}" x2="538" y2="{stock_y:.1f}" stroke="#f87171" stroke-width="1.6" stroke-dasharray="5 4"/>
            <text x="534" y="{stock_y-6:.1f}" text-anchor="end" fill="#fca5a5" font-size="10.2" font-weight="700" font-family="monospace">Stock DSpark Val AL: 3.7159</text>
            <path d="{lt_path}" fill="none" stroke="#34d399" stroke-width="2.8"/>
            <circle cx="{best_x:.1f}" cy="{best_y:.1f}" r="5.5" fill="#34d399" stroke="#ffffff" stroke-width="1.8"/>
            <text x="{best_x+12:.1f}" y="{best_y-4:.1f}" fill="#6ee7b7" font-size="11" font-weight="800" font-family="monospace">Best ep 6: 3.8920 (+0.1761)</text>
            <text x="44" y="162" text-anchor="end" fill="#64748b" font-size="9.5" font-family="monospace">3.94</text>
            <text x="44" y="263" text-anchor="end" fill="#64748b" font-size="9.5" font-family="monospace">3.65</text>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#fbbf24;"></i>GlobalKVTap O-up norm</span>
            <span><i class="sw" style="background:#34d399;"></i>LiteTree Val AL</span>
            <span><i class="sw" style="background:#f87171;"></i>Stock baseline (3.7159)</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Merged 13 MTP modules (FP8-E8M0 + BF16 heads + GlobalKVTap, max forward rel err 0.00713) + 17-tensor LiteTree head</span>
        <span>Corpus: Nemotron Post-Training v2 (math/code/chat/stem) + Nemotron-Cascade-2 SFT &amp; RL</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "training_dynamics.png", 1280, 720)


def render_throughput_scaling() -> None:
    concs = [1, 2, 4, 8, 16, 32, 64]
    st_0k = [421.4, 683.1, 920.5, 1227.4, 1787.2, 2481.5, 3397.8]
    ls_a10_b128_0k = [445.7, 697.2, 939.8, 1257.2, 1794.5, 2551.5, 3503.3]
    ls_a10_b256_0k = [428.6, 684.6, 930.4, 1254.4, 1839.8, 2570.9, 3499.8]

    # Left panel: 0K scaling curve C=1..64 (evenly spaced concurrency slots)
    x0, w, y0, h, ymax = 62.0, 470.0, 268.0, 224.0, 3800.0
    def pts_for(vals):
        out = []
        for i, v in enumerate(vals):
            x = x0 + i * (w / (len(vals) - 1))
            y = y0 - (v / ymax) * h
            out.append((x, y, v))
        return out

    def ppath(pts):
        return " ".join(("M" if i == 0 else "L") + f" {x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(pts))

    p_st = pts_for(st_0k)
    p_a10 = pts_for(ls_a10_b128_0k)
    p_b256 = pts_for(ls_a10_b256_0k)
    # Peak C=64 point for alpha=0.5 b128 (3516.7)
    x_c64 = x0 + w
    y_a05_c64 = y0 - (3516.7 / ymax) * h

    grid = []
    for yv in [0, 1000, 2000, 3000, 3500]:
        yy = y0 - (yv / ymax) * h
        grid.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+w}" y2="{yy:.1f}" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 4"/>')
        grid.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="10.2" font-family="monospace">{yv:,}</text>')
    for i, c in enumerate(concs):
        xx = x0 + i * (w / (len(concs) - 1))
        grid.append(f'<text x="{xx:.1f}" y="{y0+20:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="700" font-family="monospace">C={c}</text>')

    dots = []
    for x, y, _ in p_st:
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="#64748b" stroke="#0b1120" stroke-width="1.2"/>')
    for x, y, _ in p_a10:
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#34d399" stroke="#0b1120" stroke-width="1.3"/>')
    dots.append(f'<circle cx="{x_c64:.1f}" cy="{y_a05_c64:.1f}" r="5.2" fill="#38bdf8" stroke="#ffffff" stroke-width="1.6"/>')

    # Right panel: Headline comparisons (0K & 32K C=1 and C=64 + Cold Prefill)
    cmp_rows = [
        ("0K C=64", "alpha=0.5 b128", 3516.7, 3397.8, "+118.9 (+3.50%)", 3700.0),
        ("0K C=64", "alpha=1.0 b128", 3503.3, 3397.8, "+105.5 (+3.10%)", 3700.0),
        ("32K C=64", "alpha=0.5 b128", 3469.7, 3342.2, "+127.5 (+3.81%)", 3700.0),
        ("32K C=64", "alpha=1.0 b128", 3443.6, 3342.2, "+101.4 (+3.03%)", 3700.0),
        ("32K C=1", "alpha=0.5 b128", 439.8, 405.6, "+34.2 (+8.43%)", 500.0),
        ("0K C=1", "alpha=0.5 peak", 459.5, 421.4, "+38.1 (+9.04%)", 500.0),
        ("0K C=1", "alpha=1.0 b128", 445.7, 421.4, "+24.3 (+5.77%)", 500.0),
    ]
    r_svg = []
    for idx, (m0, m1, v4v, stv, delta, denom) in enumerate(cmp_rows):
        y = 14 + idx * 46
        if idx == 4:
            r_svg.append(f'<line x1="6" y1="{y-7}" x2="554" y2="{y-7}" stroke="rgba(148,163,184,0.22)"/>')
        r_svg.append(f'<text x="6" y="{y+14}" fill="#e2e8f0" font-size="11.2" font-weight="800">{m0}</text>')
        r_svg.append(f'<text x="6" y="{y+28}" fill="#94a3b8" font-size="10">{m1}</text>')
        bx0 = 112.0
        bw = 250.0
        w_v4 = (v4v / denom) * bw
        w_st = (stv / denom) * bw
        fill = "url(#scB)" if "0.5" in m1 else "url(#scG)"
        r_svg.append(f'<rect x="{bx0}" y="{y+2}" width="{w_v4:.1f}" height="14" rx="4" fill="{fill}"/>')
        r_svg.append(f'<text x="{bx0+w_v4+6:.1f}" y="{y+13}" fill="#f8fafc" font-size="10.6" font-weight="800" font-family="monospace">{v4v:,.1f}</text>')
        r_svg.append(f'<rect x="{bx0}" y="{y+19}" width="{w_st:.1f}" height="11" rx="3" fill="#334155"/>')
        r_svg.append(f'<text x="{bx0+w_st+6:.1f}" y="{y+28}" fill="#94a3b8" font-size="10" font-family="monospace">{stv:,.1f}</text>')
        r_svg.append(f'<text x="554" y="{y+20}" text-anchor="end" fill="#34d399" font-size="10.8" font-weight="800" font-family="monospace">{delta}</text>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 740px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1fr 1.04fr; gap: 16px; flex: 1; }}
    .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
    .kpi {{ background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.16); border-radius: 12px; padding: 12px 15px; }}
    .kpi .k-lbl {{ font-size: 11px; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .k-val {{ font-size: 22px; font-weight: 800; color: #34d399; margin-top: 3px; font-family: 'JetBrains Mono', monospace; }}
    .kpi .k-val.c {{ color: #38bdf8; }}
    .kpi .k-sub {{ font-size: 11px; color: #cbd5e1; margin-top: 2px; }}
    .legend {{ display: flex; gap: 14px; font-size: 11px; color: #cbd5e1; margin-top: 6px; flex-wrap: wrap; }}
    .sw {{ display: inline-block; width: 12px; height: 4px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Sustained Decode Scaling: LocalSpark vs Stock DeepSeek-V4.1-Flash-1214</h1>
          <div class="sub">llm-inference-bench v0.9.2 (T=1.0, 4x RTX PRO 6000 Blackwell SM120 TP4, 7-draft adaptive verification, budget=128)</div>
        </div>
        <div class="badge green">7/7 Concurrencies Faster · Record 3,516.7 tok/s</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">0K C=64 Record</div><div class="k-val">3,516.7 t/s</div><div class="k-sub">+118.9 (+3.50%) vs Stock 3,397.8</div></div>
        <div class="kpi"><div class="k-lbl">32K C=64 Record</div><div class="k-val">3,469.7 t/s</div><div class="k-sub">+127.5 (+3.81%) vs Stock 3,342.2</div></div>
        <div class="kpi"><div class="k-lbl">32K C=1 Speedup</div><div class="k-val c">439.8 t/s</div><div class="k-sub">+34.2 (+8.43%) vs Stock 405.6</div></div>
        <div class="kpi"><div class="k-lbl">Cold Prefill (64K GPU)</div><div class="k-val c">61,870 t/s</div><div class="k-sub">Wall 61,165 · 128K 60,953 t/s</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>0K Aggregate Decode Scaling (C=1 to C=64)</span><span class="pill">Every Cell Wins</span></div>
          <svg viewBox="0 0 564 312" style="width:100%;height:330px;">
            {"".join(grid)}
            <path d="{ppath(p_st)}" fill="none" stroke="#64748b" stroke-width="2.4" stroke-dasharray="6 4"/>
            <path d="{ppath(p_b256)}" fill="none" stroke="rgba(56,189,248,0.45)" stroke-width="2"/>
            <path d="{ppath(p_a10)}" fill="none" stroke="#34d399" stroke-width="3.2"/>
            {"".join(dots)}
            <text x="{x_c64-18:.1f}" y="{y_a05_c64-18:.1f}" text-anchor="end" fill="#7dd3fc" font-size="11.2" font-weight="800" font-family="monospace">3,516.7 (a=0.5 b128)</text>
            <text x="{x_c64-92:.1f}" y="{y_a05_c64+6:.1f}" text-anchor="end" fill="#6ee7b7" font-size="10.8" font-weight="700" font-family="monospace">3,503.3 (a=1.0 b128)</text>
            <text x="{x_c64-92:.1f}" y="{y_a05_c64+24:.1f}" text-anchor="end" fill="#94a3b8" font-size="10.5" font-family="monospace">3,397.8 (Stock 1214)</text>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;"></i>LocalSpark (alpha=1.0, b128)</span>
            <span><i class="sw" style="background:#38bdf8;"></i>LocalSpark Peak (alpha=0.5, b128)</span>
            <span><i class="sw" style="background:#64748b;"></i>Stock 1214 (dashed)</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>0K &amp; 32K Head-to-Head Delta Breakdown (tok/s)</span><span class="pill cyan">Zero Re-Export Flag</span></div>
          <svg viewBox="0 0 562 342" style="width:100%;height:346px;">
            <defs>
              <linearGradient id="scG" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#6ee7b7"/></linearGradient>
              <linearGradient id="scB" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
            </defs>
            {"".join(r_svg)}
          </svg>
        </div>
      </div>

      <div class="footer">
        <span>--mtp-max-verification-token-budget 128 retains all B=1..16 graphs untouched while capping B=64 to the optimal 128-row verification bucket (32.45 ms/step, 80.0% raw acc)</span>
        <span>All runs default T=1.0 · Measured live on Flare SM120 TP4</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "throughput_scaling.png", 1280, 740)


def render_heldout_60() -> None:
    domains = [
        ("cascade2_sft", 561.9, 509.9),
        ("v2_math",      556.2, 537.9),
        ("v2_code",      510.8, 492.5),
        ("cascade2_rl",  460.7, 432.8),
        ("v2_stem",      457.4, 424.6),
        ("v2_chat",      433.2, 398.7),
        ("Pooled (60)",  493.5, 463.6),
    ]
    bar_rows = []
    for idx, (dom, lsv, stv) in enumerate(domains):
        y = 14 + idx * 47
        is_pool = idx == len(domains) - 1
        if is_pool:
            bar_rows.append(f'<line x1="6" y1="{y-7}" x2="554" y2="{y-7}" stroke="rgba(148,163,184,0.28)"/>')
        fw = "800" if is_pool else "600"
        col = "#f8fafc" if is_pool else "#cbd5e1"
        bar_rows.append(f'<text x="6" y="{y+19}" fill="{col}" font-size="11.5" font-weight="{fw}" font-family="monospace">{dom}</text>')
        x0 = 112.0
        sc = 278.0 / 600.0
        w_ls = lsv * sc
        w_st = stv * sc
        fill = "url(#hoM)" if is_pool else "url(#hoG)"
        bar_rows.append(f'<rect x="{x0}" y="{y+2}" width="{w_ls:.1f}" height="15" rx="4" fill="{fill}"/>')
        bar_rows.append(f'<text x="{x0+w_ls+6:.1f}" y="{y+13.5}" fill="#6ee7b7" font-size="11" font-weight="800" font-family="monospace">{lsv:.1f}</text>')
        bar_rows.append(f'<rect x="{x0}" y="{y+20}" width="{w_st:.1f}" height="12" rx="3" fill="#334155"/>')
        bar_rows.append(f'<text x="{x0+w_st+6:.1f}" y="{y+30}" fill="#94a3b8" font-size="10.2" font-family="monospace">{stv:.1f}</text>')
        pct = (lsv - stv) / stv * 100.0
        pct_str = f"{pct:.2f}%" if is_pool else f"{pct:.1f}%"
        bar_rows.append(f'<text x="554" y="{y+21}" text-anchor="end" fill="#34d399" font-size="11" font-weight="800" font-family="monospace">+{lsv-stv:.1f} (+{pct_str})</text>')

    # Right panel: Depth 1..7 acceptance at C=1 and C=60
    c1_ls = [85.2, 56.9, 44.6, 44.3, 47.2, 50.4, 47.7]
    c1_st = [75.1, 53.2, 38.3, 32.9, 23.4, 24.9, 16.8]
    c60_ls = [80.3, 71.0, 69.2, 68.2, 66.5, 62.7, 56.3]
    c60_st = [77.1, 65.8, 61.6, 58.5, 55.3, 47.9, 37.7]

    def poly(vals, x0=52.0, w=452.0, y0=254.0, h=218.0, ymin=10.0, ymax=95.0):
        return [(x0 + i * (w / 6.0), y0 - (v - ymin) / (ymax - ymin) * h, v) for i, v in enumerate(vals)]

    def ppath(pts):
        return " ".join(("M" if i == 0 else "L") + f" {x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(pts))

    p_c1_ls, p_c1_st = poly(c1_ls), poly(c1_st)
    p_c60_ls, p_c60_st = poly(c60_ls), poly(c60_st)

    grid = []
    for yv in [20, 35, 50, 65, 80, 95]:
        yy = 254.0 - (yv - 10.0) / 85.0 * 218.0
        grid.append(f'<line x1="52" y1="{yy:.1f}" x2="504" y2="{yy:.1f}" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 4"/>')
        grid.append(f'<text x="44" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="10.2" font-family="monospace">{yv}%</text>')
    for i in range(7):
        xx = 52.0 + i * (452.0 / 6.0)
        grid.append(f'<text x="{xx:.1f}" y="276" text-anchor="middle" fill="#cbd5e1" font-size="11.5" font-weight="700" font-family="monospace">d{i+1}</text>')

    dots = []
    for pts, col in [(p_c1_ls, "#34d399"), (p_c1_st, "#64748b"), (p_c60_ls, "#38bdf8"), (p_c60_st, "#94a3b8")]:
        for x, y, _ in pts:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}" stroke="#0b1120" stroke-width="1.2"/>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 740px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.04fr 1fr; gap: 16px; flex: 1; }}
    .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
    .kpi {{ background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.16); border-radius: 12px; padding: 12px 15px; }}
    .kpi .k-lbl {{ font-size: 11px; color: #94a3b8; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .k-val {{ font-size: 22px; font-weight: 800; color: #34d399; margin-top: 3px; font-family: 'JetBrains Mono', monospace; }}
    .kpi .k-val.c {{ color: #38bdf8; }}
    .kpi .k-sub {{ font-size: 11px; color: #cbd5e1; margin-top: 2px; }}
    .legend {{ display: flex; gap: 14px; font-size: 11px; color: #cbd5e1; margin-top: 6px; flex-wrap: wrap; }}
    .sw {{ display: inline-block; width: 12px; height: 4px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Held-Out 60-Prompt Suite: 6/6 Domains Faster &amp; 2.84x d7 Acceptance</h1>
          <div class="sub">Live Flare SM120 TP4 head-to-head on eval_60_stratified.jsonl (6 domains x 10 prompts, ~43,000 generated tokens, T=1.0, 0 loops)</div>
        </div>
        <div class="badge green">493.5 tok/s C=1 · 6/6 Domain Sweep</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">Held-Out C=1 Decode</div><div class="k-val">493.5 t/s</div><div class="k-sub">+29.9 (+6.45%) vs Stock 463.6</div></div>
        <div class="kpi"><div class="k-lbl">Mean Accept Length (C=1)</div><div class="k-val">3.127 tok</div><div class="k-sub">vs Stock 2.924 (+0.203 tok/st)</div></div>
        <div class="kpi"><div class="k-lbl">Depth-1 / Depth-7 (C=1)</div><div class="k-val c">85.2 / 47.7%</div><div class="k-sub">vs Stock 75.1% / 16.8% (2.84x d7)</div></div>
        <div class="kpi"><div class="k-lbl">Held-Out C=60 Raw Acc</div><div class="k-val c">73.7%</div><div class="k-sub">vs Stock 66.5% · 2,043.5 t/s</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>Per-Domain Single-Stream Decode Speed (tok/s, C=1)</span><span class="pill">alpha=0.5, b128</span></div>
          <svg viewBox="0 0 562 346" style="width:100%;height:346px;">
            <defs>
              <linearGradient id="hoG" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0ea5e9"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="hoM" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#a7f3d0"/></linearGradient>
            </defs>
            {"".join(bar_rows)}
          </svg>
        </div>

        <div class="card">
          <div class="card-title"><span>Live Per-Depth Draft Acceptance (C=1 &amp; C=60)</span><span class="pill cyan">Up to +30.9 pp at d7</span></div>
          <svg viewBox="0 0 568 292" style="width:100%;height:316px;">
            {"".join(grid)}
            <path d="{ppath(p_c60_st)}" fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="5 4"/>
            <path d="{ppath(p_c1_st)}" fill="none" stroke="#64748b" stroke-width="2.2" stroke-dasharray="5 4"/>
            <path d="{ppath(p_c60_ls)}" fill="none" stroke="#38bdf8" stroke-width="2.8"/>
            <path d="{ppath(p_c1_ls)}" fill="none" stroke="#34d399" stroke-width="3.2"/>
            {"".join(dots)}
            <text x="512" y="{p_c60_ls[-1][1]+4:.1f}" fill="#38bdf8" font-size="11.2" font-weight="800" font-family="monospace">56.3%</text>
            <text x="512" y="{p_c1_ls[-1][1]+4:.1f}" fill="#34d399" font-size="11.2" font-weight="800" font-family="monospace">47.7%</text>
            <text x="512" y="{p_c60_st[-1][1]+4:.1f}" fill="#94a3b8" font-size="10.5" font-family="monospace">37.7%</text>
            <text x="512" y="{p_c1_st[-1][1]+4:.1f}" fill="#64748b" font-size="10.5" font-family="monospace">16.8%</text>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;"></i>LocalSpark C=1 (a=0.5 b128)</span>
            <span><i class="sw" style="background:#38bdf8;"></i>LocalSpark C=60 (a=1.0 b128)</span>
            <span><i class="sw" style="background:#64748b;"></i>Stock 1214 (dashed)</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Under alpha=1.0 b128, held-out C=1 also cuts step latency by 438 µs (5.793 vs 6.231 ms, 474.7 t/s, 61.8% raw acc) and wins C=60 (2,043.5 vs 2,026.0 t/s)</span>
        <span>60/60 ok · 0 loops · 0 errors across all runs</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "heldout_60_comparison.png", 1280, 740)


if __name__ == "__main__":
    render_architecture()
    render_tetris_1s()
    render_lossless_gate()
    render_training_dynamics()
    render_throughput_scaling()
    render_heldout_60()
    print("Rendered all 6 polished graphics to", ASSETS)
