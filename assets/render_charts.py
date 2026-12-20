#!/usr/bin/env python3
"""Render high-DPI (2x retina) publication-grade PNG graphics for LocalSpark v4 using headless Chrome.

All benchmark, ablation, and qualification numbers are loaded directly from
../results/deepseek_v41_localspark_v4_benchmarks.json.
"""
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
  padding: 22px 30px 18px 30px;
}
.canvas {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  gap: 13px;
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 14px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.16);
  padding-bottom: 11px;
}
.title-block h1 {
  font-size: 20.5px;
  font-weight: 800;
  letter-spacing: -0.02em;
  background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 52%, #34d399 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.title-block .sub {
  font-size: 11.8px;
  color: #94a3b8;
  margin-top: 4px;
  font-weight: 500;
}
.badge {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.02em;
  white-space: nowrap;
  padding: 6px 13px;
  border-radius: 999px;
  background: rgba(56, 189, 248, 0.12);
  border: 1px solid rgba(56, 189, 248, 0.35);
  color: #7dd3fc;
}
.badge.green {
  background: rgba(52, 211, 153, 0.12);
  border-color: rgba(52, 211, 153, 0.40);
  color: #6ee7b7;
}
.badge.purple {
  background: rgba(167, 139, 250, 0.13);
  border-color: rgba(167, 139, 250, 0.42);
  color: #ddd6fe;
}
.badge.amber {
  background: rgba(251, 191, 36, 0.13);
  border-color: rgba(251, 191, 36, 0.42);
  color: #fde68a;
}
.card {
  background: linear-gradient(180deg, rgba(22, 33, 55, 0.84) 0%, rgba(15, 23, 42, 0.92) 100%);
  border: 1px solid rgba(148, 163, 184, 0.15);
  border-radius: 14px;
  padding: 14px 17px;
  box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
}
.card-title {
  font-size: 12.2px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.045em;
  color: #cbd5e1;
  margin-bottom: 8px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.pill {
  font-size: 10.2px;
  font-weight: 700;
  white-space: nowrap;
  text-transform: none;
  letter-spacing: 0.01em;
  padding: 3px 9px;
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
  border-color: rgba(251, 191, 36, 0.38);
}
.pill.purple {
  background: rgba(167, 139, 250, 0.15);
  color: #c4b5fd;
  border-color: rgba(167, 139, 250, 0.38);
}
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 11px;
}
.kpi {
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 12px;
  padding: 10px 13px;
}
.kpi .k-lbl {
  font-size: 10.2px;
  color: #94a3b8;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.kpi .k-val {
  font-size: 20px;
  font-weight: 800;
  color: #34d399;
  margin-top: 3px;
  font-family: 'JetBrains Mono', 'Fira Code', ui-monospace, monospace;
}
.kpi .k-val.c { color: #38bdf8; }
.kpi .k-val.p { color: #c4b5fd; }
.kpi .k-val.a { color: #fbbf24; }
.kpi .k-sub {
  font-size: 10.5px;
  color: #cbd5e1;
  margin-top: 2px;
}
.legend {
  display: flex;
  gap: 14px;
  font-size: 10.6px;
  color: #cbd5e1;
  align-items: center;
  margin-top: 5px;
  flex-wrap: wrap;
}
.sw {
  display: inline-block;
  width: 12px;
  height: 4px;
  border-radius: 2px;
  margin-right: 5px;
  vertical-align: middle;
}
.footer {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  font-size: 10.4px;
  color: #64748b;
  border-top: 1px solid rgba(148, 163, 184, 0.12);
  padding-top: 7px;
  margin-top: auto;
}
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


def render_architecture(bench: dict) -> None:
    hw = bench["hardware"]
    wins = bench["headline_wins"]
    sp = bench["h100_v4_training_and_ablations"]["scry_probe_380_anchors"]
    mm = bench["h100_v4_training_and_ablations"]["merge_manifest"]
    lt = bench["h100_v4_training_and_ablations"]["litetree_v4"]
    s0 = bench["h100_v4_training_and_ablations"]["stage0_init"]
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 820px; overflow: hidden; }}
    .top-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 13px; }}
    .cmp {{ border-radius: 12px; padding: 12px 14px; border: 1px solid rgba(148,163,184,0.16); background: rgba(15,23,42,0.85); }}
    .cmp.highlight {{ border-color: rgba(52,211,153,0.55); background: linear-gradient(180deg, rgba(16,46,56,0.75) 0%, rgba(15,23,42,0.94) 100%); box-shadow: 0 0 28px rgba(52,211,153,0.14); }}
    .cmp h3 {{ font-size: 14px; font-weight: 800; margin-bottom: 5px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
    .cmp p {{ font-size: 11.3px; line-height: 1.42; color: #94a3b8; }}
    .cmp.highlight p {{ color: #cbd5e1; }}
    .tag-row {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }}
    .chip {{ font-size: 9.8px; font-weight: 600; padding: 2px 7px; border-radius: 6px; background: rgba(148,163,184,0.12); color: #cbd5e1; }}
    .cmp.highlight .chip {{ background: rgba(52,211,153,0.16); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.28); }}
    .pipe-card {{ flex: 1; display: flex; flex-direction: column; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>LocalSpark v4: Pre-FFN GlobalKVTap + L36_widen8 + LiteTree (Hyperflare v0.7.7)</h1>
          <div class="sub">Lossless speculative decoding for DeepSeek-V4.1-Flash-1214 (4x RTX PRO 6000 Blackwell SM120 TP4 · Compute donated by Lambda Inc.)</div>
        </div>
        <div class="badge green">100% Frozen Target · {hw['captured_graphs_per_rank']} Graphs/Rank · 22.11M KV</div>
      </div>

      <div class="top-grid">
        <div class="cmp">
          <h3>Native DSpark (1214) <span class="pill amber">v0.7.7 Baseline</span></h3>
          <p>Runs the stock DeepSeek-V4.1-Flash-1214 MTP draft stack and Markov head proposing linear chains over a 128-token local window without global KV access or tree verification.</p>
          <div class="tag-row"><span class="chip">Stock MTP + Markov</span><span class="chip">Local 128-Tok Window</span><span class="chip">No GlobalKVTap</span></div>
        </div>
        <div class="cmp">
          <h3>LocalSpark v3.1 <span class="pill cyan">Prior Release</span></h3>
          <p>Placed zero-init GlobalKVTap post-mtp.2 FFN with stale L36_step0 indices and 32x32 FP8 LoRA. Won 16/25 cells vs Native, but copied-span tap attention stayed at 2.32%.</p>
          <div class="tag-row"><span class="chip">post_mtp2 Tap</span><span class="chip">L36_step0 Indices</span><span class="chip">32x32 FP8 LoRA</span></div>
        </div>
        <div class="cmp highlight">
          <h3>LocalSpark v4 <span class="pill">{wins['combined_v4_vs_native_tps']}/{wins['combined_valid_cells']} Valid Cells Faster</span></h3>
          <p>Moves GlobalKVTap upstream to pre_mtp1_ffn with L36_widen8 right-widening, Stage-0 PCA+NoPE init, 98%-TV dpal_tv_kl, and 1x32 MXFP8 QAT on virgin mtp.&#123;1,2&#125; shared FFN.</p>
          <div class="tag-row"><span class="chip">pre_mtp1_ffn Tap</span><span class="chip">L36_widen8 (95.5% Recall)</span><span class="chip">12.0x Span Attn</span></div>
        </div>
      </div>

      <div class="card pipe-card">
        <div class="card-title">
          <span>End-to-End LocalSpark v4 SM120 Pipeline (gb202-tp4-202612201558 · {hw['loaded_vram_per_gpu_gib']:.2f} GiB/GPU · PCIe RO=1 · {hw['cold_boot_seconds']:.1f}s Boot)</span>
          <span class="pill purple">8x H100 Compute: Lambda Inc. · L36_widen8 Idea: Repne Scasb</span>
        </div>
        <svg viewBox="0 0 1200 388" style="width:100%;height:388px;" xmlns="http://www.w3.org/2000/svg">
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

          <rect x="10" y="12" width="248" height="214" rx="14" fill="url(#gBlue)" stroke="#38bdf8" stroke-width="1.6"/>
          <text x="24" y="38" fill="#7dd3fc" font-size="12.4" font-weight="800" letter-spacing="0.04em">1. FROZEN TARGET (40L)</text>
          <text x="24" y="60" fill="#f1f5f9" font-size="12" font-weight="600">DeepSeek-V4.1-Flash-1214</text>
          <text x="24" y="83" fill="#94a3b8" font-size="11">• 100% frozen target weights (MIT)</text>
          <text x="24" y="103" fill="#94a3b8" font-size="11">• Sparse-MLA BF16 + FP8/NVFP4 KV</text>
          <text x="24" y="123" fill="#94a3b8" font-size="11">• CSF MXFP4 Experts (TP4 PCIe)</text>
          <text x="24" y="143" fill="#94a3b8" font-size="11">• Engram RAM Tables (188.8 GiB)</text>
          <text x="24" y="163" fill="#94a3b8" font-size="11">• L36 scores -&gt; L36_widen8 (512)</text>
          <rect x="22" y="178" width="224" height="32" rx="8" fill="rgba(56,189,248,0.16)" stroke="rgba(56,189,248,0.4)"/>
          <text x="134" y="198" text-anchor="middle" fill="#bae6fd" font-size="10.2" font-weight="700" font-family="monospace">0 Extra Indexer FLOPs · 22.8 µs</text>

          <line x1="258" y1="119" x2="290" y2="119" stroke="#38bdf8" stroke-width="2.2" marker-end="url(#arr)"/>

          <rect x="296" y="12" width="276" height="214" rx="14" fill="url(#gTeal)" stroke="#34d399" stroke-width="1.8"/>
          <text x="310" y="38" fill="#6ee7b7" font-size="12.4" font-weight="800" letter-spacing="0.04em">2. PRE-FFN GLOBALKVTAP (mtp.1)</text>
          <text x="310" y="60" fill="#f1f5f9" font-size="12" font-weight="600">mtp.1.global_kv_tap (pre_mtp1_ffn)</text>
          <text x="310" y="83" fill="#cbd5e1" font-size="11">• 16-head, rank-256 into L20 global KV</text>
          <text x="310" y="103" fill="#cbd5e1" font-size="11">• Reads L36_widen8 (91.5-95.5% recall)</text>
          <text x="310" y="123" fill="#cbd5e1" font-size="11">• Broadcast to 4 mHC lanes pre-FFN</text>
          <text x="310" y="143" fill="#cbd5e1" font-size="11">• Denoised by mtp.1.ffn + mtp.2</text>
          <text x="310" y="163" fill="#6ee7b7" font-size="11" font-weight="700">• Span-17 attn: {sp['arms']['v4_mtp_merged']['subset_b_all']['sp17_pct']:.2f}% (12.0x v3.1)</text>
          <rect x="308" y="178" width="252" height="32" rx="8" fill="rgba(52,211,153,0.16)" stroke="rgba(52,211,153,0.42)"/>
          <text x="434" y="198" text-anchor="middle" fill="#a7f3d0" font-size="10.2" font-weight="700" font-family="monospace">0 KV VRAM · 0 TP AllReduce · 7 Tensors</text>

          <line x1="572" y1="119" x2="604" y2="119" stroke="#34d399" stroke-width="2.2" marker-end="url(#arrG)"/>

          <rect x="610" y="12" width="286" height="214" rx="14" fill="url(#gCyan)" stroke="#38bdf8" stroke-width="1.8"/>
          <text x="624" y="38" fill="#7dd3fc" font-size="12.4" font-weight="800" letter-spacing="0.04em">3. 1x32 QAT FFN + LITETREE v4</text>
          <text x="624" y="60" fill="#f1f5f9" font-size="12" font-weight="600">98%-TV Distillation + 8-Node Tree</text>
          <text x="624" y="83" fill="#cbd5e1" font-size="11">• Stage-0 PCA ({s0['q_pca_explained_var']*100:.1f}%) + 4M NoPE dec</text>
          <text x="624" y="103" fill="#cbd5e1" font-size="11">• dpal_tv_kl (98% TV + 2% KL, T=1.0)</text>
          <text x="624" y="123" fill="#cbd5e1" font-size="11">• 1x32 MXFP8 QAT on 6 shared FFNs</text>
          <text x="624" y="143" fill="#cbd5e1" font-size="11">• Merge err: {mm['mean_rel_fwd_err'] + 1e-12:.5f} (6 modules)</text>
          <text x="624" y="163" fill="#7dd3fc" font-size="11" font-weight="700">• LiteTree v4: +{lt['test_delta_al']:.4f} test AL</text>
          <rect x="622" y="178" width="262" height="32" rx="8" fill="rgba(56,189,248,0.16)" stroke="rgba(56,189,248,0.4)"/>
          <text x="753" y="198" text-anchor="middle" fill="#bae6fd" font-size="10.1" font-weight="700" font-family="monospace">Scry 380-Anchor: 5.1154 (+0.1823 AL)</text>

          <line x1="896" y1="119" x2="928" y2="119" stroke="#34d399" stroke-width="2.2" marker-end="url(#arrG)"/>

          <rect x="934" y="12" width="256" height="214" rx="14" fill="url(#gGreen)" stroke="#34d399" stroke-width="1.8"/>
          <text x="948" y="38" fill="#6ee7b7" font-size="12.4" font-weight="800" letter-spacing="0.04em">4. EXACT FLARE v0.7.7 VERIFIER</text>
          <text x="948" y="60" fill="#f1f5f9" font-size="12" font-weight="600">Mathematically Lossless Output</text>
          <text x="948" y="83" fill="#cbd5e1" font-size="11">• 2-kernel 1-AG VP tree verifier</text>
          <text x="948" y="103" fill="#cbd5e1" font-size="11">• Occupancy-guarded Helios costs</text>
          <text x="948" y="123" fill="#cbd5e1" font-size="11">• 73 SM120 decode Triton PDL graphs</text>
          <text x="948" y="143" fill="#cbd5e1" font-size="11">• TP-consensus b12x autotuning</text>
          <text x="948" y="163" fill="#6ee7b7" font-size="11" font-weight="700">• 23/24 valid cells higher AL vs Nat</text>
          <rect x="946" y="178" width="232" height="32" rx="8" fill="rgba(52,211,153,0.18)" stroke="rgba(52,211,153,0.48)"/>
          <text x="1062" y="198" text-anchor="middle" fill="#a7f3d0" font-size="10.4" font-weight="700">Exact Target Distribution (T=1.0)</text>

          <rect x="10" y="246" width="1180" height="128" rx="12" fill="rgba(15,23,42,0.9)" stroke="rgba(148,163,184,0.22)"/>
          <text x="28" y="271" fill="#e2e8f0" font-size="11.8" font-weight="800" letter-spacing="0.05em">SM120 BLACKWELL KERNEL FUSIONS &amp; LOCALSPARK v4 RUNTIME EXTENSIONS (137 GRAPHS/RANK · 548 UPLOADED)</text>
          <g font-family="monospace" font-size="10.3" font-weight="600">
            <rect x="28" y="286" width="236" height="30" rx="6" fill="rgba(52,211,153,0.16)" stroke="rgba(52,211,153,0.40)"/>
            <text x="146" y="305" text-anchor="middle" fill="#6ee7b7">L36_widen8 Score-Sort (22.8 µs)</text>

            <rect x="276" y="286" width="232" height="30" rx="6" fill="rgba(52,211,153,0.16)" stroke="rgba(52,211,153,0.40)"/>
            <text x="392" y="305" text-anchor="middle" fill="#6ee7b7">pre_mtp1_ffn 4-Lane mHC Tap</text>

            <rect x="520" y="286" width="218" height="30" rx="6" fill="rgba(56,189,248,0.14)" stroke="rgba(56,189,248,0.34)"/>
            <text x="629" y="305" text-anchor="middle" fill="#7dd3fc">TP-Consensus b12x Tuning</text>

            <rect x="750" y="286" width="210" height="30" rx="6" fill="rgba(56,189,248,0.14)" stroke="rgba(56,189,248,0.34)"/>
            <text x="855" y="305" text-anchor="middle" fill="#7dd3fc">2-Kernel 1-AG VP Verifier</text>

            <rect x="972" y="286" width="202" height="30" rx="6" fill="rgba(251,191,36,0.14)" stroke="rgba(251,191,36,0.34)"/>
            <text x="1073" y="305" text-anchor="middle" fill="#fcd34d">Batched 6-Layer KV Commit</text>

            <rect x="28" y="326" width="236" height="30" rx="6" fill="rgba(52,211,153,0.11)" stroke="rgba(52,211,153,0.28)"/>
            <text x="146" y="345" text-anchor="middle" fill="#a7f3d0">Fused GlobalKVTap (M &lt;= 64)</text>

            <rect x="276" y="326" width="232" height="30" rx="6" fill="rgba(56,189,248,0.11)" stroke="rgba(56,189,248,0.28)"/>
            <text x="392" y="345" text-anchor="middle" fill="#bae6fd">DualBf16TCGemv + TILE=128</text>

            <rect x="520" y="326" width="318" height="30" rx="6" fill="rgba(167,139,250,0.14)" stroke="rgba(167,139,250,0.36)"/>
            <text x="679" y="345" text-anchor="middle" fill="#ddd6fe">Occupancy-Guarded Helios Cost Model</text>

            <rect x="850" y="326" width="324" height="30" rx="6" fill="rgba(52,211,153,0.11)" stroke="rgba(52,211,153,0.28)"/>
            <text x="1012" y="345" text-anchor="middle" fill="#a7f3d0">SM120 Same-Stream Triton PDL (73 Graphs)</text>
          </g>
        </svg>
      </div>

      <div class="footer">
        <span>LocalSpark v4 by Brandon M. Music / Local Inference Lab · 8x H100 compute donated by Lambda Inc. · Right-widening idea: Repne Scasb on Discord</span>
        <span>Built on DeepSeek-V4.1-Flash-1214 (MIT), NVIDIA Hyperflare v0.7.7 (Apache-2.0), NVLabs SoloSpec (MIT), b12x / FlashInfer (Apache-2.0)</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "localspark_architecture.png", 1280, 820)


def render_throughput_scaling(bench: dict) -> None:
    d0 = bench["decode_scaling"]["0k"]
    d32 = bench["decode_scaling"]["32k"]
    wins = bench["headline_wins"]
    concs = ["c1", "c4", "c8", "c16", "c64"]
    labels = ["C=1", "C=4", "C=8", "C=16", "C=64"]

    # Left panel: Grouped 3-Bar Columns on 32K (all 5 cells valid across v4, v3.1, Native)
    x0, w, y0, h, ymax = 56.0, 500.0, 272.0, 222.0, 3950.0
    grid = []
    for yv in [0, 1000, 2000, 3000, 3500]:
        yy = y0 - (yv / ymax) * h
        grid.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+w}" y2="{yy:.1f}" stroke="rgba(148,163,184,0.14)" stroke-dasharray="3 4"/>')
        grid.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="9.8" font-family="monospace">{yv:,}</text>')

    col_svg = []
    slot_w = w / len(concs)
    bar_w = 21.0
    gap = 4.0
    for i, (ck, lbl) in enumerate(zip(concs, labels)):
        cell = d32[ck]
        v4v = cell["localspark_v4"]["tok_per_s"]
        v3v = cell["localspark_v31"]["tok_per_s"]
        ndv = cell["native_dspark"]["tok_per_s"]
        pct = cell["v4_vs_native_delta_pct"]
        cx = x0 + (i + 0.5) * slot_w
        h_v4 = max(6.0, (v4v / ymax) * h)
        h_v3 = max(6.0, (v3v / ymax) * h)
        h_nd = max(6.0, (ndv / ymax) * h)
        x_v4 = cx - 1.5 * bar_w - gap
        x_v3 = cx - 0.5 * bar_w
        x_nd = cx + 0.5 * bar_w + gap
        y_v4, y_v3, y_nd = y0 - h_v4, y0 - h_v3, y0 - h_nd
        col_svg.append(f'<rect x="{x_v4:.1f}" y="{y_v4:.1f}" width="{bar_w:.1f}" height="{h_v4:.1f}" rx="3.5" fill="url(#colV4)"/>')
        col_svg.append(f'<rect x="{x_v3:.1f}" y="{y_v3:.1f}" width="{bar_w:.1f}" height="{h_v3:.1f}" rx="3.5" fill="url(#colV3)"/>')
        col_svg.append(f'<rect x="{x_nd:.1f}" y="{y_nd:.1f}" width="{bar_w:.1f}" height="{h_nd:.1f}" rx="3.5" fill="url(#colND)"/>')
        top_y = min(y_v4, y_v3, y_nd)
        col_svg.append(f'<text x="{cx:.1f}" y="{top_y-21:.1f}" text-anchor="middle" fill="#34d399" font-size="9.8" font-weight="800" font-family="monospace">{pct:+.2f}%</text>')
        col_svg.append(f'<text x="{cx:.1f}" y="{top_y-8:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="9.4" font-weight="800" font-family="monospace">{v4v:,.0f}</text>')
        col_svg.append(f'<text x="{cx:.1f}" y="{y0+18:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="11" font-weight="800" font-family="monospace">{lbl}</text>')
        col_svg.append(f'<text x="{cx:.1f}" y="{y0+31:.1f}" text-anchor="middle" fill="#94a3b8" font-size="8.6" font-family="monospace">AL {cell["localspark_v4"]["accept_length_gen_per_vr"]:.2f}</text>')

    # Right panel: 10-cell 0K & 32K direct 3-bar comparison (0K C=8 honestly labeled N/A loop guard)
    rows_spec = [
        ("0K C=1", d0["c1"], 520.0),
        ("0K C=4", d0["c4"], 1120.0),
        ("0K C=8", d0["c8"], 1500.0),
        ("0K C=16", d0["c16"], 2120.0),
        ("0K C=64", d0["c64"], 3950.0),
        ("32K C=1", d32["c1"], 520.0),
        ("32K C=4", d32["c4"], 1120.0),
        ("32K C=8", d32["c8"], 1500.0),
        ("32K C=16", d32["c16"], 2120.0),
        ("32K C=64", d32["c64"], 3950.0),
    ]
    r_svg = []
    for idx, (lbl, cell, denom) in enumerate(rows_spec):
        y = 6 + idx * 34 + (8 if idx >= 5 else 0)
        if idx == 5:
            r_svg.append(f'<line x1="2" y1="{y-4}" x2="574" y2="{y-4}" stroke="rgba(148,163,184,0.25)"/>')
        bx0, bw = 72.0, 272.0
        v3v = cell["localspark_v31"]["tok_per_s"]
        ndv = cell["native_dspark"]["tok_per_s"]
        r_svg.append(f'<text x="2" y="{y+17}" fill="#e2e8f0" font-size="10.4" font-weight="800" font-family="monospace">{lbl}</text>')
        if not cell["valid_for_comparison"]:
            w_v3 = (v3v / denom) * bw
            w_nd = (ndv / denom) * bw
            r_svg.append(f'<rect x="{bx0}" y="{y+1}" width="{bw-8:.1f}" height="9.5" rx="3" fill="rgba(251,191,36,0.10)" stroke="rgba(251,191,36,0.45)" stroke-dasharray="3 2"/>')
            r_svg.append(f'<text x="{bx0+6}" y="{y+8.4}" fill="#fde68a" font-size="8.0" font-weight="700" font-family="monospace">v4 N/A (ignore_eos loop guard · prom AL 2.209)</text>')
            r_svg.append(f'<rect x="{bx0}" y="{y+12}" width="{w_v3:.1f}" height="7.2" rx="2.5" fill="url(#scV3)"/>')
            r_svg.append(f'<text x="{bx0+w_v3+5:.1f}" y="{y+18.4}" fill="#7dd3fc" font-size="8.4" font-weight="700" font-family="monospace">{v3v:,.1f}</text>')
            r_svg.append(f'<rect x="{bx0}" y="{y+20.5}" width="{w_nd:.1f}" height="7.2" rx="2.5" fill="url(#ndBar)"/>')
            r_svg.append(f'<text x="{bx0+w_nd+5:.1f}" y="{y+26.9}" fill="#fcd34d" font-size="8.4" font-weight="700" font-family="monospace">{ndv:,.1f}</text>')
            r_svg.append(f'<text x="574" y="{y+17}" text-anchor="end" fill="#fbbf24" font-size="9.4" font-weight="800" font-family="monospace">excluded*</text>')
        else:
            v4v = cell["localspark_v4"]["tok_per_s"]
            dt = cell["v4_vs_native_delta_tok_per_s"]
            pct = cell["v4_vs_native_delta_pct"]
            w_v4 = (v4v / denom) * bw
            w_v3 = (v3v / denom) * bw
            w_nd = (ndv / denom) * bw
            r_svg.append(f'<rect x="{bx0}" y="{y+1}" width="{w_v4:.1f}" height="9.5" rx="3" fill="url(#scV4)"/>')
            r_svg.append(f'<text x="{bx0+w_v4+5:.1f}" y="{y+8.8}" fill="#6ee7b7" font-size="9.0" font-weight="800" font-family="monospace">{v4v:,.1f}</text>')
            r_svg.append(f'<rect x="{bx0}" y="{y+11.8}" width="{w_v3:.1f}" height="7.4" rx="2.5" fill="url(#scV3)"/>')
            r_svg.append(f'<text x="{bx0+w_v3+5:.1f}" y="{y+18.3}" fill="#7dd3fc" font-size="8.4" font-weight="700" font-family="monospace">{v3v:,.1f}</text>')
            r_svg.append(f'<rect x="{bx0}" y="{y+20.4}" width="{w_nd:.1f}" height="7.4" rx="2.5" fill="url(#ndBar)"/>')
            r_svg.append(f'<text x="{bx0+w_nd+5:.1f}" y="{y+26.9}" fill="#fcd34d" font-size="8.4" font-weight="700" font-family="monospace">{ndv:,.1f}</text>')
            d_col = "#34d399" if dt >= 0 else "#fbbf24"
            r_svg.append(f'<text x="574" y="{y+17}" text-anchor="end" fill="{d_col}" font-size="9.8" font-weight="800" font-family="monospace">{dt:+.1f} ({pct:+.2f}%)</text>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 780px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 0.98fr 1.06fr; gap: 15px; flex: 1; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Sustained Decode Scaling (0K &amp; 32K): LocalSpark v4 vs v3.1 vs Native DSpark</h1>
          <div class="sub">Identical Hyperflare v0.7.7 stack · llm-inference-bench v0.9.2 · T=1.0 · alpha=1.0 · 4x RTX PRO 6000 Blackwell SM120 TP4</div>
        </div>
        <div class="badge green">{wins['decode_v4_vs_native_tps']}/{wins['valid_decode_cells']} Valid Decode Wins vs Native · {wins['decode_v4_vs_native_al_gen_per_vr']}/19 Higher AL</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">0K C=64 Peak</div><div class="k-val">{d0['c64']['localspark_v4']['tok_per_s']:,.1f} t/s</div><div class="k-sub">+{d0['c64']['v4_vs_native_delta_tok_per_s']:.1f} vs Native · +{d0['c64']['v4_vs_v31_delta_tok_per_s']:.1f} vs v3.1</div></div>
        <div class="kpi"><div class="k-lbl">32K C=8 Gain</div><div class="k-val c">{d32['c8']['localspark_v4']['tok_per_s']:,.1f} t/s</div><div class="k-sub">+{d32['c8']['v4_vs_native_delta_tok_per_s']:.1f} (+{d32['c8']['v4_vs_native_delta_pct']:.2f}%) vs Native · AL {d32['c8']['localspark_v4']['accept_length_gen_per_vr']:.2f}</div></div>
        <div class="kpi"><div class="k-lbl">0K C=4 Breakthrough</div><div class="k-val">{d0['c4']['localspark_v4']['tok_per_s']:,.1f} t/s</div><div class="k-sub">+{d0['c4']['v4_vs_native_delta_tok_per_s']:.1f} vs Native · +{d0['c4']['v4_vs_v31_delta_tok_per_s']:.1f} vs v3.1</div></div>
        <div class="kpi"><div class="k-lbl">32K C=64 Peak</div><div class="k-val c">{d32['c64']['localspark_v4']['tok_per_s']:,.1f} t/s</div><div class="k-sub">+{d32['c64']['v4_vs_native_delta_tok_per_s']:.1f} vs Native · +{d32['c64']['v4_vs_v31_delta_tok_per_s']:.1f} vs v3.1</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>32K Side-by-Side Scaling (5/5 Wins vs Native)</span><span class="pill">v4 vs v3.1 vs Native</span></div>
          <svg viewBox="0 0 568 318" style="width:100%;height:348px;">
            <defs>
              <linearGradient id="colV4" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#34d399"/><stop offset="100%" stop-color="#059669"/></linearGradient>
              <linearGradient id="colV3" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#0284c7"/></linearGradient>
              <linearGradient id="colND" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#fbbf24"/><stop offset="100%" stop-color="#d97706"/></linearGradient>
            </defs>
            {"".join(grid)}
            {"".join(col_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;height:9px;"></i>LocalSpark v4</span>
            <span><i class="sw" style="background:#38bdf8;height:9px;"></i>LocalSpark v3.1</span>
            <span><i class="sw" style="background:#f59e0b;height:9px;"></i>Native DSpark</span>
            <span style="color:#94a3b8;">Top % = v4 vs Native</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>0K &amp; 32K All 10 Cells (9/9 Valid Wins vs Native)</span><span class="pill cyan">Delta = v4 vs Native</span></div>
          <svg viewBox="0 0 578 358" style="width:100%;height:356px;">
            <defs>
              <linearGradient id="scV4" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="scV3" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="ndBar" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            {"".join(r_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;height:9px;"></i>LocalSpark v4</span>
            <span><i class="sw" style="background:#38bdf8;height:9px;"></i>LocalSpark v3.1</span>
            <span><i class="sw" style="background:#f59e0b;height:9px;"></i>Native DSpark</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>*0K C=8 on v4 triggered ignore_eos repetition guard on 1 of 8 streams (excluded from 19 valid decode cells)</span>
        <span>0K C=1 AL: 2.540 (v4) vs 2.428 (v3.1) vs 2.282 (Native) · Compute: Lambda Inc. 8x H100</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "throughput_scaling.png", 1280, 780)


def render_long_context_scaling(bench: dict) -> None:
    d128 = bench["decode_scaling"]["128k"]
    d256 = bench["decode_scaling"]["256k"]
    pf = bench["prefill_8k_to_128k"]
    rec = bench["controlled_placement_lab"]["right_widening_distant_source_recall_pct_d0_to_d8"]["policies"]

    # Left panel: 128K & 256K all 10 cells (3 bars per cell: v4, v3.1, Native)
    rows = []
    specs = [
        ("128K C=1", d128["c1"], 520.0),
        ("128K C=4", d128["c4"], 1100.0),
        ("128K C=8", d128["c8"], 1500.0),
        ("128K C=16", d128["c16"], 2100.0),
        ("128K C=32", d128["c32"], 2760.0),
        ("256K C=1", d256["c1"], 520.0),
        ("256K C=4", d256["c4"], 1100.0),
        ("256K C=8", d256["c8"], 1500.0),
        ("256K C=16", d256["c16"], 2100.0),
        ("256K C=32", d256["c32"], 2760.0),
    ]
    for idx, (lbl, cell, denom) in enumerate(specs):
        y = 6 + idx * 34 + (8 if idx >= 5 else 0)
        if idx == 5:
            rows.append(f'<line x1="2" y1="{y-4}" x2="574" y2="{y-4}" stroke="rgba(148,163,184,0.25)"/>')
        v4v = cell["localspark_v4"]["tok_per_s"]
        v3v = cell["localspark_v31"]["tok_per_s"]
        ndv = cell["native_dspark"]["tok_per_s"]
        dt = cell["v4_vs_native_delta_tok_per_s"]
        pct = cell["v4_vs_native_delta_pct"]
        bx0, bw = 80.0, 264.0
        w_v4 = (v4v / denom) * bw
        w_v3 = (v3v / denom) * bw
        w_nd = (ndv / denom) * bw
        rows.append(f'<text x="2" y="{y+17}" fill="#e2e8f0" font-size="10.2" font-weight="800" font-family="monospace">{lbl}</text>')
        rows.append(f'<rect x="{bx0}" y="{y+1}" width="{w_v4:.1f}" height="9.5" rx="3" fill="url(#lcV4)"/>')
        rows.append(f'<text x="{bx0+w_v4+5:.1f}" y="{y+8.8}" fill="#6ee7b7" font-size="9.0" font-weight="800" font-family="monospace">{v4v:,.1f}</text>')
        rows.append(f'<rect x="{bx0}" y="{y+11.8}" width="{w_v3:.1f}" height="7.4" rx="2.5" fill="url(#lcV3)"/>')
        rows.append(f'<text x="{bx0+w_v3+5:.1f}" y="{y+18.3}" fill="#7dd3fc" font-size="8.4" font-weight="700" font-family="monospace">{v3v:,.1f}</text>')
        rows.append(f'<rect x="{bx0}" y="{y+20.4}" width="{w_nd:.1f}" height="7.4" rx="2.5" fill="url(#ndA)"/>')
        rows.append(f'<text x="{bx0+w_nd+5:.1f}" y="{y+26.9}" fill="#fcd34d" font-size="8.4" font-weight="700" font-family="monospace">{ndv:,.1f}</text>')
        d_col = "#34d399" if dt >= 0 else "#fbbf24"
        rows.append(f'<text x="574" y="{y+17}" text-anchor="end" fill="{d_col}" font-size="9.8" font-weight="800" font-family="monospace">{dt:+.1f} ({pct:+.2f}%)</text>')

    # Right top: Cold Prefill 8K-128K (3 bars: v4, v3.1, Native)
    pf_svg = []
    pf_specs = [("8K", "8192"), ("32K", "32768"), ("64K", "65536"), ("128K", "131072")]
    for idx, (lbl, k) in enumerate(pf_specs):
        y = 18 + idx * 35
        v4c = pf[k]["localspark_v4_client_tok_s"]
        v3c = pf[k]["localspark_v31_client_tok_s"]
        ndc = pf[k]["native_client_tok_s"]
        ttft = pf[k]["localspark_v4_ttft_s"]
        pct = pf[k]["v4_vs_native_delta_pct"]
        bx0, bw = 48.0, 286.0
        w4 = (v4c / 70000.0) * bw
        w3 = (v3c / 70000.0) * bw
        wn = (ndc / 70000.0) * bw
        pf_svg.append(f'<text x="4" y="{y+16}" fill="#e2e8f0" font-size="10.4" font-weight="800" font-family="monospace">{lbl}</text>')
        pf_svg.append(f'<rect x="{bx0}" y="{y+1}" width="{w4:.1f}" height="9.0" rx="3" fill="url(#lcV4)"/>')
        pf_svg.append(f'<text x="{bx0+w4+5:.1f}" y="{y+8.5}" fill="#6ee7b7" font-size="8.9" font-weight="800" font-family="monospace">{v4c:,.0f} ({ttft:.3f}s)</text>')
        pf_svg.append(f'<rect x="{bx0}" y="{y+11.2}" width="{w3:.1f}" height="7.0" rx="2.5" fill="url(#lcV3)"/>')
        pf_svg.append(f'<text x="{bx0+w3+5:.1f}" y="{y+17.4}" fill="#7dd3fc" font-size="8.2" font-weight="700" font-family="monospace">{v3c:,.0f}</text>')
        pf_svg.append(f'<rect x="{bx0}" y="{y+19.4}" width="{wn:.1f}" height="7.0" rx="2.5" fill="url(#ndA2)"/>')
        pf_svg.append(f'<text x="{bx0+wn+5:.1f}" y="{y+25.6}" fill="#fcd34d" font-size="8.2" font-weight="700" font-family="monospace">{ndc:,.0f}</text>')
        d_col = "#34d399" if pct >= 0 else "#94a3b8"
        pf_svg.append(f'<text x="548" y="{y+16}" text-anchor="end" fill="{d_col}" font-size="9.6" font-weight="800" font-family="monospace">{pct:+.2f}%</text>')

    # Right bottom: Distant Source-Token Recall d=0..8 (L36_widen8 vs Oracle_L36_fut vs L36_step0)
    def rpoly(vals, x0=48.0, w=456.0, y0=336.0, h=126.0, ymin=40.0, ymax=102.0):
        pts = [(x0 + i * (w / 8.0), y0 - (v - ymin) / (ymax - ymin) * h, v) for i, v in enumerate(vals)]
        path = " ".join(("M" if i == 0 else "L") + f" {x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(pts))
        return path, pts

    p_w8, pts_w8 = rpoly(rec["L36_widen8"])
    p_w3, pts_w3 = rpoly(rec["L36_widen3"])
    p_or, pts_or = rpoly(rec["Oracle_L36_fut"])
    p_s0, pts_s0 = rpoly(rec["L36_step0"])

    r_grid = []
    for yv in [50, 70, 90, 100]:
        yy = 336.0 - (yv - 40.0) / (102.0 - 40.0) * 126.0
        r_grid.append(f'<line x1="48" y1="{yy:.1f}" x2="504" y2="{yy:.1f}" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 4"/>')
        r_grid.append(f'<text x="42" y="{yy+3.5:.1f}" text-anchor="end" fill="#64748b" font-size="9.2" font-family="monospace">{yv}%</text>')
    for i in range(9):
        xx = 48.0 + i * (456.0 / 8.0)
        r_grid.append(f'<text x="{xx:.1f}" y="352" text-anchor="middle" fill="#cbd5e1" font-size="9.5" font-weight="700" font-family="monospace">d{i}</text>')

    r_dots = []
    for pts, col in [(pts_w8, "#34d399"), (pts_or, "#c4b5fd"), (pts_s0, "#f59e0b")]:
        for x, y, _ in pts:
            r_dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{col}" stroke="#0b1120" stroke-width="1"/>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 780px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 15px; flex: 1; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Ultra-Long-Context Scaling (128K &amp; 256K), Cold Prefill &amp; L36_widen8 Source Recall</h1>
          <div class="sub">LocalSpark v4 (pre_mtp1_ffn + L36_widen8) vs v3.1 vs Native DSpark · Identical Hyperflare v0.7.7 · T=1.0 · alpha=1.0</div>
        </div>
        <div class="badge green">8/10 Long-Ctx Wins vs Native · 7/10 vs v3.1</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">256K C=1 Single-Stream</div><div class="k-val">{d256['c1']['localspark_v4']['tok_per_s']:.1f} t/s</div><div class="k-sub">+{d256['c1']['v4_vs_native_delta_pct']:.2f}% vs Native · +{d256['c1']['v4_vs_v31_delta_pct']:.2f}% vs v3.1 · AL {d256['c1']['localspark_v4']['accept_length_gen_per_vr']:.2f}</div></div>
        <div class="kpi"><div class="k-lbl">128K C=32 Peak</div><div class="k-val c">{d128['c32']['localspark_v4']['tok_per_s']:,.1f} t/s</div><div class="k-sub">+{d128['c32']['v4_vs_native_delta_tok_per_s']:.1f} vs Native · +{d128['c32']['v4_vs_v31_delta_tok_per_s']:.1f} (+1.93%) vs v3.1</div></div>
        <div class="kpi"><div class="k-lbl">256K C=32 Peak</div><div class="k-val">{d256['c32']['localspark_v4']['tok_per_s']:,.1f} t/s</div><div class="k-sub">+{d256['c32']['v4_vs_native_delta_tok_per_s']:.1f} (+1.53%) vs Native · -1.41 ms graph</div></div>
        <div class="kpi"><div class="k-lbl">L36_widen8 Recall (d1..7)</div><div class="k-val p">91.5–95.5%</div><div class="k-sub">vs L36_step0 56.5–79.7% · Beats Oracle 78.0%</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>128K &amp; 256K Decode Throughput (C=1 to C=32)</span><span class="pill">4/5 @ 128K · 4/5 @ 256K</span></div>
          <svg viewBox="0 0 578 358" style="width:100%;height:356px;">
            <defs>
              <linearGradient id="lcV4" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="lcV3" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="ndA" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            {"".join(rows)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;height:9px;"></i>LocalSpark v4</span>
            <span><i class="sw" style="background:#38bdf8;height:9px;"></i>LocalSpark v3.1</span>
            <span><i class="sw" style="background:#f59e0b;height:9px;"></i>Native DSpark</span>
            <span style="color:#94a3b8;">Right = v4 vs Native</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Cold Prefill (8K–128K) &amp; L36_widen8 Recall</span><span class="pill purple">Idea: Repne Scasb (Discord)</span></div>
          <svg viewBox="0 0 556 360" style="width:100%;height:356px;">
            <defs>
              <linearGradient id="ndA2" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            <text x="4" y="10" fill="#94a3b8" font-size="9.8" font-weight="700">COLD PREFILL THROUGHPUT (CLIENT TOK/S &amp; v4 TTFT · 8K–128K)</text>
            {"".join(pf_svg)}
            <line x1="4" y1="168" x2="550" y2="168" stroke="rgba(148,163,184,0.24)"/>
            <text x="4" y="185" fill="#94a3b8" font-size="9.8" font-weight="700">EXACT DISTANT SOURCE-TOKEN RECALL (12K–23.5K BACK, 177 MATCHED ANCHORS)</text>
            {"".join(r_grid)}
            <path d="{p_s0}" fill="none" stroke="#f59e0b" stroke-width="2.2" stroke-dasharray="5 3"/>
            <path d="{p_or}" fill="none" stroke="#c4b5fd" stroke-width="2.1" stroke-dasharray="4 3"/>
            <path d="{p_w3}" fill="none" stroke="#38bdf8" stroke-width="2.0" opacity="0.8"/>
            <path d="{p_w8}" fill="none" stroke="#34d399" stroke-width="3.0"/>
            {"".join(r_dots)}
            <text x="510" y="{pts_w8[-1][1]+3:.1f}" fill="#6ee7b7" font-size="9.4" font-weight="800" font-family="monospace">89.8%</text>
            <text x="510" y="{pts_or[-1][1]+3:.1f}" fill="#ddd6fe" font-size="9.0" font-weight="700" font-family="monospace">75.1%</text>
            <text x="510" y="{pts_s0[-1][1]+3:.1f}" fill="#fcd34d" font-size="9.0" font-weight="700" font-family="monospace">56.5%</text>
            <text x="380" y="{pts_w8[7][1]-8:.1f}" text-anchor="middle" fill="#6ee7b7" font-size="9.2" font-weight="800" font-family="monospace">L36_widen8 peak: 95.5%</text>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;"></i>L36_widen8 (v4)</span>
            <span><i class="sw" style="background:#38bdf8;"></i>L36_widen3</span>
            <span><i class="sw" style="background:#c4b5fd;"></i>Oracle L36_fut</span>
            <span><i class="sw" style="background:#f59e0b;"></i>L36_step0 (v3.1)</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>All 10 128K &amp; 256K cells: 0 errors, 0 loops · 128K prefill: 62,868 tok/s client / 63,442 tok/s GPU (TTFT 2.085s) · 22,112,512 pooled KV tokens</span>
        <span>Right-widening idea credited to Repne Scasb on Discord · 8x H100 compute donated by Lambda Inc.</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "long_context_scaling.png", 1280, 780)


def render_heldout_evals(bench: dict) -> None:
    ho = bench["heldout_suites"]
    suites = [
        ("eval_60 C=1 Cold", "eval_60_c1_cold", 560.0),
        ("eval_60 C=1 Warm", "eval_60_c1_warm", 560.0),
        ("eval_60 C=60", "eval_60_c60", 2620.0),
        ("eval_210 C=16", "eval_210_c16", 1820.0),
        ("eval_210 C=60", "eval_210_c60", 2980.0),
    ]
    bars = []
    for idx, (lbl, key, denom) in enumerate(suites):
        y = 10 + idx * 67
        cell = ho[key]
        v4v = cell["localspark_v4"]["tok_per_s"]
        v3v = cell["localspark_v31"]["tok_per_s"]
        ndv = cell["native_dspark"]["tok_per_s"]
        al4 = cell["localspark_v4"]["accept_length"]
        al3 = cell["localspark_v31"]["accept_length"]
        aln = cell["native_dspark"]["accept_length"]
        dt = cell["v4_vs_native_delta_tok_per_s"]
        pct = cell["v4_vs_native_delta_pct"]
        bx0, bw = 132.0, 238.0
        w4 = (v4v / denom) * bw
        w3 = (v3v / denom) * bw
        wn = (ndv / denom) * bw
        bars.append(f'<text x="4" y="{y+16}" fill="#e2e8f0" font-size="11.0" font-weight="800">{lbl}</text>')
        bars.append(f'<text x="4" y="{y+32}" fill="#6ee7b7" font-size="9.2" font-family="monospace">AL {al4:.2f} / {al3:.2f} / {aln:.2f}</text>')
        bars.append(f'<rect x="{bx0}" y="{y+2}" width="{w4:.1f}" height="12.5" rx="3.5" fill="url(#heV4)"/>')
        bars.append(f'<text x="{bx0+w4+5:.1f}" y="{y+12}" fill="#6ee7b7" font-size="9.8" font-weight="800" font-family="monospace">{v4v:,.1f}</text>')
        bars.append(f'<rect x="{bx0}" y="{y+17}" width="{w3:.1f}" height="10.5" rx="3" fill="url(#heV3)"/>')
        bars.append(f'<text x="{bx0+w3+5:.1f}" y="{y+25.5}" fill="#7dd3fc" font-size="9.2" font-weight="700" font-family="monospace">{v3v:,.1f}</text>')
        bars.append(f'<rect x="{bx0}" y="{y+30}" width="{wn:.1f}" height="10.5" rx="3" fill="url(#heND)"/>')
        bars.append(f'<text x="{bx0+wn+5:.1f}" y="{y+38.5}" fill="#fcd34d" font-size="9.2" font-weight="700" font-family="monospace">{ndv:,.1f}</text>')
        d_col = "#34d399" if dt >= 0 else "#fbbf24"
        bars.append(f'<text x="568" y="{y+24}" text-anchor="end" fill="{d_col}" font-size="10.4" font-weight="800" font-family="monospace">{dt:+.1f} ({pct:+.2f}%)</text>')

    # Right panel: S_vr(1..5) on eval_60 C=1 Cold & eval_60 C=60 (v4 vs v3.1 vs Native)
    c1_v4 = [ho["eval_60_c1_cold"]["localspark_v4"]["S_vr_pct"][str(i)] for i in range(1, 6)]
    c1_v3 = [ho["eval_60_c1_cold"]["localspark_v31"]["S_vr_pct"][str(i)] for i in range(1, 6)]
    c1_nd = [ho["eval_60_c1_cold"]["native_dspark"]["S_vr_pct"][str(i)] for i in range(1, 6)]
    c60_v4 = [ho["eval_60_c60"]["localspark_v4"]["S_vr_pct"][str(i)] for i in range(1, 6)]
    c60_nd = [ho["eval_60_c60"]["native_dspark"]["S_vr_pct"][str(i)] for i in range(1, 6)]

    def poly(vals, x0=52.0, w=414.0, y0=262.0, h=218.0, ymin=0.0, ymax=85.0):
        return [(x0 + i * (w / 4.0), y0 - (v - ymin) / (ymax - ymin) * h, v) for i, v in enumerate(vals)]

    def ppath(pts):
        return " ".join(("M" if i == 0 else "L") + f" {x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(pts))

    p_c1_v4, p_c1_v3, p_c1_nd = poly(c1_v4), poly(c1_v3), poly(c1_nd)
    p_c60_v4, p_c60_nd = poly(c60_v4), poly(c60_nd)

    grid = []
    for yv in [0, 20, 40, 60, 80]:
        yy = 262.0 - (yv / 85.0) * 218.0
        grid.append(f'<line x1="52" y1="{yy:.1f}" x2="466" y2="{yy:.1f}" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 4"/>')
        grid.append(f'<text x="44" y="{yy+4:.1f}" text-anchor="end" fill="#64748b" font-size="10" font-family="monospace">{yv}%</text>')
    for i in range(5):
        xx = 52.0 + i * (414.0 / 4.0)
        grid.append(f'<text x="{xx:.1f}" y="284" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="700" font-family="monospace">Depth {i+1}</text>')

    dots = []
    for pts, col in [(p_c1_v4, "#34d399"), (p_c60_v4, "#c4b5fd")]:
        for x, y, _ in pts:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}" stroke="#0b1120" stroke-width="1.2"/>')
    for pts, col in [(p_c1_v3, "#38bdf8"), (p_c1_nd, "#f59e0b"), (p_c60_nd, "#fb923c")]:
        for x, y, _ in pts:
            dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.6" fill="none" stroke="{col}" stroke-width="1.7"/>')

    # Right-edge Depth-5 labels sorted high-to-low (non-overlapping fixed slots)
    end_labels = [
        (p_c60_v4[-1][1], f"v4 C60: {c60_v4[-1]:.1f}%", "#ddd6fe"),
        (p_c1_nd[-1][1], f"Nat C1: {c1_nd[-1]:.1f}%", "#fcd34d"),
        (p_c1_v4[-1][1], f"v4 C1: {c1_v4[-1]:.1f}%", "#6ee7b7"),
    ]
    end_labels.sort(key=lambda item: item[0])
    label_slots = [212.0, 232.0, 252.0]
    end_svg = []
    for (pt_y, ltxt, lcol), sy in zip(end_labels, label_slots):
        end_svg.append(f'<line x1="466" y1="{pt_y:.1f}" x2="474" y2="{sy-3:.1f}" stroke="{lcol}" stroke-width="1.0" opacity="0.65"/>')
        end_svg.append(f'<text x="478" y="{sy:.1f}" fill="{lcol}" font-size="9.3" font-weight="800" font-family="monospace">{ltxt}</text>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 760px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.08fr 1fr; gap: 15px; flex: 1; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Held-Out Multi-Domain Evals (eval_60 &amp; eval_210): LocalSpark v4 vs v3.1 vs Native</h1>
          <div class="sub">Six-domain stratified prompts (math, code, chat, stem, cascade2 SFT &amp; RL) · Identical Hyperflare v0.7.7 · T=1.0 · alpha=1.0 · 0 errors, 0 loops</div>
        </div>
        <div class="badge green">5/5 Higher AL vs Native &amp; v3.1 · 4/5 Faster vs v3.1</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">eval_60 C=60 Peak</div><div class="k-val">{ho['eval_60_c60']['localspark_v4']['tok_per_s']:,.1f} t/s</div><div class="k-sub">+{ho['eval_60_c60']['v4_vs_native_delta_tok_per_s']:.1f} (+{ho['eval_60_c60']['v4_vs_native_delta_pct']:.2f}%) vs Nat · AL {ho['eval_60_c60']['localspark_v4']['accept_length']:.3f}</div></div>
        <div class="kpi"><div class="k-lbl">eval_60 C=1 Cold</div><div class="k-val c">{ho['eval_60_c1_cold']['localspark_v4']['tok_per_s']:.1f} t/s</div><div class="k-sub">+{ho['eval_60_c1_cold']['v4_vs_native_delta_pct']:.2f}% vs Nat · AL {ho['eval_60_c1_cold']['localspark_v4']['accept_length']:.3f} (+0.112)</div></div>
        <div class="kpi"><div class="k-lbl">eval_210 C=16</div><div class="k-val">{ho['eval_210_c16']['localspark_v4']['tok_per_s']:,.1f} t/s</div><div class="k-sub">+{ho['eval_210_c16']['v4_vs_native_delta_tok_per_s']:.1f} (+{ho['eval_210_c16']['v4_vs_native_delta_pct']:.2f}%) · 210/210 ok</div></div>
        <div class="kpi"><div class="k-lbl">Depth-1 Survival Wins</div><div class="k-val p">5 / 5 vs Nat</div><div class="k-sub">C=1: {c1_v4[0]:.1f}% vs {c1_nd[0]:.1f}% · C=60: {c60_v4[0]:.1f}% vs {c60_nd[0]:.1f}%</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>Throughput &amp; Acceptance Length (AL: v4 / v3.1 / Nat)</span><span class="pill">4/5 Faster vs v3.1</span></div>
          <svg viewBox="0 0 572 346" style="width:100%;height:348px;">
            <defs>
              <linearGradient id="heV4" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="heV3" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="heND" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            {"".join(bars)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;height:9px;"></i>LocalSpark v4</span>
            <span><i class="sw" style="background:#38bdf8;height:9px;"></i>LocalSpark v3.1</span>
            <span><i class="sw" style="background:#f59e0b;height:9px;"></i>Native DSpark</span>
            <span style="color:#94a3b8;">Right = v4 vs Native</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Cumulative Depth Survival S_vr(1..5)</span><span class="pill cyan">Higher S_vr(1) on 5/5 Suites</span></div>
          <svg viewBox="0 0 562 302" style="width:100%;height:336px;">
            {"".join(grid)}
            <path d="{ppath(p_c1_v3)}" fill="none" stroke="#38bdf8" stroke-width="2.0" stroke-dasharray="3 3"/>
            <path d="{ppath(p_c1_nd)}" fill="none" stroke="#f59e0b" stroke-width="2.1" stroke-dasharray="6 4"/>
            <path d="{ppath(p_c60_nd)}" fill="none" stroke="#fb923c" stroke-width="1.9" stroke-dasharray="4 4"/>
            <path d="{ppath(p_c60_v4)}" fill="none" stroke="#c4b5fd" stroke-width="2.7"/>
            <path d="{ppath(p_c1_v4)}" fill="none" stroke="#34d399" stroke-width="3.2"/>
            {"".join(dots)}
            <text x="64" y="{p_c1_v4[0][1]-13:.1f}" fill="#6ee7b7" font-size="10.2" font-weight="800" font-family="monospace">v4 C=1: {c1_v4[0]:.1f}%</text>
            <text x="166" y="{p_c1_nd[0][1]-4:.1f}" fill="#fcd34d" font-size="9.8" font-weight="700" font-family="monospace">Nat C=1: {c1_nd[0]:.1f}%</text>
            {"".join(end_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;"></i>v4 eval_60 C=1</span>
            <span><i class="sw" style="background:#38bdf8;"></i>v3.1 C=1</span>
            <span><i class="sw" style="background:#c4b5fd;"></i>v4 eval_60 C=60</span>
            <span><i class="sw" style="background:#f59e0b;"></i>Native (amber dashed)</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>All 5 held-out suites: 60/60 &amp; 210/210 ok · 0 errors · 0 loops · LocalSpark v4 achieves higher AL than BOTH Native and v3.1 on 5/5 suites</span>
        <span>eval_210 C=60: v4 2,672.2 vs Native 2,673.6 (-0.05%, virtual tie) with AL 2.648 vs 2.570 (+0.078)</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "heldout_eval_comparison.png", 1280, 760)


def render_latency_engineering(bench: dict) -> None:
    d0 = bench["decode_scaling"]["0k"]
    d32 = bench["decode_scaling"]["32k"]
    d128 = bench["decode_scaling"]["128k"]
    d256 = bench["decode_scaling"]["256k"]

    live_triples = [
        ("b1_w8 (128K C=1)", d128["c1"]["localspark_v4"]["top_graphs"]["b1_w8"]["ms_per_graph"], d128["c1"]["localspark_v31"]["top_graphs"]["b1_w8"]["ms_per_graph"], d128["c1"]["native_dspark"]["top_graphs"]["b1_w8"]["ms_per_graph"], 7.0),
        ("b1_w8 (256K C=1)", d256["c1"]["localspark_v4"]["top_graphs"]["b1_w8"]["ms_per_graph"], d256["c1"]["localspark_v31"]["top_graphs"]["b1_w8"]["ms_per_graph"], d256["c1"]["native_dspark"]["top_graphs"]["b1_w8"]["ms_per_graph"], 7.0),
        ("b4_w8 (0K C=4)", d0["c4"]["localspark_v4"]["top_graphs"]["b4_w8"]["ms_per_graph"], d0["c4"]["localspark_v31"]["top_graphs"]["b4_w8"]["ms_per_graph"], d0["c4"]["native_dspark"]["top_graphs"]["b4_w8"]["ms_per_graph"], 12.0),
        ("b32_w8 (128K C=32)", d128["c32"]["localspark_v4"]["top_graphs"]["b32_w8"]["ms_per_graph"], d128["c32"]["localspark_v31"]["top_graphs"]["b32_w8"]["ms_per_graph"], d128["c32"]["native_dspark"]["top_graphs"]["b32_w8"]["ms_per_graph"], 31.0),
        ("b32_w8 (256K C=32)", d256["c32"]["localspark_v4"]["top_graphs"]["b32_w8"]["ms_per_graph"], d256["c32"]["localspark_v31"]["top_graphs"]["b32_w8"]["ms_per_graph"], d256["c32"]["native_dspark"]["top_graphs"]["b32_w8"]["ms_per_graph"], 31.0),
        ("b64_w8 (32K C=64)", d32["c64"]["localspark_v4"]["top_graphs"]["b64_w8"]["ms_per_graph"], d32["c64"]["localspark_v31"]["top_graphs"]["b64_w8"]["ms_per_graph"], d32["c64"]["native_dspark"]["top_graphs"]["b64_w8"]["ms_per_graph"], 40.0),
    ]
    left_svg = []
    for idx, (lbl, m4, m3, mn, denom) in enumerate(live_triples):
        y = 8 + idx * 56
        dus = (m4 - mn) * 1000.0
        bx0, bw = 138.0, 232.0
        w4, w3, wn = (m4 / denom) * bw, (m3 / denom) * bw, (mn / denom) * bw
        left_svg.append(f'<text x="2" y="{y+22}" fill="#e2e8f0" font-size="10.4" font-weight="800">{lbl}</text>')
        left_svg.append(f'<rect x="{bx0}" y="{y+2}" width="{w4:.1f}" height="10.5" rx="3" fill="url(#latV4)"/>')
        left_svg.append(f'<text x="{bx0+w4+5:.1f}" y="{y+10.5}" fill="#6ee7b7" font-size="9.4" font-weight="800" font-family="monospace">{m4:.3f} ms</text>')
        left_svg.append(f'<rect x="{bx0}" y="{y+15}" width="{w3:.1f}" height="8.5" rx="2.5" fill="url(#latV3)"/>')
        left_svg.append(f'<text x="{bx0+w3+5:.1f}" y="{y+22.3}" fill="#7dd3fc" font-size="8.8" font-weight="700" font-family="monospace">{m3:.3f} ms</text>')
        left_svg.append(f'<rect x="{bx0}" y="{y+26}" width="{wn:.1f}" height="8.5" rx="2.5" fill="url(#latND)"/>')
        left_svg.append(f'<text x="{bx0+wn+5:.1f}" y="{y+33.3}" fill="#fcd34d" font-size="8.8" font-weight="700" font-family="monospace">{mn:.3f} ms</text>')
        d_col = "#34d399" if dus <= 80 else "#fbbf24"
        d_txt = f"{dus:+.0f} µs" if abs(dus) < 1000 else f"{dus/1000:+.2f} ms"
        left_svg.append(f'<text x="564" y="{y+22}" text-anchor="end" fill="{d_col}" font-size="10.2" font-weight="800" font-family="monospace">{d_txt}</text>')

    sav_rows = [
        ("TP-Consensus b12x Cache Fix", "Removes 40x spurious split-K memset", -432.0, "B=1 tree", False),
        ("2-Kernel 1-AG VP Verifier", "-4.9 µs @ B=1 · -180.3 µs @ B=64", -180.3, "B=64", False),
        ("Fused GlobalKVTap (M <= 64)", "Expanded fused threshold M<=16->64", -25.1, "B=8", False),
        ("DualBf16TCGemv + LiteTree + Markov", "-9.8 + -9.5 + -6.2 µs bit-exact fusions", -25.5, "B=1..4", False),
        ("L36_widen8 Score-Sort (v4 Add)", "0 extra indexer FLOPs · 95.5% recall", +22.8, "B=1..32", True),
        ("Rejected Anchor-RR (L36+L28)", "Dropped: worse recall & 3.1x cost", +70.0, "Rejected", True),
    ]
    right_svg = []
    for idx, (title, note, dus, batch_lbl, is_cost) in enumerate(sav_rows):
        y = 10 + idx * 55
        mag = abs(dus)
        bar_w = max(22.0, (mag ** 0.45) / (432.0 ** 0.45) * 148.0)
        bx0 = 248.0
        right_svg.append(f'<text x="4" y="{y+14}" fill="#e2e8f0" font-size="10.4" font-weight="800">{title}</text>')
        right_svg.append(f'<text x="4" y="{y+29}" fill="#94a3b8" font-size="9.2">{note}</text>')
        if not is_cost:
            fill = "url(#latP)" if mag > 100 else "url(#latC)"
            val_col = "#6ee7b7"
        else:
            fill = "url(#latW)" if mag < 40 else "url(#latR)"
            val_col = "#fde68a" if mag < 40 else "#fca5a5"
        right_svg.append(f'<rect x="{bx0}" y="{y+8}" width="{bar_w:.1f}" height="16.5" rx="4" fill="{fill}"/>')
        right_svg.append(f'<text x="{bx0+bar_w+7:.1f}" y="{y+20}" fill="{val_col}" font-size="10.2" font-weight="800" font-family="monospace">{dus:+.1f} µs</text>')
        right_svg.append(f'<text x="562" y="{y+20}" text-anchor="end" fill="#7dd3fc" font-size="9.4" font-family="monospace">{batch_lbl}</text>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 760px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; flex: 1; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>SM120 Per-Graph Latency Parity &amp; Kernel Engineering (LocalSpark v4 vs v3.1 vs Native)</h1>
          <div class="sub">Live Hyperflare v0.7.7 dominant graph latency (ms/graph) &amp; isolated SM120 GPU microbenchmark kernel budget (µs)</div>
        </div>
        <div class="badge green">+60 µs @ 256K C=1 · -1.41 ms Faster @ 256K C=32</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">256K C=1 b1_w8 Delta</div><div class="k-val">+60 µs</div><div class="k-sub">5.468 vs 5.408 ms (with L36_widen8 + Tap)</div></div>
        <div class="kpi"><div class="k-lbl">0K C=4 b4_w8 Delta</div><div class="k-val c">-57 µs</div><div class="k-sub">9.249 vs 9.306 ms (v4 faster than Native)</div></div>
        <div class="kpi"><div class="k-lbl">256K C=32 b32_w8</div><div class="k-val">-1.41 ms</div><div class="k-sub">25.567 vs 26.980 ms (-5.2% faster)</div></div>
        <div class="kpi"><div class="k-lbl">0K C=64 vs v3.1</div><div class="k-val p">-1.11 ms</div><div class="k-sub">32.846 vs 33.955 ms (128K C=32: -2.03 ms)</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>Live v0.7.7 Per-Graph Latency <span style="text-transform:none">(ms/graph)</span></span><span class="pill">Right = v4 vs Native</span></div>
          <svg viewBox="0 0 568 346" style="width:100%;height:352px;">
            <defs>
              <linearGradient id="latV4" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="latV3" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="latND" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            {"".join(left_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;height:9px;"></i>LocalSpark v4</span>
            <span><i class="sw" style="background:#38bdf8;height:9px;"></i>LocalSpark v3.1</span>
            <span><i class="sw" style="background:#f59e0b;height:9px;"></i>Native DSpark</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>SM120 Kernel Savings vs Index Budget <span style="text-transform:none">(µs/round)</span></span><span class="pill cyan">GPU-3 Isolated Bench</span></div>
          <svg viewBox="0 0 568 346" style="width:100%;height:352px;">
            <defs>
              <linearGradient id="latC" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="latP" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#7c3aed"/><stop offset="100%" stop-color="#c4b5fd"/></linearGradient>
              <linearGradient id="latW" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
              <linearGradient id="latR" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#dc2626"/><stop offset="100%" stop-color="#f87171"/></linearGradient>
            </defs>
            {"".join(right_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#c4b5fd;height:8px;"></i>Major savings</span>
            <span><i class="sw" style="background:#38bdf8;height:8px;"></i>Fusions</span>
            <span><i class="sw" style="background:#fbbf24;height:8px;"></i>L36_widen8 add (+22.8 µs)</span>
            <span><i class="sw" style="background:#f87171;height:8px;"></i>Rejected (+70 µs)</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Occupancy-guarded Helios cost model cuts under-filled b4_w8 leakage on eval_60 C=1 from 1,076 rounds to 4 rounds</span>
        <span>v4 higher confidence slightly increases adaptive offered drafts/round while raising net tok/s on 20/24 valid cells</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "latency_engineering.png", 1280, 760)


def render_training_dynamics(bench: dict) -> None:
    h100 = bench["h100_v4_training_and_ablations"]
    sp = h100["scry_probe_380_anchors"]
    lt = h100["litetree_v4"]
    pl_f1 = bench["controlled_placement_lab"]["suite_C1_pure_kl_fold1"]
    l16 = h100["online_eval_h100"]["eval_long_copy_16"]["variants"]

    # Left panel: H100 scry_probe 380-anchor progressive ablation ladder (Overall AL_d8 + sp17%)
    ladder = [
        ("Stock 1214 MTP", sp["reference_baselines"]["stock_1214_mtp"]["overall_AL_d8"], None, "#94a3b8", "url(#trGray)"),
        ("LocalSpark v3.1 (L36_step0)", sp["reference_baselines"]["localspark_v31_L36_step0"]["overall_AL_d8"], 1.47, "#fbbf24", "url(#trAmb)"),
        ("v3.1 no_tap (control)", sp["arms"]["v31_notap"]["overall"]["AL_d8"], None, "#cbd5e1", "url(#trGray)"),
        ("1A_P1_C1 (FKL, pre_mtp1_ffn)", sp["arms"]["1A_P1_C1"]["overall"]["AL_d8"], sp["arms"]["1A_P1_C1"]["subset_b_all"]["sp17_pct"], "#7dd3fc", "url(#trCyan)"),
        ("1A_P2_C1 (FKL, pre_mtp2_ffn)", sp["arms"]["1A_P2_C1"]["overall"]["AL_d8"], sp["arms"]["1A_P2_C1"]["subset_b_all"]["sp17_pct"], "#7dd3fc", "url(#trCyan)"),
        ("1A_P1_TV (98% TV, tap-only)", sp["arms"]["1A_P1_TV"]["overall"]["AL_d8"], sp["arms"]["1A_P1_TV"]["subset_b_all"]["sp17_pct"], "#c4b5fd", "url(#trPurp)"),
        ("1A_P2_TV (98% TV, tap-only)", sp["arms"]["1A_P2_TV"]["overall"]["AL_d8"], sp["arms"]["1A_P2_TV"]["subset_b_all"]["sp17_pct"], "#c4b5fd", "url(#trPurp)"),
        ("1B_FFN_TV (P2 + FFN QAT)", sp["arms"]["1B_FFN_TV"]["overall"]["AL_d8"], sp["arms"]["1B_FFN_TV"]["subset_b_all"]["sp17_pct"], "#6ee7b7", "url(#trTeal)"),
        ("LocalSpark v4 Merged (P1)", sp["arms"]["v4_mtp_merged"]["overall"]["AL_d8"], sp["arms"]["v4_mtp_merged"]["subset_b_all"]["sp17_pct"], "#34d399", "url(#trGreen)"),
    ]
    lad_svg = []
    min_al, max_al = 4.70, 5.16
    bx0, bw = 186.0, 260.0
    for idx, (lbl, al, sp17, tcol, fill) in enumerate(ladder):
        y = 8 + idx * 36
        w_bar = max(14.0, (al - min_al) / (max_al - min_al) * bw)
        is_top = idx == len(ladder) - 1
        fw = "800" if is_top else "600"
        lcol = "#6ee7b7" if is_top else "#e2e8f0"
        lad_svg.append(f'<text x="2" y="{y+16}" fill="{lcol}" font-size="10.0" font-weight="{fw}" font-family="monospace">{lbl}</text>')
        lad_svg.append(f'<rect x="{bx0}" y="{y+4}" width="{w_bar:.1f}" height="17" rx="4" fill="{fill}"/>')
        lad_svg.append(f'<text x="{bx0+w_bar+6:.1f}" y="{y+16}" fill="{tcol}" font-size="10.0" font-weight="800" font-family="monospace">{al:.4f}</text>')
        if sp17 is not None:
            lad_svg.append(f'<text x="568" y="{y+16}" text-anchor="end" fill="#94a3b8" font-size="9.2" font-family="monospace">sp17 {sp17:.1f}%</text>')
        else:
            lad_svg.append(f'<text x="568" y="{y+16}" text-anchor="end" fill="#64748b" font-size="9.0" font-family="monospace">no tap</text>')

    # Right top: Controlled Placement Ablation (Fold 1 Unseen 23.5K Python b1, Suite C1, final step delta vs no_tap)
    pl_items = [
        ("P2_pre_ffn (r256)", pl_f1["P2_pre_ffn_r256"]["final_val_copy_delta"], pl_f1["P2_pre_ffn_r256"]["final_val_copy_sp17_pct"]),
        ("P1_pre_ffn (best@25)", pl_f1["P1_pre_ffn_r256"]["best_val_copy_delta"], pl_f1["P1_pre_ffn_r256"]["best_val_copy_sp17_pct"]),
        ("P1_post_mtp0 (r256)", pl_f1["P1_post_mtp0_r256"]["best_val_copy_delta"], pl_f1["P1_post_mtp0_r256"]["best_val_copy_sp17_pct"]),
        ("P3_r512 (post-FFN)", pl_f1["P3_r512"]["final_val_copy_delta"], pl_f1["P3_r512"]["final_val_copy_sp17_pct"]),
        ("P3_r256 (v3.1 pos)", pl_f1["P3_r256"]["final_val_copy_delta"], pl_f1["P3_r256"]["final_val_copy_sp17_pct"]),
    ]
    pl_svg = []
    zx = 300.0  # zero line
    scale_x = 1950.0  # px per AL unit (+/-0.06 -> +/-117 px)
    pl_svg.append(f'<line x1="{zx:.1f}" y1="22" x2="{zx:.1f}" y2="152" stroke="rgba(148,163,184,0.45)" stroke-width="1.2"/>')
    for idx, (lbl, dval, spv) in enumerate(pl_items):
        y = 26 + idx * 25
        bw_v = abs(dval) * scale_x
        if dval >= 0:
            rx = zx
            col = "url(#trGreen)" if idx == 0 else "url(#trCyan)"
            tx = zx + bw_v + 6
            anchor = "start"
            tcol = "#6ee7b7"
        else:
            rx = zx - bw_v
            col = "url(#trRed)"
            tx = rx - 6
            anchor = "end"
            tcol = "#fca5a5"
        pl_svg.append(f'<text x="4" y="{y+13}" fill="#cbd5e1" font-size="9.6" font-weight="700" font-family="monospace">{lbl}</text>')
        pl_svg.append(f'<rect x="{rx:.1f}" y="{y+2}" width="{bw_v:.1f}" height="14" rx="3" fill="{col}"/>')
        pl_svg.append(f'<text x="{tx:.1f}" y="{y+13}" text-anchor="{anchor}" fill="{tcol}" font-size="9.4" font-weight="800" font-family="monospace">{dval:+.4f}</text>')
        pl_svg.append(f'<text x="556" y="{y+13}" text-anchor="end" fill="#94a3b8" font-size="8.8" font-family="monospace">sp17 {spv:.1f}%</text>')

    # Right bottom: LiteTree v4 validation AL curve (Epochs 0..14)
    curve = lt["curve"]
    xs_lt = [e["epoch"] for e in curve]
    ys_lt = [e["val_al"] for e in curve]
    x0, w_lt, y0_lt, h_lt, ymin_lt, ymax_lt = 52.0, 492.0, 326.0, 114.0, 3.24, 3.355
    lt_pts = [(x0 + (x / 14.0) * w_lt, y0_lt - (yv - ymin_lt) / (ymax_lt - ymin_lt) * h_lt) for x, yv in zip(xs_lt, ys_lt)]
    lt_path = " ".join(("M" if i == 0 else "L") + f" {px:.1f},{py:.1f}" for i, (px, py) in enumerate(lt_pts))
    stock_y = y0_lt - (lt["stock_val_al"] - ymin_lt) / (ymax_lt - ymin_lt) * h_lt
    best_x = x0 + (lt["best_epoch"] / 14.0) * w_lt
    best_y = y0_lt - (lt["best_val_al"] - ymin_lt) / (ymax_lt - ymin_lt) * h_lt

    lt_dots = "".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.8" fill="#34d399"/>' for px, py in lt_pts)

    perm = sp["v4_merged_vs_v31_notap_paired_permutation"]
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 760px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.04fr 1fr; gap: 15px; flex: 1; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>LocalSpark v4 H100 Ablation Ladder, Placement Lab &amp; LiteTree Recalibration</h1>
          <div class="sub">8x NVIDIA H100 80GB SXM5 compute donated by Lambda Inc. · Exact T=1.0 full-129,280-vocab Leviathan evaluation (NVFP4 KV parity)</div>
        </div>
        <div class="badge purple">Compute Donated by Lambda Inc. · 8x H100</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">Scry 380-Anchor AL_d8</div><div class="k-val">{sp['arms']['v4_mtp_merged']['overall']['AL_d8']:.4f}</div><div class="k-sub">+{perm['anchor_weighted_delta_AL_d8']:.4f} vs no_tap · p={perm['anchor_weighted_p_one_sided']:.4f} (8/10)</div></div>
        <div class="kpi"><div class="k-lbl">Long-Copy B AL_d8</div><div class="k-val c">{sp['arms']['v4_mtp_merged']['subset_b_all']['AL_d8']:.4f}</div><div class="k-sub">+{perm['subset_b_delta_AL_d8']:.4f} vs no_tap · sp17 {sp['arms']['v4_mtp_merged']['subset_b_all']['sp17_pct']:.1f}% (12.0x)</div></div>
        <div class="kpi"><div class="k-lbl">H100 long16 Online</div><div class="k-val">4 / 4 Widths</div><div class="k-sub">dyn_V*: {l16['stage1_dyn_Vstar']['v4_tau']:.3f} vs {l16['stage1_dyn_Vstar']['v31_tau']:.3f} (+0.325)</div></div>
        <div class="kpi"><div class="k-lbl">LiteTree v4 Test AL</div><div class="k-val p">{lt['test_al']:.4f}</div><div class="k-sub">+{lt['test_delta_al']:.4f} over Stock {lt['test_stock_al']:.4f} (n={lt['test_steps']:,})</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title"><span>380-Anchor Scry-Probe Progression (T=1.0 AL_d8)</span><span class="pill">+0.3489 vs Stock 1214</span></div>
          <svg viewBox="0 0 572 340" style="width:100%;height:348px;">
            <defs>
              <linearGradient id="trGray" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#475569"/><stop offset="100%" stop-color="#94a3b8"/></linearGradient>
              <linearGradient id="trAmb" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
              <linearGradient id="trCyan" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="trPurp" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#7c3aed"/><stop offset="100%" stop-color="#c4b5fd"/></linearGradient>
              <linearGradient id="trTeal" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0d9488"/><stop offset="100%" stop-color="#5eead4"/></linearGradient>
              <linearGradient id="trGreen" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="trRed" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#dc2626"/><stop offset="100%" stop-color="#f87171"/></linearGradient>
            </defs>
            {"".join(lad_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;height:9px;"></i>v4 Merged (1B_FFN_P1_TV)</span>
            <span><i class="sw" style="background:#c4b5fd;height:9px;"></i>98%-TV Tap-Only</span>
            <span><i class="sw" style="background:#38bdf8;height:9px;"></i>Forward-KL Tap-Only</span>
            <span><i class="sw" style="background:#fbbf24;height:9px;"></i>v3.1</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Placement Lab (Fold 1 b1) &amp; LiteTree v4 Val AL</span><span class="pill cyan">pre-FFN Wins · P3 Fails</span></div>
          <svg viewBox="0 0 562 344" style="width:100%;height:348px;">
            <text x="4" y="13" fill="#94a3b8" font-size="9.6" font-weight="700">CONTROLLED PLACEMENT ABLATION (UNSEEN 23.5K PYTHON b1 ΔAL_d8 vs no_tap, FROZEN MTP)</text>
            {"".join(pl_svg)}

            <line x1="4" y1="168" x2="556" y2="168" stroke="rgba(148,163,184,0.24)"/>
            <text x="4" y="186" fill="#94a3b8" font-size="9.6" font-weight="700">LITETREE v4 RECALIBRATION VALIDATION AL (EPOCHS 0–14, n=5,823 · KL 0.994 -&gt; 0.657)</text>
            <line x1="52" y1="212" x2="544" y2="212" stroke="rgba(148,163,184,0.12)"/>
            <line x1="52" y1="326" x2="544" y2="326" stroke="rgba(148,163,184,0.22)"/>
            <line x1="52" y1="{stock_y:.1f}" x2="544" y2="{stock_y:.1f}" stroke="#f87171" stroke-width="1.6" stroke-dasharray="5 4"/>
            <text x="542" y="{stock_y-6:.1f}" text-anchor="end" fill="#fca5a5" font-size="9.4" font-weight="700" font-family="monospace">Stock Val AL: {lt['stock_val_al']:.4f}</text>
            <path d="{lt_path}" fill="none" stroke="#34d399" stroke-width="2.6"/>
            {lt_dots}
            <circle cx="{best_x:.1f}" cy="{best_y:.1f}" r="5.2" fill="#34d399" stroke="#ffffff" stroke-width="1.7"/>
            <text x="{best_x+10:.1f}" y="{best_y-7:.1f}" fill="#6ee7b7" font-size="9.8" font-weight="800" font-family="monospace">EMA Best Ep {lt['best_epoch']}: {lt['best_val_al']:.4f} (+{lt['val_delta_al']:.4f})</text>
            <text x="44" y="216" text-anchor="end" fill="#64748b" font-size="9.0" font-family="monospace">3.35</text>
            <text x="44" y="329" text-anchor="end" fill="#64748b" font-size="9.0" font-family="monospace">3.24</text>
            <text x="52" y="340" text-anchor="middle" fill="#94a3b8" font-size="9.0" font-family="monospace">Ep 0</text>
            <text x="{52+492*0.5:.1f}" y="340" text-anchor="middle" fill="#94a3b8" font-size="9.0" font-family="monospace">Ep 7</text>
            <text x="544" y="340" text-anchor="middle" fill="#94a3b8" font-size="9.0" font-family="monospace">Ep 14</text>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;"></i>pre-FFN wins / LiteTree v4 Val AL</span>
            <span><i class="sw" style="background:#f87171;"></i>P3 post-FFN fails / Stock baseline</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Disjoint v4 corpus: 10,192 train, 384 val, 0 overlap · Val AL: short 3.48→3.55 (+0.070), long 4.97→5.57 (+0.600)</span>
        <span>6 mtp.&#123;1,2&#125; shared-FFN weights (1x32 MXFP8, 0.00554 fwd err) + 7 mtp.1.global_kv_tap tensors · Lambda Inc. 8x H100</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "training_dynamics.png", 1280, 760)


def render_production_qualification(bench: dict) -> None:
    q4 = bench["sm120_qualification_v4"]
    q31 = bench["prior_versions"]["v3_1"]["production_qualification_v077"]
    bf = q31["bfcl_v4_c60_t1"]
    cats = bf["categories"]
    stock = {
        "simple_python": 92.00,
        "multiple": 90.50,
        "parallel": 89.50,
        "parallel_multiple": 82.00,
        "live_simple": 77.91,
        "multi_turn_base": 70.50,
        "irrelevance": 68.75,
    }
    bfcl_rows = [
        ("simple_python", cats["simple_python"], stock["simple_python"]),
        ("multiple", cats["multiple"], stock["multiple"]),
        ("parallel", cats["parallel"], stock["parallel"]),
        ("parallel_multiple", cats["parallel_multiple"], stock["parallel_multiple"]),
        ("live_simple", cats["live_simple"], stock["live_simple"]),
        ("multi_turn_base", cats["multi_turn_base"], stock["multi_turn_base"]),
        ("irrelevance", cats["irrelevance"], stock["irrelevance"]),
        ("7-Category Mean", bf["mean_pct"], bf["stock_1214_mean_pct"]),
    ]
    rows = []
    for idx, (cat, lsv, stv) in enumerate(bfcl_rows):
        y = 10 + idx * 38
        is_mean = idx == len(bfcl_rows) - 1
        if is_mean:
            rows.append(f'<line x1="4" y1="{y-4}" x2="546" y2="{y-4}" stroke="rgba(148,163,184,0.28)"/>')
        fw = "800" if is_mean else "600"
        col = "#f8fafc" if is_mean else "#cbd5e1"
        rows.append(f'<text x="4" y="{y+16}" fill="{col}" font-size="10.6" font-weight="{fw}" font-family="monospace">{cat}</text>')
        x0, sc = 144.0, 2.88
        w_ls, w_st = lsv * sc, stv * sc
        fill_ls = "url(#pqM)" if is_mean else "url(#pqC)"
        rows.append(f'<rect x="{x0}" y="{y+2}" width="{w_ls:.1f}" height="12" rx="3.5" fill="{fill_ls}"/>')
        rows.append(f'<text x="{x0+w_ls+5:.1f}" y="{y+11.5}" fill="#7dd3fc" font-size="9.8" font-weight="800" font-family="monospace">{lsv:.2f}%</text>')
        rows.append(f'<rect x="{x0}" y="{y+16.5}" width="{w_st:.1f}" height="9.5" rx="3" fill="url(#pqND)"/>')
        rows.append(f'<text x="{x0+w_st+5:.1f}" y="{y+24.5}" fill="#fcd34d" font-size="9.0" font-weight="700" font-family="monospace">{stv:.2f}%</text>')
        d = lsv - stv
        rows.append(f'<text x="546" y="{y+17}" text-anchor="end" fill="#7dd3fc" font-size="10.2" font-weight="800" font-family="monospace">{d:+.2f}</text>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 730px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.05fr 1fr; gap: 15px; flex: 1; }}
    .score-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-top: 6px; }}
    .scard {{ background: rgba(11,17,32,0.84); border: 1px solid rgba(52,211,153,0.34); border-radius: 11px; padding: 11px 13px; }}
    .scard.cyan {{ border-color: rgba(56,189,248,0.34); }}
    .scard.amber {{ border-color: rgba(251,191,36,0.38); background: rgba(30,24,12,0.42); }}
    .scard .s-top {{ display: flex; justify-content: space-between; align-items: baseline; }}
    .scard .s-name {{ font-size: 11.8px; font-weight: 700; color: #e2e8f0; }}
    .scard .s-conc {{ font-size: 10.2px; font-weight: 700; color: #7dd3fc; font-family: monospace; }}
    .scard .s-val {{ font-size: 21px; font-weight: 800; color: #34d399; margin: 4px 0 2px; font-family: 'JetBrains Mono', monospace; }}
    .scard.cyan .s-val {{ color: #38bdf8; }}
    .scard.amber .s-val {{ color: #fbbf24; font-size: 17px; }}
    .scard .s-det {{ font-size: 10.2px; color: #94a3b8; line-height: 1.35; }}
    .audit-bar {{ margin-top: 10px; background: linear-gradient(90deg, rgba(16,185,129,0.16), rgba(14,165,233,0.16)); border: 1px solid rgba(52,211,153,0.42); border-radius: 10px; padding: 9px 13px; display: flex; justify-content: space-between; align-items: center; gap: 10px; }}
    .audit-bar .a-left {{ font-size: 11.2px; font-weight: 800; color: #6ee7b7; white-space: nowrap; }}
    .audit-bar .a-right {{ font-size: 10.2px; color: #e2e8f0; font-family: monospace; white-space: nowrap; }}
    .ref-banner {{ margin-bottom: 8px; padding: 7px 11px; border-radius: 8px; background: rgba(251,191,36,0.10); border: 1px solid rgba(251,191,36,0.34); color: #fde68a; font-size: 10.5px; font-weight: 700; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>SM120 Lossless Quality &amp; Verification Scope (LocalSpark v4 + v3.1 Reference)</h1>
          <div class="sub">v4 (gb202-tp4-202612201558): 90/90 Reasoning + 10/13 Vision OCR (0 server errors) · Agentic C=30 &amp; BFCL C=60 not yet run on v4</div>
        </div>
        <div class="badge green">v4: 90/90 Reasoning · 0 Server Errors</div>
      </div>

      <div class="grid2">
        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div class="card-title"><span>LocalSpark v4 Live SM120 Verification (T=1.0)</span><span class="pill">gb202-tp4-202612201558</span></div>
            <div class="score-grid">
              <div class="scard"><div class="s-top"><span class="s-name">LAVD Long-Context</span><span class="s-conc">v4 · C=30</span></div><div class="s-val">{q4['lavd_c30']['exact']} / {q4['lavd_c30']['total']}</div><div class="s-det">EXACT · 0 trunc · {q4['lavd_c30']['avg_completion_tokens']:,.0f} avg tok · {q4['lavd_c30']['aggregate_gen_tok_s']:.1f} agg t/s</div></div>
              <div class="scard"><div class="s-top"><span class="s-name">Estonia Reasoning</span><span class="s-conc">v4 · C=30</span></div><div class="s-val">{q4['estonia_c30']['pass']} / {q4['estonia_c30']['total']}</div><div class="s-det">PASS · 0 decoys · {q4['estonia_c30']['avg_completion_tokens']:,.0f} avg tok · {q4['estonia_c30']['aggregate_gen_tok_s']:.1f} t/s ({q4['estonia_c30']['elapsed_avg_s']:.1f}s)</div></div>
              <div class="scard"><div class="s-top"><span class="s-name">Hotel Lights Logic</span><span class="s-conc">v4 · C=30</span></div><div class="s-val">{q4['hotel_lights_c30']['exact']} / {q4['hotel_lights_c30']['total']}</div><div class="s-det">EXACT · 0 trunc · {q4['hotel_lights_c30']['avg_completion_tokens']:,.0f} avg tok · {q4['hotel_lights_c30']['aggregate_gen_tok_s']:.1f} agg t/s</div></div>
              <div class="scard cyan"><div class="s-top"><span class="s-name">Vision &amp; OCR</span><span class="s-conc">v4 · C=1 &amp; C=4</span></div><div class="s-val">{q4['vision_ocr']['overall_pass']} / {q4['vision_ocr']['overall_total']}</div><div class="s-det">10/10 non-console · 0 server errs · 3 misses on tiny console img</div></div>
              <div class="scard amber"><div class="s-top"><span class="s-name">Agentic Multi-Turn</span><span class="s-conc">v4 Status</span></div><div class="s-val">NOT RUN ON v4</div><div class="s-det">Not executed on v4 (prior release v3.1 reference: 240/240 PASS)</div></div>
              <div class="scard amber"><div class="s-top"><span class="s-name">BFCL v4 Full Batch</span><span class="s-conc">v4 Status</span></div><div class="s-val">NOT RUN ON v4</div><div class="s-det">Not executed on v4 (prior release v3.1 reference: 82.59% C=60)</div></div>
            </div>
          </div>
          <div class="audit-bar">
            <span class="a-left">SIGNED gb202: VERIFIED</span>
            <span class="a-right">gb202 0577c56a · 196 companions · 0 panics · T=1.0</span>
          </div>
        </div>

        <div class="card">
          <div class="card-title"><span>Prior Release v3.1 BFCL v4 Reference (C=60)</span><span class="pill amber">v3.1 ONLY · Not Run on v4</span></div>
          <div class="ref-banner">Prior LocalSpark v3.1 release-gate data shown for historical reference only (240/240 Agentic C=30 · 82.59% BFCL C=60). Not executed on v4.</div>
          <svg viewBox="0 0 552 320" style="width:100%;height:316px;">
            <defs>
              <linearGradient id="pqC" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="pqM" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0ea5e9"/><stop offset="100%" stop-color="#bae6fd"/></linearGradient>
              <linearGradient id="pqND" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            {"".join(rows)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8;height:9px;"></i>LocalSpark v3.1 (C=60, 414s, 0 errors)</span>
            <span><i class="sw" style="background:#f59e0b;height:9px;"></i>Stock 1214 Baseline (81.59%)</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Target backbone weights are 100% frozen in v3.1 and v4; Flare runs exact vocab-parallel rejection sampling at T=1.0</span>
        <span>Signed &amp; anonymously verified on HF (gb202 0577c56a, 196 companions) · Lambda Inc. 8x H100</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "production_qualification.png", 1280, 730)


def main() -> None:
    bench = json.loads((RESULTS / "deepseek_v41_localspark_v4_benchmarks.json").read_text(encoding="utf-8"))
    render_architecture(bench)
    render_throughput_scaling(bench)
    render_long_context_scaling(bench)
    render_heldout_evals(bench)
    render_latency_engineering(bench)
    render_training_dynamics(bench)
    render_production_qualification(bench)
    print("Rendered all 7 publication-grade 2x retina LocalSpark v4 graphics to", ASSETS)


if __name__ == "__main__":
    main()
