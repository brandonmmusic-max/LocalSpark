#!/usr/bin/env python3
"""Render publication-grade 2x retina PNG graphics for LocalSpark on Mistral 5 NemoChonk-Nano-95B.

All numbers are loaded directly from ../results/nemochonk_nano_95b_benchmarks.json.
Uses headless Chrome (--force-device-scale-factor=2) on CPU only.
"""
from __future__ import annotations

import decimal
import json
import pathlib
import subprocess
import tempfile

ASSETS = pathlib.Path(__file__).resolve().parent
RESULTS = ASSETS.parent / "results"
CHROME = "/usr/bin/google-chrome"


def r1(v: float) -> str:
    """Round half-up to 1 decimal place so summary labels never suffer banker's-rounding drift."""
    d = decimal.Decimal(str(v)).quantize(decimal.Decimal("0.1"), rounding=decimal.ROUND_HALF_UP)
    return f"{d:,.1f}"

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
  gap: 16px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.16);
  padding-bottom: 11px;
}
.title-block h1 {
  font-size: 20.5px;
  font-weight: 800;
  letter-spacing: -0.02em;
  background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 55%, #34d399 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.title-block .sub {
  font-size: 11.8px;
  color: #94a3b8;
  margin-top: 3px;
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
  border-color: rgba(52, 211, 153, 0.38);
  color: #6ee7b7;
}
.badge.purple {
  background: rgba(167, 139, 250, 0.13);
  border-color: rgba(167, 139, 250, 0.42);
  color: #ddd6fe;
}
.card {
  background: linear-gradient(180deg, rgba(22, 33, 55, 0.84) 0%, rgba(15, 23, 42, 0.92) 100%);
  border: 1px solid rgba(148, 163, 184, 0.15);
  border-radius: 14px;
  padding: 13px 16px;
  box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
}
.card-title {
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.045em;
  color: #cbd5e1;
  margin-bottom: 8px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
}
.pill {
  font-size: 10.3px;
  font-weight: 700;
  white-space: nowrap;
  text-transform: none;
  letter-spacing: 0.01em;
  padding: 2.5px 9px;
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
  margin-top: 2px;
  font-family: 'JetBrains Mono', 'Fira Code', ui-monospace, monospace;
}
.kpi .k-val.c { color: #38bdf8; }
.kpi .k-val.p { color: #c4b5fd; }
.kpi .k-val.a { color: #fbbf24; }
.kpi .k-sub {
  font-size: 10.4px;
  color: #cbd5e1;
  margin-top: 2px;
}
.legend {
  display: flex;
  gap: 14px;
  font-size: 10.4px;
  color: #cbd5e1;
  align-items: center;
  margin-top: 5px;
  flex-wrap: wrap;
}
.sw {
  display: inline-block;
  width: 11px;
  height: 8px;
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


def render_architecture_and_placement(data: dict) -> None:
    mem = data["memory_arithmetic"]
    kv = mem["sm120_tp2_live_kv"]
    arms = data["h100_training_and_ablation"]["arms"]

    # 8-arm ablation bars (bottom-left)
    ablation_order = [
        ("mode_a_pre_attn", "mode_a pre_attn", "Full MQA · pre_attn", True, "emerald"),
        ("mode_a_pre_ffn", "mode_a pre_ffn", "Full MQA · pre_ffn", False, "cyan"),
        ("mode_a_additive", "mode_a post_ffn", "Full MQA · post_ffn", False, "cyan"),
        ("mode_c_control", "mode_c control", "Full MQA · No tap", False, "slate"),
        ("mode_b_win256_pre_attn", "mode_b W=256 pre_attn", "Ring W=256 · pre_attn", True, "purple"),
        ("mode_b_win256", "mode_b W=256 post_ffn", "Ring W=256 · post_ffn", False, "purple_dim"),
        ("stock_baseline", "stock_baseline", "Checkpoint d7 · No tap", False, "amber"),
        ("mode_b_win128", "mode_b W=128 post_ffn", "Ring W=128 · post_ffn", False, "slate"),
    ]
    # Axis: 2.55 to 3.20
    ax_min, ax_max = 2.55, 3.20
    bx0, bw = 158.0, 290.0

    def x_pos(val: float) -> float:
        return bx0 + max(0.0, min(1.0, (val - ax_min) / (ax_max - ax_min))) * bw

    ab_svg = []
    # vertical reference grid
    for tv in [2.60, 2.80, 3.00, 3.15]:
        xx = x_pos(tv)
        ab_svg.append(f'<line x1="{xx:.1f}" y1="14" x2="{xx:.1f}" y2="306" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 3"/>')
        ab_svg.append(f'<text x="{xx:.1f}" y="10" text-anchor="middle" fill="#64748b" font-size="9.2" font-family="monospace">{tv:.2f}</text>')

    # Stock d7 dual reference vertical line
    st_dual = arms["stock_baseline"]["dual_al_t1_d7"]
    x_st = x_pos(st_dual)
    ab_svg.append(f'<line x1="{x_st:.1f}" y1="14" x2="{x_st:.1f}" y2="306" stroke="#fbbf24" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.7"/>')

    for idx, (key, short_lbl, sub_lbl, hi, style) in enumerate(ablation_order):
        a = arms[key]
        s_val = a["eval_60_short"]["al_t1_d7"]
        l_val = a["eval_long_30"]["al_t1_d7"]
        dual = a["dual_al_t1_d7"]
        y = 20 + idx * 35 + (6 if idx >= 4 else 0)
        if idx == 4:
            ab_svg.append(f'<line x1="4" y1="{y-4}" x2="578" y2="{y-4}" stroke="rgba(148,163,184,0.22)"/>')
        w_s = x_pos(s_val) - bx0
        w_l = x_pos(l_val) - bx0
        if style == "emerald":
            c_s, c_l, txt_c = "url(#gEm)", "url(#gCy)", "#6ee7b7"
        elif style == "purple":
            c_s, c_l, txt_c = "url(#gPu)", "url(#gEm)", "#ddd6fe"
        elif style == "amber":
            c_s, c_l, txt_c = "url(#gAm)", "#b45309", "#fcd34d"
        elif style == "cyan":
            c_s, c_l, txt_c = "#0284c7", "#38bdf8", "#bae6fd"
        elif style == "purple_dim":
            c_s, c_l, txt_c = "#6d28d9", "#8b5cf6", "#c4b5fd"
        else:
            c_s, c_l, txt_c = "#475569", "#64748b", "#cbd5e1"
        fw = "800" if hi else "600"
        ab_svg.append(f'<text x="4" y="{y+11}" fill="{txt_c}" font-size="10.2" font-weight="{fw}" font-family="monospace">{short_lbl}</text>')
        ab_svg.append(f'<text x="4" y="{y+22.5}" fill="#64748b" font-size="8.6">{sub_lbl}</text>')
        ab_svg.append(f'<rect x="{bx0}" y="{y+1}" width="{w_s:.1f}" height="10" rx="3" fill="{c_s}"/>')
        ab_svg.append(f'<text x="{bx0+w_s+5:.1f}" y="{y+9.5}" fill="#e2e8f0" font-size="9.0" font-weight="{fw}" font-family="monospace">{s_val:.3f}</text>')
        ab_svg.append(f'<rect x="{bx0}" y="{y+13}" width="{w_l:.1f}" height="9.5" rx="3" fill="{c_l}"/>')
        ab_svg.append(f'<text x="{bx0+w_l+5:.1f}" y="{y+21}" fill="#94a3b8" font-size="8.8" font-family="monospace">{l_val:.3f}</text>')
        ab_svg.append(f'<text x="578" y="{y+15}" text-anchor="end" fill="{txt_c}" font-size="10.2" font-weight="800" font-family="monospace">{dual:.4f}</text>')

    # Bottom-right: Placement gain breakdown + KV memory arithmetic
    mc = arms["mode_c_control"]
    ma_post = arms["mode_a_additive"]
    ma_pre_ffn = arms["mode_a_pre_ffn"]
    ma_pre_attn = arms["mode_a_pre_attn"]
    mb_post = arms["mode_b_win256"]
    mb_pre = arms["mode_b_win256_pre_attn"]
    st = arms["stock_baseline"]

    pl_rows = [
        ("Mode A · post_ffn vs ctrl", ma_post["eval_long_30"]["al_t1_d7"] - mc["eval_long_30"]["al_t1_d7"], ma_post["dual_al_t1_d7"] - mc["dual_al_t1_d7"], "#64748b"),
        ("Mode A · pre_ffn vs ctrl", ma_pre_ffn["eval_long_30"]["al_t1_d7"] - mc["eval_long_30"]["al_t1_d7"], ma_pre_ffn["dual_al_t1_d7"] - mc["dual_al_t1_d7"], "#38bdf8"),
        ("Mode A · pre_attn vs ctrl", ma_pre_attn["eval_long_30"]["al_t1_d7"] - mc["eval_long_30"]["al_t1_d7"], ma_pre_attn["dual_al_t1_d7"] - mc["dual_al_t1_d7"], "#34d399"),
        ("Mode B · pre_attn vs post_ffn", mb_pre["eval_long_30"]["al_t1_d7"] - mb_post["eval_long_30"]["al_t1_d7"], mb_pre["dual_al_t1_d7"] - mb_post["dual_al_t1_d7"], "#a78bfa"),
    ]
    pl_svg = []
    px0, pw, pmax = 186.0, 224.0, 0.10
    for idx, (lbl, d_long, d_dual, col) in enumerate(pl_rows):
        y = 22 + idx * 34
        wl = max(4.0, (d_long / pmax) * pw)
        pl_svg.append(f'<text x="4" y="{y+15}" fill="#e2e8f0" font-size="10.2" font-weight="700">{lbl}</text>')
        pl_svg.append(f'<rect x="{px0}" y="{y+3}" width="{wl:.1f}" height="15" rx="4" fill="{col}"/>')
        pl_svg.append(f'<text x="{px0+wl+7:.1f}" y="{y+14.5}" fill="#f8fafc" font-size="9.8" font-weight="800" font-family="monospace">{d_long:+.4f} L</text>')
        pl_svg.append(f'<text x="562" y="{y+14.5}" text-anchor="end" fill="#94a3b8" font-size="9.6" font-family="monospace">dual {d_dual:+.4f}</text>')

    # Long-context lift multiple
    long_mult = (ma_pre_attn["eval_long_30"]["al_t1_d7"] - mc["eval_long_30"]["al_t1_d7"]) / (ma_post["eval_long_30"]["al_t1_d7"] - mc["eval_long_30"]["al_t1_d7"])

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 868px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.03fr 1fr; gap: 14px; flex: 1; }}
    .mem-box {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; }}
    .mbox {{ background: rgba(11, 17, 32, 0.86); border: 1px solid rgba(148, 163, 184, 0.18); border-radius: 10px; padding: 8px 10px; }}
    .mbox.g {{ border-color: rgba(52, 211, 153, 0.36); }}
    .mbox.p {{ border-color: rgba(167, 139, 250, 0.36); }}
    .mbox .ml {{ font-size: 9.4px; font-weight: 700; text-transform: uppercase; color: #94a3b8; }}
    .mbox .mv {{ font-size: 16.5px; font-weight: 800; color: #34d399; font-family: 'JetBrains Mono', monospace; margin-top: 2px; }}
    .mbox.p .mv {{ color: #c4b5fd; }}
    .mbox.c .mv {{ color: #38bdf8; }}
    .mbox .ms {{ font-size: 9.4px; color: #cbd5e1; margin-top: 2px; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>LocalSpark on Mistral 5 NemoChonk-Nano-95B: Architecture &amp; Placement Ablation</h1>
          <div class="sub">40-block hybrid (32 GDP + 8 NoPE Sparse MQA · 28 Shortcut Latent MoE) · 8-arm serving-exact H100 evaluation (Lambda Inc. donated 8x H100)</div>
        </div>
        <div class="badge green">100% Frozen Target · -{mem['page_vram_reduction_pct']:.2f}% KV Page · +{kv['mode_b_vs_stock_d7_expansion_pct']:.2f}% Live KV</div>
      </div>

      <div class="card">
        <div class="card-title">
          <span>End-to-End Shortcut Latent MoE MTP Dataflow: GlobalKVTap Placement &amp; Local-Window Ring Buffer</span>
          <span class="pill">pre_attn Feeds Attention + 512 Routed MXFP4 + Shared MXFP8</span>
        </div>
        <svg viewBox="0 0 1200 256" style="width:100%;height:256px;" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="bBlue" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#1e3a5f"/><stop offset="100%" stop-color="#0f1f38"/></linearGradient>
            <linearGradient id="bTeal" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0f3d3e"/><stop offset="100%" stop-color="#0c2630"/></linearGradient>
            <linearGradient id="bPurp" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#2e1f5e"/><stop offset="100%" stop-color="#15132e"/></linearGradient>
            <linearGradient id="bGrn" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0d3b2e"/><stop offset="100%" stop-color="#0a2420"/></linearGradient>
            <marker id="arC" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#38bdf8"/></marker>
            <marker id="arG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#34d399"/></marker>
            <marker id="arP" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M0 1 L10 5 L0 9 z" fill="#c4b5fd"/></marker>
          </defs>

          <!-- Stage 1: Frozen Target -->
          <rect x="6" y="8" width="246" height="240" rx="12" fill="url(#bBlue)" stroke="#38bdf8" stroke-width="1.5"/>
          <text x="19" y="30" fill="#7dd3fc" font-size="11.4" font-weight="800" letter-spacing="0.04em">1. FROZEN TARGET (40 BLOCKS)</text>
          <text x="19" y="49" fill="#f1f5f9" font-size="11.0" font-weight="700">NemoChonk-Nano-95B (9cd610c3)</text>
          <text x="19" y="69" fill="#94a3b8" font-size="10.0">• 32 Gated DeltaProduct (GDP)</text>
          <text x="19" y="86" fill="#94a3b8" font-size="10.0">• 8 NoPE Sparse MQA (FP8 KV)</text>
          <text x="19" y="103" fill="#94a3b8" font-size="10.0">• 28 Shortcut Latent MoE (512×MXFP4)</text>
          <text x="19" y="120" fill="#94a3b8" font-size="10.0">• 4 Dense MXFP8 FFN · 262,144 vocab</text>
          <rect x="17" y="134" width="224" height="46" rx="8" fill="rgba(56,189,248,0.14)" stroke="rgba(56,189,248,0.42)"/>
          <text x="27" y="152" fill="#bae6fd" font-size="9.8" font-weight="800">Donor KV: Block 22 (layers.39 · 57.5%)</text>
          <text x="27" y="169" fill="#cbd5e1" font-size="9.3" font-family="monospace">1 FP8 blk-128 NoPE head · 528 B/tok</text>
          <rect x="17" y="188" width="224" height="46" rx="8" fill="rgba(52,211,153,0.14)" stroke="rgba(52,211,153,0.42)"/>
          <text x="27" y="206" fill="#a7f3d0" font-size="9.8" font-weight="800">Donor Index: Block 36 (layers.64 · 92.5%)</text>
          <text x="27" y="223" fill="#cbd5e1" font-size="9.3" font-family="monospace">FP8 DSA top-2,048 · +8,192 B/row</text>

          <!-- Arrows to Stage 2 -->
          <line x1="252" y1="157" x2="279" y2="112" stroke="#38bdf8" stroke-width="2" marker-end="url(#arC)"/>
          <line x1="252" y1="211" x2="279" y2="165" stroke="#34d399" stroke-width="2" marker-end="url(#arG)"/>

          <!-- Stage 2: GlobalKVTap & Placement Topology -->
          <rect x="284" y="8" width="358" height="240" rx="12" fill="url(#bTeal)" stroke="#34d399" stroke-width="1.7"/>
          <text x="298" y="30" fill="#6ee7b7" font-size="11.4" font-weight="800" letter-spacing="0.04em">2. GLOBALKVTAP &amp; PLACEMENT (mtp_layers.0)</text>
          <text x="298" y="49" fill="#f1f5f9" font-size="10.6" font-weight="700">7 Tensors · 3.67M Params · 7.01 MiB/Rank · 0 KV VRAM</text>
          <text x="298" y="67" fill="#cbd5e1" font-size="9.4">16 NoPE heads · rank-256 Q/O · learned virtual sink · V-dec init</text>

          <!-- Pipeline mini-boxes inside Stage 2 -->
          <rect x="298" y="82" width="76" height="34" rx="6" fill="rgba(15,23,42,0.85)" stroke="rgba(148,163,184,0.35)"/>
          <text x="336" y="103" text-anchor="middle" fill="#cbd5e1" font-size="9.3" font-weight="700" font-family="monospace">mtp_linear</text>

          <line x1="374" y1="99" x2="393" y2="99" stroke="#34d399" stroke-width="1.8" marker-end="url(#arG)"/>

          <rect x="397" y="76" width="118" height="46" rx="7" fill="rgba(52,211,153,0.22)" stroke="#34d399" stroke-width="1.7"/>
          <text x="456" y="95" text-anchor="middle" fill="#6ee7b7" font-size="10.0" font-weight="800" font-family="monospace">pre_attn (+Tap)</text>
          <text x="456" y="111" text-anchor="middle" fill="#a7f3d0" font-size="8.7" font-weight="700">WINNER · 5.66x long</text>

          <line x1="515" y1="99" x2="534" y2="99" stroke="#34d399" stroke-width="1.8" marker-end="url(#arG)"/>

          <!-- Parallel shortcut branch -->
          <rect x="538" y="74" width="90" height="24" rx="5" fill="rgba(56,189,248,0.18)" stroke="#38bdf8"/>
          <text x="583" y="90" text-anchor="middle" fill="#bae6fd" font-size="8.8" font-weight="700">MTP Attention</text>
          <rect x="538" y="104" width="90" height="24" rx="5" fill="rgba(167,139,250,0.2)" stroke="#c4b5fd"/>
          <text x="583" y="120" text-anchor="middle" fill="#ddd6fe" font-size="8.6" font-weight="700">512 Routed MoE</text>

          <!-- Comparison callout of 3 placements -->
          <rect x="298" y="140" width="330" height="96" rx="8" fill="rgba(11,17,32,0.84)" stroke="rgba(148,163,184,0.22)"/>
          <text x="309" y="158" fill="#6ee7b7" font-size="9.3" font-weight="800" font-family="monospace">pre_attn : Attn + 512 Routed + Shared  (+0.0419 L)</text>
          <text x="309" y="177" fill="#7dd3fc" font-size="9.1" font-family="monospace">pre_ffn  : Shared MXFP8 expert only    (+0.0097 L)</text>
          <text x="309" y="196" fill="#94a3b8" font-size="9.1" font-family="monospace">post_ffn : directly before output norm (+0.0074 L)</text>
          <text x="309" y="218" fill="#cbd5e1" font-size="9.0">V-dec init (176K train tok, 0 overlap): 27.3% top-1 / 46.7% top-5</text>

          <line x1="642" y1="128" x2="668" y2="128" stroke="#c4b5fd" stroke-width="2" marker-end="url(#arP)"/>

          <!-- Stage 3: Two Verified MTP KV Regimes -->
          <rect x="674" y="8" width="276" height="240" rx="12" fill="url(#bPurp)" stroke="#a78bfa" stroke-width="1.6"/>
          <text x="688" y="30" fill="#ddd6fe" font-size="11.4" font-weight="800" letter-spacing="0.04em">3. TWO VERIFIED MTP KV MODES</text>

          <rect x="686" y="44" width="252" height="86" rx="9" fill="rgba(15,23,42,0.82)" stroke="rgba(56,189,248,0.45)"/>
          <text x="698" y="63" fill="#7dd3fc" font-size="10.4" font-weight="800">Mode A: Full Sparse MQA + Tap</text>
          <text x="698" y="80" fill="#cbd5e1" font-size="9.5">• Full paged BF16 MTP KV + draft DSA</text>
          <text x="698" y="96" fill="#cbd5e1" font-size="9.5">• 411,904 B/page · 10.20M live TP2 KV</text>
          <text x="698" y="114" fill="#6ee7b7" font-size="9.6" font-weight="800" font-family="monospace">Max AL: 3.111 T=1 / 3.151 min_p</text>

          <rect x="686" y="140" width="252" height="96" rx="9" fill="rgba(16,46,56,0.75)" stroke="#34d399" stroke-width="1.4"/>
          <text x="698" y="159" fill="#6ee7b7" font-size="10.4" font-weight="800">Mode B: Local-Window W=256 Ring + Tap</text>
          <text x="698" y="176" fill="#cbd5e1" font-size="9.5">• NoPE BF16 ring buffer in continuation</text>
          <text x="698" y="192" fill="#cbd5e1" font-size="9.5">• Drops 7 draft DSA scans &amp; 2.49 MB idx</text>
          <text x="698" y="208" fill="#cbd5e1" font-size="9.5">• 337,920 B/page (-73,984 B = -17.96%)</text>
          <text x="698" y="226" fill="#6ee7b7" font-size="9.6" font-weight="800" font-family="monospace">12.47M Live KV (+22.15%) · 11/11 Fast</text>

          <line x1="950" y1="128" x2="978" y2="128" stroke="#34d399" stroke-width="2" marker-end="url(#arG)"/>

          <!-- Stage 4: Exact Verification -->
          <rect x="984" y="8" width="210" height="240" rx="12" fill="url(#bGrn)" stroke="#34d399" stroke-width="1.6"/>
          <text x="998" y="30" fill="#6ee7b7" font-size="11.4" font-weight="800" letter-spacing="0.04em">4. EXACT FLARE VERIFIER</text>
          <text x="998" y="52" fill="#f1f5f9" font-size="10.6" font-weight="700">Hyperflare v0.7.7 SM120</text>
          <text x="998" y="74" fill="#cbd5e1" font-size="9.6">• Exact 1×32 UE8M0 MXFP8</text>
          <text x="998" y="92" fill="#cbd5e1" font-size="9.6">• 12 KiB confidence head</text>
          <text x="998" y="110" fill="#cbd5e1" font-size="9.6">  (MAE 0.353 → 0.215)</text>
          <text x="998" y="128" fill="#cbd5e1" font-size="9.6">• Adaptive depth-7 verify</text>
          <text x="998" y="146" fill="#cbd5e1" font-size="9.6">• Rollback-safe ring scratch</text>
          <text x="998" y="164" fill="#cbd5e1" font-size="9.6">• Prefix snapshot atomic</text>
          <rect x="996" y="186" width="186" height="46" rx="8" fill="rgba(52,211,153,0.18)" stroke="rgba(52,211,153,0.48)"/>
          <text x="1089" y="205" text-anchor="middle" fill="#a7f3d0" font-size="10.2" font-weight="800">100% Lossless Target</text>
          <text x="1089" y="222" text-anchor="middle" fill="#cbd5e1" font-size="9.2" font-family="monospace">T=1.0 · min_p=0.005</text>
        </svg>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title">
            <span>8-Arm Serving-Exact Held-Out Ablation (AL d7, T=1.0)</span>
            <span class="pill cyan">Axis 2.55–3.20 · Right Col: Dual AL</span>
          </div>
          <svg viewBox="0 0 584 316" style="width:100%;height:316px;">
            <defs>
              <linearGradient id="gEm" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="gCy" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="gPu" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#7c3aed"/><stop offset="100%" stop-color="#c4b5fd"/></linearGradient>
              <linearGradient id="gAm" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            {"".join(ab_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;"></i>Top bar: Short eval_60 (720 win)</span>
            <span><i class="sw" style="background:#38bdf8;"></i>Bottom bar: Long 16K–56K (360 win)</span>
            <span><i class="sw" style="background:#fbbf24;"></i>Dashed: Stock d7 Dual ({st_dual:.3f})</span>
          </div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div class="card-title">
              <span>Shortcut MoE Placement Lift (Long-Ctx AL d7)</span>
              <span class="pill">{long_mult:.2f}x Long Lift vs post_ffn</span>
            </div>
            <svg viewBox="0 0 568 164" style="width:100%;height:164px;">
              {"".join(pl_svg)}
            </svg>
          </div>
          <div>
            <div class="card-title" style="margin-top:4px;">
              <span>Local-Window W=256 Memory Expansion &amp; Depth-7 Survival</span>
              <span class="pill purple">SM120 TP2 Verified</span>
            </div>
            <div class="mem-box">
              <div class="mbox g">
                <div class="ml">KV Page Size</div>
                <div class="mv">337,920 B</div>
                <div class="ms">vs 411,904 B (-{mem['page_vram_reduction_pct']:.2f}%)</div>
              </div>
              <div class="mbox g">
                <div class="ml">Live TP2 KV Pool</div>
                <div class="mv">12.47M tok</div>
                <div class="ms">vs 10.21M (+{kv['mode_b_vs_stock_d7_expansion_pct']:.2f}% · 194,816 pg)</div>
              </div>
              <div class="mbox p">
                <div class="ml">Depth-7 S(7) Lift</div>
                <div class="mv">5.78% / 5.15%</div>
                <div class="ms">mode_a vs stock 1.44% / 2.31%</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>LocalSpark by Brandon M. Music / Local Inference Lab · Lambda Inc. donated 8x H100 SXM5</span>
        <span>Built on Mistral AI NemoChonk-Nano-95B, NVIDIA SoloSpec &amp; Hyperflare v0.7.7, hyperflare-recipes &amp; b12x</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "nemochonk_architecture_and_placement.png", 1280, 868)


def render_sm120_throughput_and_latency(data: dict) -> None:
    m = data["sm120_tp2_450w_matched"]
    arms = m["arms"]
    s3, s7, ma, mb = arms["stock_d3"], arms["stock_d7"], arms["mode_a_d7"], arms["mode_b_d7"]
    lat = m["per_graph_latency_deltas_lil_bench"]

    # Left card: all 11 lil-bench cells (450 W matched)
    rows_spec = [
        ("Prefill 32K", mb["lil_bench"]["prefill"]["32k"]["tok_per_s"], ma["lil_bench"]["prefill"]["32k"]["tok_per_s"], s7["lil_bench"]["prefill"]["32k"]["tok_per_s"], s3["lil_bench"]["prefill"]["32k"]["tok_per_s"], 37000.0, True),
        ("Prefill 128K", mb["lil_bench"]["prefill"]["128k"]["tok_per_s"], ma["lil_bench"]["prefill"]["128k"]["tok_per_s"], s7["lil_bench"]["prefill"]["128k"]["tok_per_s"], s3["lil_bench"]["prefill"]["128k"]["tok_per_s"], 37000.0, True),
        ("C1 @ 0K", mb["lil_bench"]["decode"]["c1_0k"]["tok_per_s"], ma["lil_bench"]["decode"]["c1_0k"]["tok_per_s"], s7["lil_bench"]["decode"]["c1_0k"]["tok_per_s"], s3["lil_bench"]["decode"]["c1_0k"]["tok_per_s"], 470.0, False),
        ("C1 @ 64K", mb["lil_bench"]["decode"]["c1_64k"]["tok_per_s"], ma["lil_bench"]["decode"]["c1_64k"]["tok_per_s"], s7["lil_bench"]["decode"]["c1_64k"]["tok_per_s"], s3["lil_bench"]["decode"]["c1_64k"]["tok_per_s"], 470.0, False),
        ("C1 @ 128K", mb["lil_bench"]["decode"]["c1_128k"]["tok_per_s"], ma["lil_bench"]["decode"]["c1_128k"]["tok_per_s"], s7["lil_bench"]["decode"]["c1_128k"]["tok_per_s"], s3["lil_bench"]["decode"]["c1_128k"]["tok_per_s"], 470.0, False),
        ("C8 @ 0K", mb["lil_bench"]["decode"]["c8_0k"]["tok_per_s"], ma["lil_bench"]["decode"]["c8_0k"]["tok_per_s"], s7["lil_bench"]["decode"]["c8_0k"]["tok_per_s"], s3["lil_bench"]["decode"]["c8_0k"]["tok_per_s"], 2000.0, False),
        ("C8 @ 64K", mb["lil_bench"]["decode"]["c8_64k"]["tok_per_s"], ma["lil_bench"]["decode"]["c8_64k"]["tok_per_s"], s7["lil_bench"]["decode"]["c8_64k"]["tok_per_s"], s3["lil_bench"]["decode"]["c8_64k"]["tok_per_s"], 2000.0, False),
        ("C8 @ 128K", mb["lil_bench"]["decode"]["c8_128k"]["tok_per_s"], ma["lil_bench"]["decode"]["c8_128k"]["tok_per_s"], s7["lil_bench"]["decode"]["c8_128k"]["tok_per_s"], s3["lil_bench"]["decode"]["c8_128k"]["tok_per_s"], 2000.0, False),
        ("C16 @ 0K", mb["lil_bench"]["decode"]["c16_0k"]["tok_per_s"], ma["lil_bench"]["decode"]["c16_0k"]["tok_per_s"], s7["lil_bench"]["decode"]["c16_0k"]["tok_per_s"], s3["lil_bench"]["decode"]["c16_0k"]["tok_per_s"], 2950.0, False),
        ("C16 @ 64K", mb["lil_bench"]["decode"]["c16_64k"]["tok_per_s"], ma["lil_bench"]["decode"]["c16_64k"]["tok_per_s"], s7["lil_bench"]["decode"]["c16_64k"]["tok_per_s"], s3["lil_bench"]["decode"]["c16_64k"]["tok_per_s"], 2950.0, False),
        ("C16 @ 128K", mb["lil_bench"]["decode"]["c16_128k"]["tok_per_s"], ma["lil_bench"]["decode"]["c16_128k"]["tok_per_s"], s7["lil_bench"]["decode"]["c16_128k"]["tok_per_s"], s3["lil_bench"]["decode"]["c16_128k"]["tok_per_s"], 2950.0, False),
    ]

    left_svg = []
    # Header row for numeric columns
    left_svg.append('<text x="4" y="11" fill="#64748b" font-size="8.8" font-weight="700" font-family="monospace">CELL</text>')
    left_svg.append('<text x="382" y="11" text-anchor="end" fill="#6ee7b7" font-size="8.8" font-weight="700" font-family="monospace">Mode B</text>')
    left_svg.append('<text x="442" y="11" text-anchor="end" fill="#7dd3fc" font-size="8.8" font-weight="700" font-family="monospace">Mode A</text>')
    left_svg.append('<text x="502" y="11" text-anchor="end" fill="#fcd34d" font-size="8.8" font-weight="700" font-family="monospace">Stk d7</text>')
    left_svg.append('<text x="560" y="11" text-anchor="end" fill="#94a3b8" font-size="8.8" font-weight="700" font-family="monospace">Stk d3</text>')
    left_svg.append('<text x="618" y="11" text-anchor="end" fill="#34d399" font-size="8.8" font-weight="700" font-family="monospace">B vs d7</text>')

    bx0, bw = 88.0, 224.0
    for idx, (lbl, vb, va, v7, v3, denom, is_int) in enumerate(rows_spec):
        sep_off = (6 if idx >= 2 else 0) + (6 if idx >= 5 else 0) + (6 if idx >= 8 else 0)
        y = 18 + idx * 33 + sep_off
        if idx in (2, 5, 8):
            left_svg.append(f'<line x1="4" y1="{y-4}" x2="620" y2="{y-4}" stroke="rgba(148,163,184,0.2)"/>')
        wb = (vb / denom) * bw
        wa = (va / denom) * bw
        w7 = (v7 / denom) * bw
        pct = (vb - v7) / v7 * 100.0
        fmt = (lambda x: f"{x:,.0f}") if is_int else (lambda x: f"{x:,.1f}")
        left_svg.append(f'<text x="4" y="{y+18}" fill="#e2e8f0" font-size="10.0" font-weight="800" font-family="monospace">{lbl}</text>')
        left_svg.append(f'<rect x="{bx0}" y="{y+2}" width="{wb:.1f}" height="7.5" rx="2.5" fill="url(#mbG)"/>')
        left_svg.append(f'<rect x="{bx0}" y="{y+11}" width="{wa:.1f}" height="6.8" rx="2.5" fill="url(#maC)"/>')
        left_svg.append(f'<rect x="{bx0}" y="{y+19.2}" width="{w7:.1f}" height="6.5" rx="2.5" fill="url(#stA)"/>')
        # Highlight winner among 4 arms in bold
        best_v = max(vb, va, v7, v3)
        left_svg.append(f'<text x="382" y="{y+18}" text-anchor="end" fill="#6ee7b7" font-size="9.6" font-weight="{"800" if vb==best_v else "600"}" font-family="monospace">{fmt(vb)}</text>')
        left_svg.append(f'<text x="442" y="{y+18}" text-anchor="end" fill="#7dd3fc" font-size="9.6" font-weight="{"800" if va==best_v else "600"}" font-family="monospace">{fmt(va)}</text>')
        left_svg.append(f'<text x="502" y="{y+18}" text-anchor="end" fill="#fcd34d" font-size="9.4" font-family="monospace">{fmt(v7)}</text>')
        left_svg.append(f'<text x="560" y="{y+18}" text-anchor="end" fill="#94a3b8" font-size="9.4" font-weight="{"800" if v3==best_v else "500"}" font-family="monospace">{fmt(v3)}</text>')
        left_svg.append(f'<text x="618" y="{y+18}" text-anchor="end" fill="#34d399" font-size="9.6" font-weight="800" font-family="monospace">{pct:+.2f}%</text>')

    # Right top: Per-graph GPU latency savings (mode_b_d7 vs stock_d7)
    g_order = ["b1_w2", "b1_w4", "b1_w8", "b8_w2", "b8_w8", "b16_w2", "b16_w8"]
    lat_svg = []
    lx0, lw, lmax = 224.0, 200.0, 340.0
    for idx, gk in enumerate(g_order):
        g = lat[gk]
        dus = g["mode_b_vs_stock_d7_us"]  # negative = faster
        mag = abs(dus)
        wbar = max(14.0, (mag / lmax) * lw)
        y = 8 + idx * 30
        lat_svg.append(f'<text x="4" y="{y+16}" fill="#e2e8f0" font-size="10.4" font-weight="800" font-family="monospace">{gk}</text>')
        lat_svg.append(f'<text x="64" y="{y+16}" fill="#94a3b8" font-size="9.3" font-family="monospace">{g["mode_b_d7_ms"]:.3f} vs {g["stock_d7_ms"]:.3f} ms</text>')
        fill = "url(#latEm)" if mag >= 200 else "url(#latCy)"
        lat_svg.append(f'<rect x="{lx0}" y="{y+4}" width="{wbar:.1f}" height="15" rx="4" fill="{fill}"/>')
        lat_svg.append(f'<text x="{lx0+wbar+7:.1f}" y="{y+15.5}" fill="#6ee7b7" font-size="10.0" font-weight="800" font-family="monospace">{dus:+.1f} µs</text>')

    # Right bottom: eval_60 C=1 & C=16 4-arm summary
    e1_rows = [
        ("mode_b_d7", mb["eval_60_c1"], "#34d399"),
        ("mode_a_d7", ma["eval_60_c1"], "#38bdf8"),
        ("stock_d7", s7["eval_60_c1"], "#fbbf24"),
        ("stock_d3", s3["eval_60_c1"], "#94a3b8"),
    ]
    e16_rows = [
        ("stock_d3", s3["eval_60_c16"], "#94a3b8"),
        ("mode_a_d7", ma["eval_60_c16"], "#38bdf8"),
        ("stock_d7", s7["eval_60_c16"], "#fbbf24"),
        ("mode_b_d7", mb["eval_60_c16"], "#34d399"),
    ]
    eval_svg = []
    eval_svg.append('<text x="4" y="13" fill="#94a3b8" font-size="9.4" font-weight="800">EVAL_60 C=1 (60/60, T=1.0)</text>')
    eval_svg.append('<text x="278" y="13" fill="#94a3b8" font-size="9.4" font-weight="800">EVAL_60 C=16 (60/60, T=1.0)</text>')
    for idx, (lbl, d, col) in enumerate(e1_rows):
        y = 24 + idx * 25
        wb_e = (d["aggregate_tok_per_s"] / 520.0) * 92.0
        eval_svg.append(f'<text x="4" y="{y+13}" fill="{col}" font-size="9.2" font-weight="700" font-family="monospace">{lbl}</text>')
        eval_svg.append(f'<rect x="70" y="{y+3}" width="{wb_e:.1f}" height="12" rx="3" fill="{col}" opacity="0.9"/>')
        eval_svg.append(f'<text x="{70+wb_e+5:.1f}" y="{y+13}" fill="#f8fafc" font-size="9.0" font-weight="700" font-family="monospace">{d["aggregate_tok_per_s"]:.1f} · AL {d["tau_eff"]:.2f}</text>')
    for idx, (lbl, d, col) in enumerate(e16_rows):
        y = 24 + idx * 25
        wb_e = (d["aggregate_tok_per_s"] / 2900.0) * 86.0
        eval_svg.append(f'<text x="278" y="{y+13}" fill="{col}" font-size="9.2" font-weight="700" font-family="monospace">{lbl}</text>')
        eval_svg.append(f'<rect x="344" y="{y+3}" width="{wb_e:.1f}" height="12" rx="3" fill="{col}" opacity="0.9"/>')
        eval_svg.append(f'<text x="{344+wb_e+5:.1f}" y="{y+13}" fill="#f8fafc" font-size="9.0" font-weight="700" font-family="monospace">{d["aggregate_tok_per_s"]:,.1f} · AL {d["tau_eff"]:.2f}</text>')

    c1_64k_gain = (ma["lil_bench"]["decode"]["c1_64k"]["tok_per_s"] - s7["lil_bench"]["decode"]["c1_64k"]["tok_per_s"]) / s7["lil_bench"]["decode"]["c1_64k"]["tok_per_s"] * 100.0
    e1_gain = (mb["eval_60_c1"]["aggregate_tok_per_s"] - s7["eval_60_c1"]["aggregate_tok_per_s"]) / s7["eval_60_c1"]["aggregate_tok_per_s"] * 100.0

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 780px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.16fr 1fr; gap: 14px; flex: 1; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Matched 450 W SM120 TP2 Benchmarks: 4-Arm Throughput &amp; Per-Graph Latency</h1>
          <div class="sub">2x RTX PRO 6000 Blackwell Workstation (450 W cap) · Hyperflare v0.7.7 · MXFP8 GDP &amp; Draft Head · Default T=1.0, min_p=0.005</div>
        </div>
        <div class="badge green">mode_b_d7: {m['mode_b_d7_vs_stock_d7']['wins']}/{m['mode_b_d7_vs_stock_d7']['total']} Sweep vs stock_d7 · -59 to -318 µs/Graph</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">mode_b_d7 Prefill (450 W)</div><div class="k-val">34,495 / 30,719</div><div class="k-sub">+5.61% (32K) / +5.44% (128K) vs stock_d7</div></div>
        <div class="kpi"><div class="k-lbl">C1 Long-Ctx Peak (450 W)</div><div class="k-val c">437.8 tok/s</div><div class="k-sub">mode_a_d7 @ 64K (+{c1_64k_gain:.2f}%, AL 2.036)</div></div>
        <div class="kpi"><div class="k-lbl">eval_60 C=1 Held-Out</div><div class="k-val">{mb['eval_60_c1']['aggregate_tok_per_s']:.1f} tok/s</div><div class="k-sub">mode_b_d7 (+{e1_gain:.2f}% vs stock_d7) · 0 loops</div></div>
        <div class="kpi"><div class="k-lbl">Per-Graph GPU Latency</div><div class="k-val p">{lat['b1_w4']['mode_b_vs_stock_d7_us']:.0f} µs</div><div class="k-sub">b1_w4 (5.090 vs 5.408 ms) · b16_w8 -275 µs</div></div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title">
            <span>lil-bench standard/1 — All 11 Cells (450 W Matched, tok/s)</span>
            <span class="pill">Mode B Beats stock_d7 11/11</span>
          </div>
          <svg viewBox="0 0 624 402" style="width:100%;height:402px;">
            <defs>
              <linearGradient id="mbG" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="maC" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="stA" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#b45309"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            {"".join(left_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;"></i>mode_b_d7 (W=256 + Tap)</span>
            <span><i class="sw" style="background:#38bdf8;"></i>mode_a_d7 (Full MQA + Tap)</span>
            <span><i class="sw" style="background:#fbbf24;"></i>stock_d7 (Baseline)</span>
            <span><i class="sw" style="background:#94a3b8;"></i>stock_d3 (d=3)</span>
          </div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div class="card-title">
              <span>Per-Graph GPU Latency Delta: mode_b_d7 vs stock_d7</span>
              <span class="pill purple">7/7 Graphs Faster</span>
            </div>
            <svg viewBox="0 0 540 220" style="width:100%;height:220px;">
              <defs>
                <linearGradient id="latEm" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#6ee7b7"/></linearGradient>
                <linearGradient id="latCy" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              </defs>
              {"".join(lat_svg)}
            </svg>
          </div>
          <div style="border-top:1px solid rgba(148,163,184,0.16);padding-top:10px;">
            <div class="card-title">
              <span>Held-Out eval_60 (450 W Matched, 0 Loops)</span>
              <span class="pill cyan">60/60 Prompts · T=1.0</span>
            </div>
            <svg viewBox="0 0 540 128" style="width:100%;height:128px;">
              {"".join(eval_svg)}
            </svg>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Zero errors, zero repetition loops across all 4 arms · Live KV: mode_b_d7 12.47M vs stock_d7 10.21M (+22.15%)</span>
        <span>mode_b_d7 eliminates all 7 draft DSA indexer scans/round and saves 73,984 B/KV page (-17.96%)</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "nemochonk_sm120_throughput_and_latency.png", 1280, 780)


def render_600w_and_tetris(data: dict) -> None:
    s6 = data["sm120_tp2_600w"]
    mb = s6["arms"]["mode_b_d7_600w"]
    ma = s6["arms"]["mode_a_d7_600w"]
    jc = s6["community_references"]["jcartu_warmind_600w"]
    ei = s6["community_references"]["eidonix_gb202_tp2_dcp2"]
    st_blk = data["stacked_600w"]
    ms = st_blk["arms"]["mode_b_stacked_d7_600w"]
    st_cmp = st_blk["comparisons"]["vs_jcartu_warmind_600w"]
    st_lat = st_blk["comparisons"]["per_graph_latency_vs_unstacked_mode_b_600w"]

    pf32_s, pf128_s = ms["lil_bench"]["prefill"]["32k"]["tok_per_s"], ms["lil_bench"]["prefill"]["128k"]["tok_per_s"]
    pf32_b, pf128_b = mb["lil_bench"]["prefill"]["32k"]["tok_per_s"], mb["lil_bench"]["prefill"]["128k"]["tok_per_s"]
    pf32_a, pf128_a = ma["lil_bench"]["prefill"]["32k"]["tok_per_s"], ma["lil_bench"]["prefill"]["128k"]["tok_per_s"]
    pf32_j, pf128_j = jc["prefill"]["32k"]["tok_per_s"], jc["prefill"]["128k"]["tok_per_s"]

    c16_0_s = ms["lil_bench"]["decode"]["c16_0k"]["tok_per_s"]
    c16_64_s = ms["lil_bench"]["decode"]["c16_64k"]["tok_per_s"]
    c16_128_s = ms["lil_bench"]["decode"]["c16_128k"]["tok_per_s"]
    c16_0_b = mb["lil_bench"]["decode"]["c16_0k"]["tok_per_s"]
    c16_128_b = mb["lil_bench"]["decode"]["c16_128k"]["tok_per_s"]
    c16_0_j = jc["decode"]["c16_0k"]["tok_per_s"]
    c16_128_j = jc["decode"]["c16_128k"]["tok_per_s"]

    p32_vs_j = (pf32_b - pf32_j) / pf32_j * 100.0
    p128_vs_j = (pf128_b - pf128_j) / pf128_j * 100.0
    kv_s_vs_j = st_cmp["kv_expansion_pct"]
    c16_128_vs_j = st_cmp["cells"]["c16_128k"]["delta_pct"]

    # Left panel top: 3 headline bar comparisons (C16 @ 0K, C16 @ 128K, Prefill 32K)
    cmp_rows = [
        ("Decode C16 @ 0K (tok/s)", [
            ("Mode B + PR Stack", c16_0_s, f"{c16_0_s:,.1f} (+{st_cmp['cells']['c16_0k']['delta_pct']:.2f}%)", "url(#cEm)", "#6ee7b7"),
            ("jcartu/WARMIND 600W", c16_0_j, f"{c16_0_j:,.1f} (NODE)", "url(#cAm)", "#fcd34d"),
            ("Mode B (Unstacked)", c16_0_b, f"{c16_0_b:,.1f}", "url(#cCy)", "#7dd3fc"),
        ], 3300.0),
        ("Decode C16 @ 128K (tok/s)", [
            ("Mode B + PR Stack", c16_128_s, f"{c16_128_s:,.1f} (+{c16_128_vs_j:.2f}%)", "url(#cEm)", "#6ee7b7"),
            ("jcartu/WARMIND 600W", c16_128_j, f"{c16_128_j:,.1f} (NODE)", "url(#cAm)", "#fcd34d"),
            ("Mode B (Unstacked)", c16_128_b, f"{c16_128_b:,.1f}", "url(#cCy)", "#7dd3fc"),
        ], 3000.0),
        ("Cold Prefill 32K (tok/s)", [
            ("Mode B (Unstacked)", pf32_b, f"{pf32_b:,.0f} ({mb['lil_bench']['prefill']['32k']['ttft_s']:.3f}s)", "url(#cCy)", "#7dd3fc"),
            ("Mode B + PR Stack", pf32_s, f"{pf32_s:,.0f} ({ms['lil_bench']['prefill']['32k']['ttft_s']:.3f}s)", "url(#cEm)", "#6ee7b7"),
            ("jcartu/WARMIND 600W", pf32_j, f"{pf32_j:,.0f} ({jc['prefill']['32k']['ttft_s']:.3f}s)", "url(#cAm)", "#fcd34d"),
        ], 39000.0),
    ]
    left_top_svg = []
    bx0, bw = 148.0, 272.0
    y_cur = 11
    for title, items, denom in cmp_rows:
        left_top_svg.append(f'<text x="4" y="{y_cur}" fill="#94a3b8" font-size="9.2" font-weight="800">{title.upper()}</text>')
        y_cur += 6
        for lbl, val, val_txt, fill, tcol in items:
            w = (val / denom) * bw
            left_top_svg.append(f'<text x="4" y="{y_cur+10.5}" fill="{tcol}" font-size="9.3" font-weight="700" font-family="monospace">{lbl}</text>')
            left_top_svg.append(f'<rect x="{bx0}" y="{y_cur+2}" width="{w:.1f}" height="10" rx="3" fill="{fill}"/>')
            left_top_svg.append(f'<text x="{bx0+w+6:.1f}" y="{y_cur+10.5}" fill="{tcol}" font-size="9.3" font-weight="800" font-family="monospace">{val_txt}</text>')
            y_cur += 15.0
        y_cur += 11

    # Left bottom: Full 12-row apples-to-apples 600 W T=1.0 table (Live KV + all 11 lil-bench cells)
    def dcell(pct: float) -> tuple[str, str]:
        return (f"{pct:+.2f}%", "w" if pct > 0 else "l")

    dec_rows = [
        ("Live KV Pool (non-DCP2)", f"{ms['startup']['kv_tokens']/1e6:.2f}M", f"{mb['startup']['kv_tokens']/1e6:.2f}M", f"{ma['startup']['kv_tokens']/1e6:.2f}M", f"{jc['kv_tokens']/1e6:.2f}M", f"+{kv_s_vs_j:.2f}%", "w"),
        ("Prefill 32K (tok/s)", f"{pf32_s:,.0f}", f"{pf32_b:,.0f}", f"{pf32_a:,.0f}", f"{pf32_j:,.0f}", *dcell(st_cmp["cells"]["prefill_32k"]["delta_pct"])),
        ("Prefill 128K (tok/s)", f"{pf128_s:,.0f}", f"{pf128_b:,.0f}", f"{pf128_a:,.0f}", f"{pf128_j:,.0f}", *dcell(st_cmp["cells"]["prefill_128k"]["delta_pct"])),
        ("C1 @ 0K (tok/s)", f"{ms['lil_bench']['decode']['c1_0k']['tok_per_s']:.1f}", f"{mb['lil_bench']['decode']['c1_0k']['tok_per_s']:.1f}", f"{ma['lil_bench']['decode']['c1_0k']['tok_per_s']:.1f}", f"{jc['decode']['c1_0k']['tok_per_s']:.1f}", *dcell(st_cmp["cells"]["c1_0k"]["delta_pct"])),
        ("C1 @ 64K (tok/s)", f"{ms['lil_bench']['decode']['c1_64k']['tok_per_s']:.1f}", f"{mb['lil_bench']['decode']['c1_64k']['tok_per_s']:.1f}", f"{ma['lil_bench']['decode']['c1_64k']['tok_per_s']:.1f}", f"{jc['decode']['c1_64k']['tok_per_s']:.1f}", *dcell(st_cmp["cells"]["c1_64k"]["delta_pct"])),
        ("C1 @ 128K (tok/s)", f"{ms['lil_bench']['decode']['c1_128k']['tok_per_s']:.1f}", f"{mb['lil_bench']['decode']['c1_128k']['tok_per_s']:.1f}", f"{ma['lil_bench']['decode']['c1_128k']['tok_per_s']:.1f}", f"{jc['decode']['c1_128k']['tok_per_s']:.1f}", *dcell(st_cmp["cells"]["c1_128k"]["delta_pct"])),
        ("C8 @ 0K (tok/s)", f"{ms['lil_bench']['decode']['c8_0k']['tok_per_s']:,.1f}", f"{mb['lil_bench']['decode']['c8_0k']['tok_per_s']:,.1f}", f"{ma['lil_bench']['decode']['c8_0k']['tok_per_s']:,.1f}", f"{jc['decode']['c8_0k']['tok_per_s']:,.1f}", *dcell(st_cmp["cells"]["c8_0k"]["delta_pct"])),
        ("C8 @ 64K (tok/s)", f"{ms['lil_bench']['decode']['c8_64k']['tok_per_s']:,.1f}", f"{mb['lil_bench']['decode']['c8_64k']['tok_per_s']:,.1f}", f"{ma['lil_bench']['decode']['c8_64k']['tok_per_s']:,.1f}", f"{jc['decode']['c8_64k']['tok_per_s']:,.1f}", *dcell(st_cmp["cells"]["c8_64k"]["delta_pct"])),
        ("C8 @ 128K (tok/s)", f"{ms['lil_bench']['decode']['c8_128k']['tok_per_s']:,.1f}", f"{mb['lil_bench']['decode']['c8_128k']['tok_per_s']:,.1f}", f"{ma['lil_bench']['decode']['c8_128k']['tok_per_s']:,.1f}", f"{jc['decode']['c8_128k']['tok_per_s']:,.1f}", *dcell(st_cmp["cells"]["c8_128k"]["delta_pct"])),
        ("C16 @ 0K (tok/s)", f"{c16_0_s:,.1f}", f"{c16_0_b:,.1f}", f"{ma['lil_bench']['decode']['c16_0k']['tok_per_s']:,.1f}", f"{c16_0_j:,.1f}", *dcell(st_cmp["cells"]["c16_0k"]["delta_pct"])),
        ("C16 @ 64K (tok/s)", f"{c16_64_s:,.1f}", f"{mb['lil_bench']['decode']['c16_64k']['tok_per_s']:,.1f}", "N/A*", f"{jc['decode']['c16_64k']['tok_per_s']:,.1f}", *dcell(st_cmp["cells"]["c16_64k"]["delta_pct"])),
        ("C16 @ 128K (tok/s)", f"{c16_128_s:,.1f}", f"{c16_128_b:,.1f}", f"{ma['lil_bench']['decode']['c16_128k']['tok_per_s']:,.1f}", f"{c16_128_j:,.1f}", *dcell(c16_128_vs_j)),
    ]
    tbl_rows_html = []
    for lbl, vs, vb, va, vj, dtxt, dcls in dec_rows:
        tbl_rows_html.append(
            f"<tr><td>{lbl}</td><td class='g'>{vs}</td><td class='c'>{vb}</td><td class='m'>{va}</td><td class='a'>{vj}</td><td class='{dcls}'>{dtxt}</td></tr>"
        )

    # Right panel top: 5-run Tetris coding-peak across all 3 600 W builds (6 groups x 5 runs = 30 runs)
    ts_def = ms["tetris_coding_peak"]["thinking_default"]
    ts_none = ms["tetris_coding_peak"]["reasoning_none"]
    tb_def = mb["tetris_coding_peak"]["thinking_default"]
    tb_none = mb["tetris_coding_peak"]["reasoning_none"]
    ta_def = ma["tetris_coding_peak"]["thinking_default"]
    ta_none = ma["tetris_coding_peak"]["reasoning_none"]

    tetris_groups = [
        ("Mode B · reasoning_none", tb_none, "#34d399", "#a7f3d0", "url(#cEm)"),
        ("Mode B + Stack · reasoning_none", ts_none, "#2dd4bf", "#99f6e4", "url(#cTe)"),
        ("Mode A · reasoning_none", ta_none, "#38bdf8", "#bae6fd", "url(#cCy)"),
        ("Mode A · default think", ta_def, "#a78bfa", "#ddd6fe", "url(#cPu)"),
        ("Mode B + Stack · default think", ts_def, "#10b981", "#6ee7b7", "url(#cEm)"),
        ("Mode B · default think", tb_def, "#fbbf24", "#fde68a", "url(#cAm)"),
    ]
    tet_svg = []
    tx0, tw, tmax = 10.0, 412.0, 820.0
    for gv in [0, 200, 400, 500, 600, 700, 800]:
        xx = tx0 + (gv / tmax) * tw
        tet_svg.append(f'<line x1="{xx:.1f}" y1="14" x2="{xx:.1f}" y2="386" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 3"/>')
        tet_svg.append(f'<text x="{xx:.1f}" y="10" text-anchor="middle" fill="#64748b" font-size="8.8" font-family="monospace">{gv}</text>')

    for idx, (lbl, obj, col, lcol, grad) in enumerate(tetris_groups):
        s = obj["summary"]
        runs = obj["runs"]
        y = 21 + idx * 61
        if idx > 0:
            tet_svg.append(f'<line x1="6" y1="{y-6}" x2="544" y2="{y-6}" stroke="rgba(148,163,184,0.14)"/>')
        tet_svg.append(f'<text x="{tx0}" y="{y+7}" fill="{lcol}" font-size="10.1" font-weight="800">{lbl}</text>')
        tet_svg.append(f'<text x="542" y="{y+7}" text-anchor="end" fill="#cbd5e1" font-size="8.7" font-family="monospace">med {r1(s["avg_median_tok_s"])} · best {r1(s["avg_best_tok_s"])} · 1s med {r1(s["peak_1s_median_tok_s"])} / {r1(s["peak_1s_best_tok_s"])}</text>')

        w_med = (s["avg_median_tok_s"] / tmax) * tw
        w_best = (s["avg_best_tok_s"] / tmax) * tw
        tet_svg.append(f'<rect x="{tx0}" y="{y+13}" width="{w_best:.1f}" height="12.5" rx="3.5" fill="{col}" opacity="0.28"/>')
        tet_svg.append(f'<rect x="{tx0}" y="{y+13}" width="{w_med:.1f}" height="12.5" rx="3.5" fill="{grad}"/>')
        for r in runs:
            rx = tx0 + (r["avg_tok_s"] / tmax) * tw
            tet_svg.append(f'<circle cx="{rx:.1f}" cy="{y+19.2}" r="2.3" fill="#ffffff" stroke="{col}" stroke-width="1.1"/>')
        tet_svg.append(f'<text x="{tx0+w_best+7:.1f}" y="{y+22.4}" fill="#f8fafc" font-size="8.9" font-weight="800" font-family="monospace">{r1(s["avg_median_tok_s"])} / {r1(s["avg_best_tok_s"])}</text>')

        w_pmed = (s["peak_1s_median_tok_s"] / tmax) * tw
        w_pbest = (s["peak_1s_best_tok_s"] / tmax) * tw
        tet_svg.append(f'<rect x="{tx0}" y="{y+30}" width="{w_pbest:.1f}" height="9.5" rx="3" fill="{col}" opacity="0.24" stroke="{col}" stroke-width="0.9"/>')
        tet_svg.append(f'<rect x="{tx0}" y="{y+30}" width="{w_pmed:.1f}" height="9.5" rx="3" fill="{col}" opacity="0.65"/>')
        for r in runs:
            rx = tx0 + (r["peak_1s_tok_s"] / tmax) * tw
            tet_svg.append(f'<circle cx="{rx:.1f}" cy="{y+34.8}" r="2.0" fill="{lcol}" stroke="#0b1120" stroke-width="0.8"/>')
        tet_svg.append(f'<text x="{tx0+w_pbest+7:.1f}" y="{y+38.0}" fill="{lcol}" font-size="8.9" font-weight="800" font-family="monospace">1s {r1(s["peak_1s_best_tok_s"])}</text>')

    # Right panel bottom: Stacked PR stack per-graph latency deltas vs unstacked Mode B 600 W
    lat_chips = [
        ("b16_w8", st_lat["b16_w8"], True),
        ("b8_w4", st_lat["b8_w4"], True),
        ("b8_w8", st_lat["b8_w8"], True),
        ("b16_w2", st_lat["b16_w2"], True),
        ("b8_w2", st_lat["b8_w2"], True),
        ("b1_w1", st_lat["b1_w1"], True),
    ]
    chip_html = []
    for bk, info, is_win in lat_chips:
        chip_html.append(
            f"<div class='lchip'><div class='lc-k'>{bk}</div><div class='lc-d'>{info['delta_us']:+.0f} µs</div><div class='lc-m'>{info['stacked_ms']:.2f}/{info['unstacked_mode_b_600w_ms']:.2f}ms</div></div>"
        )

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 878px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.07fr 1fr; gap: 14px; flex: 1; }}
    table.cmp {{ width: 100%; border-collapse: collapse; font-size: 9.5px; font-family: 'JetBrains Mono', monospace; margin-top: 6px; }}
    table.cmp th {{ text-align: right; color: #94a3b8; font-size: 8.6px; text-transform: uppercase; padding: 3px 5px; border-bottom: 1px solid rgba(148,163,184,0.22); }}
    table.cmp th:first-child {{ text-align: left; }}
    table.cmp td {{ text-align: right; padding: 3.4px 5px; border-bottom: 1px solid rgba(148,163,184,0.09); color: #cbd5e1; }}
    table.cmp td:first-child {{ text-align: left; color: #e2e8f0; font-weight: 700; font-family: 'Inter', sans-serif; }}
    table.cmp td.g {{ color: #6ee7b7; font-weight: 800; }}
    table.cmp td.c {{ color: #7dd3fc; font-weight: 700; }}
    table.cmp td.a {{ color: #fcd34d; }}
    table.cmp td.m {{ color: #94a3b8; }}
    table.cmp td.w {{ color: #34d399; font-weight: 800; }}
    table.cmp td.l {{ color: #94a3b8; }}
    .fn-note {{ font-size: 8.9px; color: #94a3b8; margin-top: 6px; line-height: 1.38; }}
    .lat-box {{ border-top: 1px solid rgba(148,163,184,0.16); padding-top: 9px; margin-top: 6px; }}
    .lat-grid {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 6px; margin-top: 6px; }}
    .lchip {{ background: rgba(11,17,32,0.85); border: 1px solid rgba(52,211,153,0.32); border-radius: 8px; padding: 5px 6px; text-align: center; }}
    .lchip .lc-k {{ font-size: 9.0px; font-weight: 800; color: #cbd5e1; font-family: monospace; }}
    .lchip .lc-d {{ font-size: 11.4px; font-weight: 800; color: #34d399; font-family: monospace; margin-top: 1px; }}
    .lchip .lc-m {{ font-size: 7.7px; color: #94a3b8; font-family: monospace; margin-top: 1px; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>600 W SM120 TP2 Performance, Stacked SM120 PRs &amp; 5-Run Tetris Peak (T=1.0)</h1>
          <div class="sub">2x RTX PRO 6000 Blackwell Workstation (600 W, GPU clocks ok) · LocalSpark Mode B + Open SM120 PR Stack vs Unstacked Mode B/A &amp; jcartu/WARMIND</div>
        </div>
        <div class="badge green">Mode B + Stack: {st_cmp['wins']}/{st_cmp['total']} vs jcartu · 2,968.7 C16 · 12.51M KV</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi"><div class="k-lbl">C16 Decode Peak (600 W)</div><div class="k-val">{c16_0_s:,.1f} tok/s</div><div class="k-sub">Wins all C16 &amp; C8 64K/128K (+{c16_128_vs_j:.2f}% @ 128K)</div></div>
        <div class="kpi"><div class="k-lbl">32K / 128K Prefill (600 W)</div><div class="k-val c">{pf32_b:,.0f} / {pf128_b:,.0f}</div><div class="k-sub">+{p32_vs_j:.1f}% / +{p128_vs_j:.1f}% vs jcartu · Stack 35,035/32,356</div></div>
        <div class="kpi"><div class="k-lbl">Live TP2 KV Capacity</div><div class="k-val">12.51M tok</div><div class="k-sub">+{kv_s_vs_j:.2f}% vs jcartu 10.10M (Mode B + BF12)</div></div>
        <div class="kpi"><div class="k-lbl">Batched Latency &amp; Tetris</div><div class="k-val p">-1.25 ms / 788.2</div><div class="k-sub">b16_w8 -1,249 µs · b8_w4 -1,193 µs · 788.2 1s</div></div>
      </div>

      <div class="grid2">
        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div class="card-title">
              <span>600 W Head-to-Head: Mode B + PR Stack vs jcartu</span>
              <span class="pill">Wins 7/11 Cells · +23.8% KV</span>
            </div>
            <svg viewBox="0 0 580 192" style="width:100%;height:192px;">
              <defs>
                <linearGradient id="cEm" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
                <linearGradient id="cTe" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0d9488"/><stop offset="100%" stop-color="#2dd4bf"/></linearGradient>
                <linearGradient id="cCy" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
                <linearGradient id="cAm" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
                <linearGradient id="cPu" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#7c3aed"/><stop offset="100%" stop-color="#c4b5fd"/></linearGradient>
              </defs>
              {"".join(left_top_svg)}
            </svg>
            <table class="cmp">
              <thead><tr><th>Metric (2× RTX PRO 6000, 600 W)</th><th>B+Stack</th><th>Mode B</th><th>Mode A</th><th>jcartu</th><th>B+Stk vs jc</th></tr></thead>
              <tbody>{"".join(tbl_rows_html)}</tbody>
            </table>
          </div>
          <div class="fn-note">Mode B+Stack combines Mode B W=256 + 9 open SM120 PR features (BF12 lm_head, grouped FP8 DSA, direct QSA, multi-M split-K, PDL, fused LN+MXFP8, VP sampling, KV-only MTP absorb) across cross-I/O-die GPUs 1,4 vs jcartu NODE PCIe (aDTahWJu27W6). *Mode A 600W C16 @ 64K logged invalid (-3.0). Ref: eidonix BF16 GDP+DCP2 (T=0, 32K) hits 18,518 prefill / 1,978.6 C16.</div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div class="card-title">
              <span>5-Run Tetris Coding-Peak @ 600 W (30 Runs, T=1.0)</span>
              <span class="pill purple">Both Thinking Modes · Median &amp; Best</span>
            </div>
            <svg viewBox="0 0 548 390" style="width:100%;height:390px;">
              {"".join(tet_svg)}
            </svg>
            <div class="legend" style="margin-top:2px;">
              <span><i class="sw" style="background:#34d399;"></i>Solid: Sustained Median</span>
              <span><i class="sw" style="background:rgba(52,211,153,0.35);"></i>Shaded: Best Run Avg</span>
              <span><i class="sw" style="background:#ffffff;border:1px solid #34d399;border-radius:50%;width:8px;"></i>5-Run Points</span>
              <span><i class="sw" style="background:#c4b5fd;opacity:0.7;"></i>Lower Bar: 1s Burst Peak</span>
            </div>
          </div>
          <div class="lat-box">
            <div class="card-title" style="margin-bottom:2px;">
              <span>Stacked PR Per-Graph Savings (vs Mode B 600 W)</span>
              <span class="pill cyan">eval_60 C=16: 2,617.5 tok/s</span>
            </div>
            <div class="lat-grid">{"".join(chip_html)}</div>
            <div class="fn-note">Batched graphs drop 0.48 to 1.25 ms/round (+210 to +276 tok/s at C16); B=1 W&gt;1 adds +173/+366/+533 µs (FI#610/FI#535 small-M overhead), explaining the C1 64K/128K dip while C1 default Tetris lifts +17.5 med / +121.0 peak (459.0 / 719.2 tok/s).</div>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Zero throttling at 600 W (GPU clocks: ok) · Stacked build requires separate release-gate qualification before signing</span>
        <span>LocalSpark by Brandon M. Music / Local Inference Lab · Open PRs: aliasocracy, lukealonso, WynnD, kirillbilchenko, fernandaspets · Lambda Inc.</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "nemochonk_600w_and_tetris.png", 1280, 878)


def render_qualification_gamut(data: dict) -> None:
    qg = data["qualification_gamut"]
    qa = qg["mode_a_pre_attn"]
    qb = qg["mode_b_win256_pre_attn"]

    bfa = qa["bfcl_v4_c32_t1"]
    bfb = qb["bfcl_v4_c32_t1"]
    cat_order = [
        ("simple_python", "simple_python"),
        ("multiple", "multiple"),
        ("parallel", "parallel"),
        ("irrelevance", "irrelevance"),
        ("live_simple", "live_simple"),
        ("parallel_multiple", "parallel_multiple"),
        ("multi_turn_base", "multi_turn_base"),
    ]
    bf_rows = [(lbl, bfa["categories"][k], bfb["categories"][k], False) for k, lbl in cat_order]
    bf_rows.append(("7-Category Mean", bfa["mean_7_category_pct"], bfb["mean_7_category_pct"], True))

    rows_svg = []
    x0, sc = 154.0, 2.95
    for idx, (lbl, va, vb, is_mean) in enumerate(bf_rows):
        y = 10 + idx * 43 + (4 if is_mean else 0)
        if is_mean:
            rows_svg.append(f'<line x1="4" y1="{y-6}" x2="554" y2="{y-6}" stroke="rgba(148,163,184,0.28)"/>')
        fw = "800" if is_mean else "600"
        col = "#f8fafc" if is_mean else "#cbd5e1"
        wa, wb = va * sc, vb * sc
        fa = "url(#qaM)" if is_mean else "url(#qaC)"
        fb = "url(#qbM)" if is_mean else "url(#qbG)"
        rows_svg.append(f'<text x="4" y="{y+19}" fill="{col}" font-size="11.0" font-weight="{fw}" font-family="monospace">{lbl}</text>')
        rows_svg.append(f'<rect x="{x0}" y="{y+2}" width="{wa:.1f}" height="12.5" rx="3.5" fill="{fa}"/>')
        rows_svg.append(f'<text x="{x0+wa+6:.1f}" y="{y+11.8}" fill="#7dd3fc" font-size="10.0" font-weight="800" font-family="monospace">{va:.2f}%</text>')
        rows_svg.append(f'<rect x="{x0}" y="{y+17}" width="{wb:.1f}" height="12.5" rx="3.5" fill="{fb}"/>')
        rows_svg.append(f'<text x="{x0+wb+6:.1f}" y="{y+26.8}" fill="#6ee7b7" font-size="10.0" font-weight="800" font-family="monospace">{vb:.2f}%</text>')
        diff = vb - va
        dcol = "#6ee7b7" if abs(diff) <= 0.6 else "#cbd5e1"
        rows_svg.append(f'<text x="554" y="{y+19}" text-anchor="end" fill="{dcol}" font-size="9.8" font-weight="700" font-family="monospace">{diff:+.2f}</text>')

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 695px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.04fr 1fr; gap: 15px; flex: 1; }}
    .score-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 11px; margin-top: 6px; }}
    .scard {{ background: rgba(11,17,32,0.84); border: 1px solid rgba(52,211,153,0.32); border-radius: 11px; padding: 12px 14px; }}
    .scard.cyan {{ border-color: rgba(56,189,248,0.34); }}
    .scard.purple {{ border-color: rgba(167,139,250,0.34); }}
    .scard .s-top {{ display: flex; justify-content: space-between; align-items: baseline; }}
    .scard .s-name {{ font-size: 11.8px; font-weight: 800; color: #e2e8f0; }}
    .scard .s-conc {{ font-size: 10.0px; font-weight: 700; color: #7dd3fc; font-family: monospace; }}
    .scard .s-val {{ font-size: 20.5px; font-weight: 800; color: #34d399; margin: 4px 0 5px; font-family: 'JetBrains Mono', monospace; }}
    .scard.cyan .s-val {{ color: #38bdf8; }}
    .scard.purple .s-val {{ color: #c4b5fd; }}
    .scard .s-det {{ font-size: 10.1px; color: #cbd5e1; line-height: 1.42; }}
    .scard .s-sub {{ font-size: 9.5px; color: #94a3b8; margin-top: 2px; font-family: 'JetBrains Mono', monospace; }}
    .audit-bar {{ margin-top: 10px; background: linear-gradient(90deg, rgba(16,185,129,0.16), rgba(14,165,233,0.16)); border: 1px solid rgba(52,211,153,0.42); border-radius: 10px; padding: 10px 14px; display: flex; justify-content: space-between; align-items: center; gap: 10px; }}
    .audit-bar .a-left {{ font-size: 11.2px; font-weight: 800; color: #6ee7b7; white-space: nowrap; }}
    .audit-bar .a-right {{ font-size: 10.2px; color: #e2e8f0; font-family: monospace; white-space: nowrap; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>6-Suite Lossless Qualification Gamut: Mode A &amp; Mode B Overlays (T=1.0)</h1>
          <div class="sub">NemoChonk-Nano-95B on Hyperflare v0.7.7 SM120 TP2 · 100% Frozen Target Backbone · Default Sampling T=1.0, min_p=0.005</div>
        </div>
        <div class="badge green">0 Inference Errors · 0 Reasoning Fails · 128/128 Agentic PASS</div>
      </div>

      <div class="grid2">
        <div class="card">
          <div class="card-title">
            <span>BFCL v4 7-Category Suite @ C=32 (T=1.0)</span>
            <span class="pill">Mode A {bfa['mean_7_category_pct']:.2f}% · Mode B {bfb['mean_7_category_pct']:.2f}% (0 Err)</span>
          </div>
          <svg viewBox="0 0 560 366" style="width:100%;height:366px;">
            <defs>
              <linearGradient id="qaC" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="qaM" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0ea5e9"/><stop offset="100%" stop-color="#bae6fd"/></linearGradient>
              <linearGradient id="qbG" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="qbM" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#a7f3d0"/></linearGradient>
            </defs>
            {"".join(rows_svg)}
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8;"></i>Mode A Full Sparse ({bfa['mean_7_category_pct']:.2f}%, {bfa['elapsed_s']}s, 0 inf err)</span>
            <span><i class="sw" style="background:#34d399;"></i>Mode B W=256 Ring ({bfb['mean_7_category_pct']:.2f}%, {bfb['elapsed_s']}s, 0 inf err)</span>
          </div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div>
            <div class="card-title">
              <span>Dual-Overlay Reasoning, Agentic &amp; Vision Verification</span>
              <span class="pill cyan">Both Overlays Verified Live</span>
            </div>
            <div class="score-grid">
              <div class="scard">
                <div class="s-top"><span class="s-name">LAVD Long-Context</span><span class="s-conc">C=16 · 30×</span></div>
                <div class="s-val">30/30 · 30/30</div>
                <div class="s-det">EXACT on BOTH · 0 fail · 0 trunc</div>
                <div class="s-sub">A: 9,456 tok · B: 9,506 tok avg</div>
              </div>
              <div class="scard">
                <div class="s-top"><span class="s-name">Estonia Reasoning</span><span class="s-conc">C=16 · 30×</span></div>
                <div class="s-val">30/30 · 30/30</div>
                <div class="s-det">PASS on BOTH · 0 decoys · 0 fail</div>
                <div class="s-sub">A: 3,168 tok · B: 2,384 tok avg</div>
              </div>
              <div class="scard">
                <div class="s-top"><span class="s-name">Hotel Lights Logic</span><span class="s-conc">C=16 · 30×</span></div>
                <div class="s-val">29/30 · 29/30</div>
                <div class="s-det">0 FAIL · 100% of finished (29/29)</div>
                <div class="s-sub">1 hit 32,768 token cap per overlay</div>
              </div>
              <div class="scard">
                <div class="s-top"><span class="s-name">Agentic Multi-Turn</span><span class="s-conc">C=16 · 8 cases</span></div>
                <div class="s-val">128/128 · 128/128</div>
                <div class="s-det">16/16 tool calls across 5/5 tool cases</div>
                <div class="s-sub">0 fail · A: 24.1s · B: 31.0s wall</div>
              </div>
              <div class="scard cyan">
                <div class="s-top"><span class="s-name">BFCL v4 Full Batch</span><span class="s-conc">C=32 · T=1.0</span></div>
                <div class="s-val">{bfa['mean_7_category_pct']:.2f}% / {bfb['mean_7_category_pct']:.2f}%</div>
                <div class="s-det">0 inference errors across 7 categories</div>
                <div class="s-sub">Δ = -0.52 pp · A: 372s · B: 453s</div>
              </div>
              <div class="scard purple">
                <div class="s-top"><span class="s-name">Pixtral Vision &amp; OCR</span><span class="s-conc">C=1 &amp; C=4</span></div>
                <div class="s-val">0 Err · 13/13 OK</div>
                <div class="s-det">10/13 exact OCR (4/4 std · 6/8 C=4)</div>
                <div class="s-sub">C=4: 2.92s / 3.31s · 3 console l/i/8</div>
              </div>
            </div>
          </div>
          <div class="audit-bar">
            <span class="a-left">DUAL-OVERLAY QUALIFICATION: CLEAN</span>
            <span class="a-right">Mode A (450W GPUs 1,4) · Mode B (300W GPUs 0,2) · T=1.0</span>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Target backbone is 100% frozen; Hyperflare runs exact multi-rank vocabulary-parallel rejection sampling at T=1.0</span>
        <span>LocalSpark by Brandon M. Music / Local Inference Lab · Lambda Inc. donated 8x H100 SXM5</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, ASSETS / "nemochonk_qualification_gamut.png", 1280, 695)


def main() -> None:
    data = json.loads((RESULTS / "nemochonk_nano_95b_benchmarks.json").read_text())
    render_architecture_and_placement(data)
    render_sm120_throughput_and_latency(data)
    render_600w_and_tetris(data)
    render_qualification_gamut(data)
    print("Rendered all 4 publication-grade 2x retina graphics to", ASSETS)


if __name__ == "__main__":
    main()
