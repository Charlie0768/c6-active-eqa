"""Top-down path + 2D semantic map + first-person keyframe replay renderer (PNG & offline HTML)."""
from __future__ import annotations

import base64
import html
import io
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image


def _draw_topdown_axis(
    ax: plt.Axes,
    episode: dict[str, Any],
    *,
    floorplan: dict[str, Any] | None = None,
) -> None:
    """Render top-down trajectory, obstacles, semantic nodes, frontiers, and start/end headings."""
    trace = episode.get("trace") or []
    smap = episode.get("semantic_map_snapshot")

    ax.set_facecolor("#F8FAFC")
    ax.set_aspect("equal", adjustable="datalim")

    # 1. Optional ground-truth floorplan overlay (e.g. from SyntheticRoomEnv or Habitat top-down info)
    if floorplan:
        bounds = floorplan.get("room_bounds")
        if bounds and len(bounds) == 4:
            x0, x1, z0, z1 = bounds
            ax.add_patch(
                patches.Rectangle((x0, z0), x1 - x0, z1 - z0, facecolor="#FFFFFF", edgecolor="#94A3B8", lw=1.2, zorder=1)
            )
        for wx0, wx1, wz0, wz1 in floorplan.get("walls", []):
            ax.add_patch(
                patches.Rectangle((wx0, wz0), wx1 - wx0, wz1 - wz0, facecolor="#334155", edgecolor="#1E293B", lw=0.8, zorder=2)
            )
        for obj in floorplan.get("objects", []):
            color = "#10B981" if obj.get("is_target") else "#64748B"
            marker = "*" if obj.get("is_target") else "s"
            size = 150 if obj.get("is_target") else 45
            ax.scatter([obj["x"]], [obj["z"]], c=color, marker=marker, s=size, zorder=6, edgecolors="#0F172A", linewidths=0.6)
            ax.annotate(obj["name"], (obj["x"], obj["z"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5, color="#0F172A", zorder=7)

    # 2. 2D Occupancy Grid cells from SpatialSemanticMap (visited, obstacles, frontiers)
    if smap:
        ox, oz = smap["origin_xz"]
        res = float(smap.get("resolution_m", 0.25))
        for gx, gz in smap.get("visited_cells", []):
            cx, cz = ox + gx * res, oz + gz * res
            ax.add_patch(
                patches.Rectangle((cx - res / 2, cz - res / 2), res, res, facecolor="#DBEAFE", edgecolor="none", alpha=0.65, zorder=2)
            )
        for gx, gz in smap.get("obstacle_cells", []):
            cx, cz = ox + gx * res, oz + gz * res
            ax.add_patch(
                patches.Rectangle((cx - res / 2, cz - res / 2), res, res, facecolor="#EF4444", edgecolor="none", alpha=0.55, zorder=3)
            )
        for fr in smap.get("remaining_frontiers", []):
            fx, fz = fr["world_xz"]
            ax.scatter([fx], [fz], c="#F59E0B", marker="^", s=45, zorder=5, label=None)
        for node in smap.get("semantic_nodes", []):
            nx, nz = node["position_xz"]
            rel = float(node.get("relevance", 0.0))
            if rel >= 0.45:
                ax.scatter([nx], [nz], c="#8B5CF6", s=30 + 90 * rel, alpha=0.45, zorder=4)

    # 3. Trajectory path & heading arrows
    xs = [float(f["position"][0]) for f in trace]
    zs = [float(f["position"][2]) for f in trace]
    if xs:
        ax.plot(xs, zs, color="#2563EB", lw=2.0, alpha=0.9, zorder=5)
        ax.scatter(xs[0], zs[0], c="#0EA5E9", s=70, marker="o", edgecolors="#0F172A", zorder=7, label="Start")
        ax.scatter(xs[-1], zs[-1], c="#DC2626", s=75, marker="X", edgecolors="#0F172A", zorder=7, label="End")

        # Mark collision steps
        col_x = [float(f["position"][0]) for f in trace if f.get("collided") is True]
        col_z = [float(f["position"][2]) for f in trace if f.get("collided") is True]
        if col_x:
            ax.scatter(col_x, col_z, c="#EF4444", s=36, marker="x", zorder=6)

        # Draw start & end orientation arrows
        for idx, col in ((0, "#0284C7"), (-1, "#B91C1C")):
            yaw_deg = float(trace[idx].get("yaw_deg", 0.0))
            yaw = math.radians(yaw_deg)
            dx, dz = math.sin(yaw) * 0.30, -math.cos(yaw) * 0.30
            ax.arrow(xs[idx], zs[idx], dx, dz, head_width=0.10, head_length=0.10, fc=col, ec=col, zorder=8)

        # Highlight cited step location
        cited = episode.get("cited_step")
        if cited is not None and 0 <= cited < len(trace):
            ax.scatter(
                [xs[cited]], [zs[cited]], facecolors="none", edgecolors="#16A34A",
                s=160, linewidths=2.2, zorder=9, label="Cited"
            )

    ax.invert_yaxis()  # North (-Z) points upward in top-down floorplan view
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.tick_params(labelsize=7)
    ax.set_xlabel("X (m)", fontsize=7.5)
    ax.set_ylabel("Z (m, North up)", fontsize=7.5)
    cond = episode.get("condition", "")
    ans = str(episode.get("answer", ""))[:32]
    ax.set_title(
        f"{cond} | {episode.get('actions_used', 0)}/{episode.get('budget', 20)} acts | ans: {ans}",
        fontsize=8.5,
        fontweight="bold",
        color="#0F172A",
    )


def render_episode_replay_png(
    episode: dict[str, Any],
    output_path: str | Path,
    *,
    reference_answers: list[str] | None = None,
    floorplan: dict[str, Any] | None = None,
    score_row: dict[str, Any] | None = None,
) -> Path:
    """Render a publication-ready composite PNG: top-down path + selected first-person keyframes."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    selected_images = episode.get("selected_images") or []
    selected_steps = episode.get("selected_steps") or []
    cited_step = episode.get("cited_step")
    ev_by_step = {f["step"]: f for f in (episode.get("evidence_summary") or [])}

    n_frames = max(1, min(4, len(selected_images)))
    fig = plt.figure(figsize=(13.5, 4.6), dpi=140, facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 1 + n_frames, width_ratios=[1.35] + [1.0] * n_frames, wspace=0.14)

    ax_map = fig.add_subplot(gs[0, 0])
    _draw_topdown_axis(ax_map, episode, floorplan=floorplan)

    for idx in range(n_frames):
        ax_img = fig.add_subplot(gs[0, 1 + idx])
        if idx < len(selected_images) and Path(selected_images[idx]).is_file():
            with Image.open(selected_images[idx]) as im:
                ax_img.imshow(im.convert("RGB"))
            step = selected_steps[idx] if idx < len(selected_steps) else idx
            ev = ev_by_step.get(step, {})
            rel = ev.get("relevance_score", 0.0)
            is_cited = cited_step is not None and step == cited_step
            border_color = "#16A34A" if is_cited else "#CBD5E1"
            for spine in ax_img.spines.values():
                spine.set_edgecolor(border_color)
                spine.set_linewidth(3.2 if is_cited else 1.0)
            tag = " [CITED]" if is_cited else ""
            ax_img.set_title(f"Step {step:02d} (rel={rel:.2f}){tag}", fontsize=8.5, color="#15803D" if is_cited else "#334155")
        else:
            ax_img.text(0.5, 0.5, "Frame unavailable", ha="center", va="center", fontsize=8)
        ax_img.set_xticks([])
        ax_img.set_yticks([])

    ref_txt = " / ".join(reference_answers) if reference_answers else "N/A"
    outcome_txt = ""
    if score_row:
        outcome_txt = f" | LLM-Match={score_row['llm_match']*100:.0f}% | Outcome={score_row['outcome']}"
    fig.suptitle(
        f"[{episode.get('question_id')}] Q: {episode.get('question')}   (GT: {ref_txt}){outcome_txt}\n"
        f"Condition: {episode.get('condition')} | Answer: {episode.get('answer')} "
        f"(conf={episode.get('confidence', 0.0):.2f}, stop={episode.get('stop_reason')})",
        fontsize=9.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.05, right=0.99)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def render_condition_comparison_png(
    episodes_for_question: list[dict[str, Any]],
    output_path: str | Path,
    *,
    reference_answers: list[str] | None = None,
    floorplan: dict[str, Any] | None = None,
) -> Path:
    """Render side-by-side top-down trajectory comparison across all conditions for one question."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, len(episodes_for_question))
    fig, axes = plt.subplots(1, n, figsize=(3.8 * n, 4.0), dpi=140, facecolor="#FFFFFF")
    if n == 1:
        axes = [axes]
    for ax, ep in zip(axes, episodes_for_question):
        _draw_topdown_axis(ax, ep, floorplan=floorplan)
    first = episodes_for_question[0]
    ref_txt = " / ".join(reference_answers) if reference_answers else "N/A"
    fig.suptitle(
        f"Top-Down Trajectory Comparison — {first.get('question_id')}: {first.get('question')} (GT: {ref_txt})",
        fontsize=10,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def _image_to_data_uri(path: str | Path, max_w: int = 360) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    with Image.open(p) as im:
        rgb = im.convert("RGB")
        if rgb.width > max_w:
            ratio = max_w / rgb.width
            rgb = rgb.resize((max_w, max(1, int(rgb.height * ratio))), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def generate_html_replay_dashboard(
    episodes: list[dict[str, Any]],
    eval_report: dict[str, Any],
    output_html: str | Path,
    *,
    replay_pngs: dict[tuple[str, str], str] | None = None,
    comparison_pngs: dict[str, str] | None = None,
    max_questions: int = 12,
) -> Path:
    """Build a self-contained offline interactive HTML dashboard comparing all conditions."""
    out = Path(output_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    png_map = replay_pngs or {}
    comp_map = comparison_pngs or {}
    score_by_key = {(r["question_id"], r["condition"]): r for r in eval_report.get("rows", [])}

    # Build lightweight JSON payload with embedded thumbnails for instant browser playback
    qids = list(dict.fromkeys(ep["question_id"] for ep in episodes))[:max_questions]
    by_qid: dict[str, list[dict[str, Any]]] = {qid: [] for qid in qids}
    for ep in episodes:
        qid = ep["question_id"]
        if qid not in by_qid:
            continue
        cond = ep["condition"]
        sr = score_by_key.get((qid, cond), {})
        frames_ui = []
        ev_by_step = {f["step"]: f for f in (ep.get("evidence_summary") or [])}
        for step, img_path in zip(ep.get("selected_steps") or [], ep.get("selected_images") or []):
            ev = ev_by_step.get(step, {})
            frames_ui.append(
                {
                    "step": step,
                    "src": _image_to_data_uri(img_path, max_w=320),
                    "relevance": round(float(ev.get("relevance_score", 0.0)), 2),
                    "note": ev.get("observation_note", ""),
                    "cited": ep.get("cited_step") == step,
                }
            )
        replay_uri = _image_to_data_uri(png_map[(qid, cond)], max_w=960) if (qid, cond) in png_map else ""
        by_qid[qid].append(
            {
                "condition": cond,
                "actions_used": ep.get("actions_used", 0),
                "budget": ep.get("budget", 20),
                "stopped_early": ep.get("stopped_early", False),
                "stop_reason": ep.get("stop_reason", ""),
                "collisions": ep.get("collisions", 0),
                "answer": ep.get("answer", ""),
                "confidence": ep.get("confidence", 0.0),
                "reasoning": ep.get("answer_reasoning", ""),
                "target_spec": ep.get("target_spec"),
                "llm_match": round(float(sr.get("llm_match", 0.0)) * 100.0, 1),
                "outcome": sr.get("outcome", "unknown"),
                "reference_answers": sr.get("reference_answers", []),
                "frames": frames_ui,
                "replay_png": replay_uri,
            }
        )

    question_cards = []
    for qid in qids:
        first_ep = next(ep for ep in episodes if ep["question_id"] == qid)
        comp_uri = _image_to_data_uri(comp_map[qid], max_w=1080) if qid in comp_map else ""
        question_cards.append(
            {
                "question_id": qid,
                "scene_id": first_ep.get("scene_id", ""),
                "question": first_ep.get("question", ""),
                "comparison_png": comp_uri,
                "conditions": by_qid[qid],
            }
        )

    summary_rows_html = []
    for cond, s in eval_report.get("summary", {}).items():
        fc = s["failure_counts"]
        summary_rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(cond)}</code></td>"
            f"<td>{s['n']}</td>"
            f"<td><b>{s['accuracy_pct']:.1f}%</b></td>"
            f"<td>{s['grounded_accuracy_pct']:.1f}%</td>"
            f"<td><b>{s['llm_match_pct']:.1f}%</b></td>"
            f"<td>{s['mean_actions']:.2f}</td>"
            f"<td>{s['early_stop_rate_pct']:.1f}%</td>"
            f"<td><b>{s['efficiency_llm_pct']:.1f}%</b></td>"
            f"<td>{fc['never_saw_evidence']} / {fc['evidence_dropped_by_selection']} / {fc['saw_but_misread']} / {fc['stopped_too_early']}</td>"
            "</tr>"
        )

    payload_json = json.dumps(question_cards, ensure_ascii=False)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>C6 Active EQA v2 — Interactive Trajectory & Evidence Replay Dashboard</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f1f5f9; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); padding:24px; }}
  h1 {{ margin:0 0 6px; font-size:22px; }}
  .sub {{ color:var(--muted); margin-bottom:20px; font-size:13px; }}
  .panel {{ background:var(--card); border:1px solid #334155; border-radius:12px; padding:16px 18px; margin-bottom:18px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #334155; }}
  th {{ color:#cbd5e1; font-weight:600; }}
  .controls {{ display:flex; gap:12px; align-items:center; flex-wrap:wrap; margin-bottom:14px; }}
  select, button {{ background:#0f172a; color:var(--text); border:1px solid #475569; border-radius:8px; padding:7px 12px; font-size:13px; cursor:pointer; }}
  button.active {{ background:#0284c7; border-color:#38bdf8; font-weight:600; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:600; margin-right:6px; }}
  .ok {{ background:rgba(34,197,94,.2); color:#86efac; }}
  .bad {{ background:rgba(239,68,68,.2); color:#fca5a5; }}
  .warn {{ background:rgba(245,158,11,.2); color:#fde68a; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:12px; margin-top:12px; }}
  .frame {{ background:#0f172a; border:2px solid #334155; border-radius:8px; overflow:hidden; }}
  .frame.cited {{ border-color:var(--ok); }}
  .frame img {{ width:100%; display:block; }}
  .frame .cap {{ padding:6px 8px; font-size:12px; color:#cbd5e1; }}
  .full-img {{ width:100%; border-radius:8px; border:1px solid #334155; margin-top:10px; background:#fff; }}
</style>
</head>
<body>
  <h1>C6 Active Embodied QA v2 — Interactive Replay &amp; Failure Audit</h1>
  <div class="sub">Matched 20-action budget · CATI + RGB-Only 2D Semantic Frontier Map + Calibrated Early Stopping + OpenEQA LLM-Match</div>

  <div class="panel">
    <h2 style="margin:0 0 10px;font-size:16px;">Condition Summary &amp; Failure Split (Never Saw / Dropped / Misread / Stopped Early)</h2>
    <table>
      <thead><tr><th>Condition</th><th>N</th><th>Acc</th><th>Grounded</th><th>LLM-Match</th><th>Mean Acts</th><th>Early-Stop</th><th>Eff. S</th><th>Failures (N/D/M/E)</th></tr></thead>
      <tbody>{''.join(summary_rows_html)}</tbody>
    </table>
  </div>

  <div class="panel">
    <div class="controls">
      <label for="qSelect"><b>Episode:</b></label>
      <select id="qSelect"></select>
      <div id="condTabs"></div>
    </div>
    <div id="episodeMeta"></div>
    <div id="compWrap"></div>
    <div id="condDetail"></div>
  </div>

<script>
const DATA = {payload_json};
const qSelect = document.getElementById("qSelect");
const condTabs = document.getElementById("condTabs");
const episodeMeta = document.getElementById("episodeMeta");
const compWrap = document.getElementById("compWrap");
const condDetail = document.getElementById("condDetail");
let curQ = 0, curC = 0;

DATA.forEach((item, idx) => {{
  const opt = document.createElement("option");
  opt.value = idx;
  opt.textContent = `[${{item.question_id}}] (${{item.scene_id}}) ${{item.question}}`;
  qSelect.appendChild(opt);
}});
qSelect.onchange = () => {{ curQ = Number(qSelect.value); curC = 0; render(); }};

function badgeClass(outcome) {{
  if (outcome === "success") return "ok";
  if (outcome === "stopped_too_early" || outcome === "evidence_dropped_by_selection") return "warn";
  return "bad";
}}

function render() {{
  if (!DATA.length) {{ episodeMeta.textContent = "No episodes available."; return; }}
  const q = DATA[curQ];
  const refs = (q.conditions[0]?.reference_answers || []).join(" | ");
  episodeMeta.innerHTML = `<div style="margin-bottom:8px;"><b>Question:</b> ${{q.question}} &nbsp; <span class="badge ok">GT: ${{refs || "N/A"}}</span></div>`;
  compWrap.innerHTML = q.comparison_png ? `<img class="full-img" src="${{q.comparison_png}}" alt="Top-down comparison" />` : "";

  condTabs.innerHTML = "";
  q.conditions.forEach((c, idx) => {{
    const btn = document.createElement("button");
    btn.textContent = `${{c.condition}} (${{c.actions_used}}/${{c.budget}}, ${{c.llm_match}}%)`;
    if (idx === curC) btn.classList.add("active");
    btn.onclick = () => {{ curC = idx; render(); }};
    condTabs.appendChild(btn);
  }});

  const c = q.conditions[curC];
  if (!c) return;
  const specHtml = c.target_spec
    ? `<div style="font-size:12px;color:#94a3b8;margin-top:6px;"><b>CATI:</b> targets=[${{(c.target_spec.targets||[]).join(", ")}}] | conditions=[${{(c.target_spec.conditions||[]).join("; ")}}] | rooms=[${{(c.target_spec.expected_rooms||[]).join(", ")}}]</div>`
    : "";
  const framesHtml = (c.frames || []).map(f => `
    <div class="frame ${{f.cited ? "cited" : ""}}">
      ${{f.src ? `<img src="${{f.src}}" />` : ""}}
      <div class="cap"><b>Step ${{f.step}}</b> · rel=${{f.relevance}} ${{f.cited ? "· <span style='color:#4ade80'>CITED</span>" : ""}}<br/>${{f.note || ""}}</div>
    </div>
  `).join("");
  const replayHtml = c.replay_png ? `<img class="full-img" src="${{c.replay_png}}" alt="Condition replay" />` : "";
  condDetail.innerHTML = `
    <div style="margin-top:14px;padding-top:12px;border-top:1px solid #334155;">
      <span class="badge ${{badgeClass(c.outcome)}}">${{c.outcome}}</span>
      <span class="badge warn">Actions: ${{c.actions_used}}/${{c.budget}} (${{c.stop_reason}})</span>
      <span class="badge ok">LLM-Match: ${{c.llm_match}}%</span>
      <div style="margin-top:8px;"><b>Predicted Answer:</b> ${{c.answer}} <span style="color:#94a3b8;">(conf=${{c.confidence}})</span></div>
      <div style="font-size:13px;color:#cbd5e1;margin-top:4px;"><b>Reasoning:</b> ${{c.reasoning || "—"}}</div>
      ${{specHtml}}
      ${{replayHtml}}
      <div class="grid">${{framesHtml}}</div>
    </div>
  `;
}}
render();
</script>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
