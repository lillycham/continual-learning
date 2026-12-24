"""Lightweight interactive web playground for poking at trained continual-learning models.

Pure Python stdlib HTTP server + single self-contained HTML page (no extra deps).
Run via:
    nix develop -c python3 scripts/playground.py
Then open http://127.0.0.1:8765 in a browser.
"""

from __future__ import annotations

import argparse
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse
import numpy as np
import torch
import torch.nn.functional as F

from cl_bench.world import (
    A0, A1, A2, A3, ALL_QUERY_RELS, ARROW, ATTR_BASE, CHAIN, ENT_OFFSET, EOS,
    L0, L1, L2, LINK_RELS, NUM_VALUES, PAD, QUERY, VAL_OFFSET, VOCAB_SIZE,
    generate_world,
)
from cl_bench.models import ModelConfig, build_model
from cl_bench.learner import SparseETFLM

DEMO_DIR = Path("results/demo_checkpoints")

REL_NAMES = {
    A0: "A0 (base)", A1: "A1 (base)", A2: "A2 (base)", A3: "A3 (additive)",
    L0: "L0 (intra link)", L1: "L1 (cross link)", L2: "L2 (mutable link)",
}
REL_SHORT = {A0: "A0", A1: "A1", A2: "A2", A3: "A3", L0: "L0", L1: "L1", L2: "L2"}
NAME_TO_REL = {v: k for k, v in REL_SHORT.items()}


def tok_name(t: int) -> str:
    special = {PAD: "PAD", QUERY: "QUERY", CHAIN: "CHAIN", ARROW: "->", EOS: "EOS"}
    if t in special:
        return special[t]
    if t in REL_SHORT:
        return REL_SHORT[t]
    if VAL_OFFSET <= t < VAL_OFFSET + NUM_VALUES:
        return f"V{t - VAL_OFFSET:02d}"
    if ENT_OFFSET <= t < VOCAB_SIZE:
        return f"E{t - ENT_OFFSET:03d}"
    return f"T{t}"


class PlaygroundState:
    def __init__(self, ckpt_dir: Path):
        manifest_path = ckpt_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No demo checkpoints in {ckpt_dir}. Run: nix develop -c python3 scripts/save_demo_models.py"
            )
        self.manifest = json.loads(manifest_path.read_text())
        self.seed = int(self.manifest["seed"])
        self.K = int(self.manifest["K"])
        self.world = generate_world(seed=self.seed, num_episodes=self.K, revision_rate=0.15)
        self.models: Dict[str, torch.nn.Module] = {}

        for name, meta in self.manifest["models"].items():
            blob = torch.load(ckpt_dir / meta["file"], map_location="cpu", weights_only=False)
            arch = blob["arch"]
            kind = blob["kind"]
            if kind == "winner":
                m = SparseETFLM(ModelConfig(arch=arch), topk=32, head_seed=12345 + self.seed)
            else:
                m = build_model(arch)
            m.load_state_dict(blob["state_dict"])
            m.eval()
            self.models[name] = m

        # Index exact final-state truth, stale values, episode birth, and sample cross chains
        self.truth: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.revised_entities: List[int] = []
        self.additive_entities: List[int] = []
        self.cross_chains: List[Dict[str, Any]] = []
        self._index_world()

    def _index_world(self) -> None:
        fe = self.world.final_eval
        # Collect all ground-truth facts from final_eval batches
        def add_batch(batch, status: str, stale_arr: Optional[np.ndarray] = None):
            for i, row in enumerate(batch.tokens):
                e, r, v = int(row[1]), int(row[2]), int(row[4])
                entry = {
                    "entity": e,
                    "rel": r,
                    "target": v,
                    "target_name": tok_name(v),
                    "born_ep": (e - ENT_OFFSET) // self.world.entities_per_episode,
                    "status": status,
                    "stale": int(stale_arr[i]) if stale_arr is not None else -1,
                    "stale_name": tok_name(int(stale_arr[i])) if stale_arr is not None else None,
                }
                self.truth[(e, r)] = entry

        add_batch(fe.retention_all, "retained")
        add_batch(fe.new_facts, "new_ep9")
        add_batch(fe.revision_all, "revised", fe.revision_stale_targets)

        rev_set = sorted({e for (e, _), rec in self.truth.items() if rec["status"] == "revised"})
        add_set = sorted({e for (e, r) in self.truth.keys() if r == A3})
        self.revised_entities = rev_set
        self.additive_entities = add_set

        rev_chain_keys = {
            (int(r[2]), int(r[3]), int(r[1])) for r in fe.cross_chains_revised.tokens
        }
        for row in fe.cross_chains.tokens:
            r2, e1, l1, e2, v2 = int(row[1]), int(row[2]), int(row[3]), int(row[5]), int(row[8])
            self.cross_chains.append({
                "e1": e1, "e1_name": tok_name(e1),
                "e1_ep": (e1 - ENT_OFFSET) // self.world.entities_per_episode,
                "l1": l1, "l1_name": tok_name(l1),
                "r2": r2, "r2_name": tok_name(r2),
                "e2": e2, "e2_name": tok_name(e2),
                "e2_ep": (e2 - ENT_OFFSET) // self.world.entities_per_episode,
                "v2": v2, "v2_name": tok_name(v2),
                "revised": (e1, l1, r2) in rev_chain_keys,
            })

    @torch.no_grad()
    def run_query(self, model_name: str, e_tok: int, r_tok: int, topk: int = 5) -> Dict[str, Any]:
        m = self.models[model_name]
        seq = torch.tensor([[QUERY, e_tok, r_tok, ARROW]], dtype=torch.long)
        logits = m(seq)[0, 3, :]
        probs = F.softmax(logits, dim=-1)
        entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
        vals, idxs = torch.topk(probs, topk)
        top = [
            {"token": int(i), "name": tok_name(int(i)), "prob": float(p)}
            for p, i in zip(vals.tolist(), idxs.tolist())
        ]
        pred = top[0]["token"]
        gt = self.truth.get((e_tok, r_tok))
        verdict = "unseen"
        if gt is not None:
            if pred == gt["target"]:
                verdict = "correct"
            elif gt["stale"] == pred:
                verdict = "stale"
            else:
                verdict = "wrong"
        return {
            "model": model_name,
            "pred": pred,
            "pred_name": tok_name(pred),
            "conf": top[0]["prob"],
            "entropy": round(entropy, 3),
            "verdict": verdict,
            "top": top,
        }

    @torch.no_grad()
    def run_chain(self, model_name: str, e1_tok: int, l1_tok: int, r2_tok: int) -> Dict[str, Any]:
        m = self.models[model_name]
        seq = torch.tensor([[CHAIN, r2_tok, e1_tok, l1_tok, ARROW]], dtype=torch.long)
        steps = []
        for step_name in ("hop1_e2", "copy_r2", "emit_arrow", "hop2_v2"):
            logits = m(seq)[0, -1, :]
            probs = F.softmax(logits, dim=-1)
            vals, idxs = torch.topk(probs, 3)
            nxt = int(idxs[0].item())
            steps.append({
                "step": step_name,
                "pred": nxt,
                "pred_name": tok_name(nxt),
                "conf": float(vals[0].item()),
                "top3": [{"name": tok_name(int(i)), "prob": float(p)} for p, i in zip(vals.tolist(), idxs.tolist())],
            })
            seq = torch.cat([seq, torch.tensor([[nxt]], dtype=torch.long)], dim=1)

        gt1 = self.truth.get((e1_tok, l1_tok))
        gt_e2 = gt1["target"] if gt1 else None
        gt2 = self.truth.get((gt_e2, r2_tok)) if gt_e2 is not None else None
        gt_v2 = gt2["target"] if gt2 else None

        hop1_ok = (gt_e2 is not None) and (steps[0]["pred"] == gt_e2)
        exact_ok = (
            hop1_ok
            and (steps[1]["pred"] == r2_tok)
            and (steps[2]["pred"] == ARROW)
            and (gt_v2 is not None)
            and (steps[3]["pred"] == gt_v2)
        )
        return {
            "model": model_name,
            "steps": steps,
            "hop1_ok": hop1_ok,
            "exact_ok": exact_ok,
            "gt_e2_name": tok_name(gt_e2) if gt_e2 is not None else "?",
            "gt_v2_name": tok_name(gt_v2) if gt_v2 is not None else "?",
        }

    def entity_card(self, model_a: str, model_b: str, eid: int) -> Dict[str, Any]:
        e_tok = ENT_OFFSET + eid
        born_ep = eid // self.world.entities_per_episode if eid < self.K * self.world.entities_per_episode else -1
        rows = []
        for r in ALL_QUERY_RELS:
            gt = self.truth.get((e_tok, r))
            rows.append({
                "rel": REL_SHORT[r],
                "rel_label": REL_NAMES[r],
                "gt": gt,
                "a": self.run_query(model_a, e_tok, r, topk=3),
                "b": self.run_query(model_b, e_tok, r, topk=3),
            })
        return {
            "eid": eid,
            "entity_name": tok_name(e_tok),
            "born_ep": born_ep,
            "is_unseen": born_ep < 0,
            "rows": rows,
        }


HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Continual Learning Model Playground</title>
<style>
  :root {
    --bg: #111317; --card: #191c22; --border: #2a2f3a; --text: #e6e8ec;
    --muted: #939aa6; --ok: #3fb950; --bad: #f85149; --stale: #d29922; --accent: #58a6ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
         background: var(--bg); color: var(--text); line-height: 1.45; }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 20px 24px 48px; }
  h1 { font-size: 1.35rem; margin: 0 0 4px; }
  .sub { color: var(--muted); font-size: 0.9rem; margin-bottom: 18px; }
  .bar { display: flex; gap: 12px; flex-wrap: wrap; align-items: center; background: var(--card);
         border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; margin-bottom: 16px; }
  label { font-size: 0.82rem; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }
  select, input, button {
    background: #101216; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 6px 10px; font-size: 0.9rem;
  }
  button { cursor: pointer; background: #212630; transition: background 0.12s; }
  button:hover { background: #2d3442; }
  button.primary { background: #1f6feb; border-color: #388bfd; }
  button.primary:hover { background: #388bfd; }
  .tabs { display: flex; gap: 8px; margin-bottom: 14px; }
  .tab { padding: 7px 14px; border-radius: 8px; border: 1px solid var(--border); background: var(--card); cursor: pointer; }
  .tab.active { background: #1f6feb; border-color: #388bfd; color: #fff; font-weight: 600; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
  .card h3 { margin: 0 0 8px; font-size: 0.98rem; display: flex; justify-content: space-between; align-items: center; }
  .pill { font-size: 0.74rem; padding: 2px 8px; border-radius: 999px; font-weight: 600; display: inline-block; }
  .pill.correct { background: rgba(63,185,80,0.18); color: var(--ok); }
  .pill.wrong { background: rgba(248,81,73,0.18); color: var(--bad); }
  .pill.stale { background: rgba(210,153,34,0.22); color: var(--stale); }
  .pill.unseen { background: rgba(88,166,255,0.16); color: var(--accent); }
  .pill.rev { background: rgba(210,153,34,0.22); color: var(--stale); }
  table { width: 100%; border-collapse: collapse; font-size: 0.88rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.03em; }
  .pbar-wrap { display: flex; align-items: center; gap: 8px; margin: 4px 0; font-family: ui-monospace, monospace; font-size: 0.84rem; }
  .pbar-bg { flex: 1; height: 8px; background: #101216; border-radius: 4px; overflow: hidden; }
  .pbar-fg { height: 100%; background: var(--accent); border-radius: 4px; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .quick { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
  .hidden { display: none; }
  .muted { color: var(--muted); font-size: 0.84rem; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Continual Learning Playground</h1>
  <div class="sub" id="subtitle">Loading checkpoints...</div>

  <div class="bar">
    <label>Model A
      <select id="modelA"></select>
    </label>
    <label>Model B
      <select id="modelB"></select>
    </label>
    <div id="modelStats" class="muted mono" style="margin-left:auto;"></div>
  </div>

  <div class="tabs">
    <button class="tab active" data-tab="entity">Entity Card (All 7 Relations)</button>
    <button class="tab" data-tab="query">Single Query + Top-5</button>
    <button class="tab" data-tab="chain">2-Hop Cross-Ep Chain</button>
  </div>

  <!-- TAB 1: ENTITY CARD -->
  <div id="tab-entity">
    <div class="quick">
      <label style="flex-direction:row;align-items:center;gap:6px;">Entity ID (0–239 seen, 240–479 unseen):
        <input id="cardEid" type="number" min="0" max="479" value="12" style="width:86px;" />
      </label>
      <button class="primary" onclick="loadEntityCard()">Inspect</button>
      <button onclick="pickQuickEntity('revised')">Random Revised</button>
      <button onclick="pickQuickEntity('ep0')">Random Ep 0 (oldest)</button>
      <button onclick="pickQuickEntity('additive')">Random w/ Additive A3</button>
      <button onclick="pickQuickEntity('unseen')">Random Unseen (OOD)</button>
    </div>
    <div class="card" id="entityCardOut"></div>
  </div>

  <!-- TAB 2: SINGLE QUERY -->
  <div id="tab-query" class="hidden">
    <div class="quick">
      <label style="flex-direction:row;align-items:center;gap:6px;">Entity ID:
        <input id="qEid" type="number" min="0" max="479" value="12" style="width:86px;" />
      </label>
      <label style="flex-direction:row;align-items:center;gap:6px;">Relation:
        <select id="qRel">
          <option value="A0">A0 (base)</option><option value="A1">A1 (base)</option>
          <option value="A2">A2 (base)</option><option value="A3">A3 (additive)</option>
          <option value="L0">L0 (intra link)</option><option value="L1">L1 (cross link)</option>
          <option value="L2">L2 (mutable link)</option>
        </select>
      </label>
      <button class="primary" onclick="runSingleQuery()">Run Query</button>
      <button onclick="pickOodQuery()">Try Unseen OOD (E350 A0)</button>
    </div>
    <div id="queryTruth" class="muted" style="margin-bottom:10px;"></div>
    <div class="grid2" id="queryOut"></div>
  </div>

  <!-- TAB 3: 2-HOP CHAIN -->
  <div id="tab-chain" class="hidden">
    <div class="quick">
      <button class="primary" onclick="pickChain(false)">Random Held-Out Cross-Ep Chain</button>
      <button onclick="pickChain(true)">Random Revised Cross-Ep Chain</button>
      <span class="muted" id="chainInfo"></span>
    </div>
    <div class="grid2" id="chainOut"></div>
  </div>
</div>

<script>
let META = null;
let CURRENT_CHAIN = null;

async function init() {
  const res = await fetch("/api/meta");
  META = await res.json();
  document.getElementById("subtitle").textContent =
    `Held-out world seed ${META.seed} (K=${META.K} episodes, 240 seen entities E000–E239, 240 unseen OOD E240–E479, ${META.num_cross_chains} held-out cross-episode chains)`;

  const names = Object.keys(META.models);
  const selA = document.getElementById("modelA");
  const selB = document.getElementById("modelB");
  for (const n of names) {
    const m = META.models[n];
    const lbl = `${n}  (S=${m.S.toFixed(3)}, R=${m.R}, U=${m.U}, G=${m.G})`;
    selA.add(new Option(lbl, n));
    selB.add(new Option(lbl, n));
  }
  selA.value = names.includes("winner_gru") ? "winner_gru" : names[0];
  selB.value = names.includes("vanilla_gru") ? "vanilla_gru" : names[1] || names[0];
  selA.onchange = onModelChange;
  selB.onchange = onModelChange;

  document.querySelectorAll(".tab").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const t = btn.dataset.tab;
      ["entity", "query", "chain"].forEach(id => {
        document.getElementById("tab-" + id).classList.toggle("hidden", id !== t);
      });
    };
  });

  onModelChange();
  pickQuickEntity("revised");
  pickChain(true);
}

function onModelChange() {
  const a = document.getElementById("modelA").value;
  const b = document.getElementById("modelB").value;
  const ma = META.models[a], mb = META.models[b];
  document.getElementById("modelStats").textContent =
    `A: S=${ma.S.toFixed(3)} (sib=${ma.sib}, stale=${ma.stale})   |   B: S=${mb.S.toFixed(3)} (sib=${mb.sib}, stale=${mb.stale})`;
  loadEntityCard();
  runSingleQuery();
  if (CURRENT_CHAIN) renderChain(CURRENT_CHAIN);
}

function pickQuickEntity(kind) {
  let eid = 0;
  if (kind === "revised") {
    const arr = META.revised_eids;
    eid = arr[Math.floor(Math.random() * arr.length)];
  } else if (kind === "additive") {
    const arr = META.additive_eids;
    eid = arr[Math.floor(Math.random() * arr.length)];
  } else if (kind === "ep0") {
    eid = Math.floor(Math.random() * 24);
  } else {
    eid = 240 + Math.floor(Math.random() * 240);
  }
  document.getElementById("cardEid").value = eid;
  loadEntityCard();
}

function pickOodQuery() {
  document.getElementById("qEid").value = 350;
  document.getElementById("qRel").value = "A0";
  runSingleQuery();
}

function verdictPill(v, conf, ent) {
  const label = v === "unseen" ? `OOD (H=${ent})` : `${v} (${(conf*100).toFixed(1)}%)`;
  return `<span class="pill ${v}">${label}</span>`;
}

async function loadEntityCard() {
  const eid = parseInt(document.getElementById("cardEid").value || "0", 10);
  const a = document.getElementById("modelA").value;
  const b = document.getElementById("modelB").value;
  const res = await fetch(`/api/entity?eid=${eid}&a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
  const d = await res.json();

  const epTag = d.is_unseen
    ? `<span class="pill unseen">UNSEEN OOD ENTITY</span>`
    : `<span class="pill correct">Born Episode ${d.born_ep}</span>`;

  let html = `<h3><span class="mono">${d.entity_name}</span> ${epTag}</h3>`;
  html += `<table><thead><tr><th>Relation</th><th>Ground Truth</th><th>${a}</th><th>${b}</th></tr></thead><tbody>`;
  for (const row of d.rows) {
    let gtStr = `<span class="muted">not in world (OOD)</span>`;
    if (row.gt) {
      gtStr = `<span class="mono"><b>${row.gt.target_name}</b></span>`;
      if (row.gt.status === "revised") {
        gtStr += ` <span class="pill rev">revised from ${row.gt.stale_name}</span>`;
      } else if (row.gt.status === "new_ep9") {
        gtStr += ` <span class="muted">(ep 9)</span>`;
      }
    }
    html += `<tr>
      <td class="mono">${row.rel_label}</td>
      <td>${gtStr}</td>
      <td class="mono"><b>${row.a.pred_name}</b> ${verdictPill(row.a.verdict, row.a.conf, row.a.entropy)}</td>
      <td class="mono"><b>${row.b.pred_name}</b> ${verdictPill(row.b.verdict, row.b.conf, row.b.entropy)}</td>
    </tr>`;
  }
  html += `</tbody></table>`;
  document.getElementById("entityCardOut").innerHTML = html;
}

async function runSingleQuery() {
  const eid = parseInt(document.getElementById("qEid").value || "0", 10);
  const rel = document.getElementById("qRel").value;
  const a = document.getElementById("modelA").value;
  const b = document.getElementById("modelB").value;
  const res = await fetch(`/api/query?eid=${eid}&rel=${rel}&a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
  const d = await res.json();

  const gt = d.gt;
  document.getElementById("queryTruth").innerHTML = gt
    ? `Prompt: <span class="mono">QUERY ${d.entity_name} ${rel} -> ?</span> &nbsp;|&nbsp; Truth: <b class="mono">${gt.target_name}</b>` +
      (gt.status === "revised" ? ` (revised from <span class="mono">${gt.stale_name}</span>)` : ` (${gt.status}, born Ep ${gt.born_ep})`)
    : `Prompt: <span class="mono">QUERY ${d.entity_name} ${rel} -> ?</span> &nbsp;|&nbsp; <b>UNSEEN / OOD</b> (calibrated model should output flat uniform entropy H ≈ 6.28)`;

  document.getElementById("queryOut").innerHTML = [d.a, d.b].map(m => {
    const bars = m.top.map(t =>
      `<div class="pbar-wrap">
        <span style="width:52px;">${t.name}</span>
        <div class="pbar-bg"><div class="pbar-fg" style="width:${(t.prob*100).toFixed(1)}%"></div></div>
        <span style="width:52px;text-align:right;">${(t.prob*100).toFixed(1)}%</span>
      </div>`
    ).join("");
    return `<div class="card">
      <h3><span>${m.model}</span> ${verdictPill(m.verdict, m.conf, m.entropy)}</h3>
      <div class="muted mono" style="margin-bottom:8px;">Entropy H = ${m.entropy} nats (uniform = 6.28)</div>
      ${bars}
    </div>`;
  }).join("");
}

async function pickChain(revisedOnly) {
  const res = await fetch(`/api/random_chain?revised=${revisedOnly ? 1 : 0}`);
  CURRENT_CHAIN = await res.json();
  renderChain(CURRENT_CHAIN);
}

async function renderChain(c) {
  const a = document.getElementById("modelA").value;
  const b = document.getElementById("modelB").value;
  const res = await fetch(
    `/api/chain?e1=${c.e1}&l1=${c.l1}&r2=${c.r2}&a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`
  );
  const d = await res.json();
  document.getElementById("chainInfo").innerHTML =
    `Prompt: <span class="mono">CHAIN ${c.r2_name} ${c.e1_name} ${c.l1_name} -></span> &nbsp;|&nbsp; ` +
    `Truth: <b class="mono">${c.e2_name} ${c.r2_name} -> ${c.v2_name}</b> ` +
    `(Ep ${c.e1_ep} → Ep ${c.e2_ep}${c.revised ? ", involves revised fact" : ""})`;

  document.getElementById("chainOut").innerHTML = [d.a, d.b].map(m => {
    const pill = m.exact_ok
      ? `<span class="pill correct">EXACT MATCH</span>`
      : (m.hop1_ok ? `<span class="pill stale">HOP-1 OK, HOP-2 MISS</span>` : `<span class="pill wrong">HOP-1 MISS</span>`);
    const rows = m.steps.map(s => {
      const alt = s.top3.map(x => `${x.name} ${(x.prob*100).toFixed(0)}%`).join(", ");
      return `<tr><td class="mono">${s.step}</td><td class="mono"><b>${s.pred_name}</b> (${(s.conf*100).toFixed(1)}%)</td><td class="muted mono">${alt}</td></tr>`;
    }).join("");
    return `<div class="card">
      <h3><span>${m.model}</span> ${pill}</h3>
      <table><thead><tr><th>Step</th><th>Decoded</th><th>Top-3</th></tr></thead><tbody>${rows}</tbody></table>
    </div>`;
  }).join("");
}

init();
</script>
</body>
</html>
"""


def make_handler(state: PlaygroundState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, obj: Any, status: int = 200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _send_html(self, html: str):
            data = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/":
                self._send_html(HTML_PAGE)
                return
            if parsed.path == "/api/meta":
                self._send_json({
                    "seed": state.seed,
                    "K": state.K,
                    "models": state.manifest["models"],
                    "revised_eids": [e - ENT_OFFSET for e in state.revised_entities],
                    "additive_eids": [e - ENT_OFFSET for e in state.additive_entities],
                    "num_cross_chains": len(state.cross_chains),
                })
                return
            if parsed.path == "/api/entity":
                eid = int(qs.get("eid", ["0"])[0])
                a = qs.get("a", ["winner_gru"])[0]
                b = qs.get("b", ["vanilla_gru"])[0]
                self._send_json(state.entity_card(a, b, eid))
                return
            if parsed.path == "/api/query":
                eid = int(qs.get("eid", ["0"])[0])
                rel_s = qs.get("rel", ["A0"])[0]
                r_tok = NAME_TO_REL[rel_s]
                e_tok = ENT_OFFSET + eid
                a = qs.get("a", ["winner_gru"])[0]
                b = qs.get("b", ["vanilla_gru"])[0]
                self._send_json({
                    "entity_name": tok_name(e_tok),
                    "gt": state.truth.get((e_tok, r_tok)),
                    "a": state.run_query(a, e_tok, r_tok),
                    "b": state.run_query(b, e_tok, r_tok),
                })
                return
            if parsed.path == "/api/random_chain":
                rev_only = qs.get("revised", ["0"])[0] == "1"
                pool = [c for c in state.cross_chains if c["revised"]] if rev_only else state.cross_chains
                idx = int(np.random.randint(0, len(pool)))
                self._send_json(pool[idx])
                return
            if parsed.path == "/api/chain":
                e1 = int(qs["e1"][0])
                l1 = int(qs["l1"][0])
                r2 = int(qs["r2"][0])
                a = qs.get("a", ["winner_gru"])[0]
                b = qs.get("b", ["vanilla_gru"])[0]
                self._send_json({
                    "a": state.run_chain(a, e1, l1, r2),
                    "b": state.run_chain(b, e1, l1, r2),
                })
                return
            self.send_error(404)

    return Handler


def main() -> None:
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--ckpt-dir", type=str, default=str(DEMO_DIR))
    args = ap.parse_args()

    state = PlaygroundState(Path(args.ckpt_dir))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Continual Learning Playground listening on http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
