"use strict";
const $ = (s) => document.querySelector(s);
const state = { token: null, persona: "regular", meta: null, lastIds: [] };
const STORE_EXAMPLES = ["doodh 1 litre", "pyaaz 1kg", "mlik", "sabzi", "anda", "chips masala", "atta 5kg", "cold drink"];
const CAT_EXAMPLES = ["wireless earbuds for running", "iphone 12 case clear", "gluten free bread", "usb c charger 65w", "kids rain boots"];
const fmt = (x, d = 3) => (x == null ? "–" : Number(x).toFixed(d));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts = {}) {
  const headers = { "content-type": "application/json", ...(state.token ? { authorization: `Bearer ${state.token}` } : {}) };
  const r = await fetch(path, { ...opts, headers });
  if (r.status === 401 && path !== "/v1/demo/token") { await getToken(); return api(path, opts); }
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body?.error?.message || `Request failed (${r.status})`);
  return body;
}
async function getToken() {
  const t = await api("/v1/demo/token", { method: "POST", body: JSON.stringify({ persona: state.persona }) });
  state.token = t.access_token;
}

// ---------------------------------------------------------------- tabs
document.querySelectorAll('nav.tabs button').forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll('nav.tabs button').forEach((x) => x.setAttribute("aria-selected", x === b));
  document.querySelectorAll(".panel").forEach((p) => (p.hidden = p.id !== b.getAttribute("aria-controls")));
  if (b.id === "t-evidence") renderEvidence();
}));

function chips(el, list, input, form) {
  list.forEach((q) => { const c = document.createElement("button"); c.type = "button"; c.className = "chip"; c.textContent = q;
    c.onclick = () => { $(input).value = q; $(form).requestSubmit(); }; $(el).appendChild(c); });
}

// ---------------------------------------------------------------- dark store
function stages(el, t) {
  const order = ["query_understanding", "retrieval", "bm25", "dense", "fuse", "features", "model", "rerank", "total"];
  const names = { query_understanding: "Understand query", retrieval: "Find candidates", features: "Build features", model: "Rank", total: "Total",
                  bm25: "Keyword search", dense: "Embedding search", fuse: "Merge lists", rerank: "Rank" };
  const keys = Object.keys(t).sort((a, b) => (order.indexOf(a) + 99 * (order.indexOf(a) < 0)) - (order.indexOf(b) + 99 * (order.indexOf(b) < 0)));
  const max = Math.max(...Object.values(t), 0.001);
  $(el).innerHTML = keys.map((k) => `<div class="stage"><span>${names[k] || k}</span><span class="bar" style="width:${(100 * t[k] / max).toFixed(1)}%"></span><span class="ms">${fmt(t[k], 2)} ms</span></div>`).join("");
}
function item(p, i, opts = {}) {
  const move = opts.prev ? opts.prev.indexOf(p.product_id) : -1;
  let mv = "";
  if (opts.prev && move >= 0 && move !== i) mv = move > i ? `<span class="moved-up">up ${move - i}</span>` : `<span class="moved-down">down ${i - move}</span>`;
  if (opts.prev && move < 0) mv = `<span class="moved-up">new in top ${opts.prev.length}</span>`;
  const canEdit = opts.editable && p.in_stock;
  return `<li><span class="rank">${i + 1}</span><div><div class="title">${esc(p.title)}</div>
    <div class="sub">${esc(p.size)} · ${p.veg ? "veg" : "non-veg"} ${mv}</div>
    <div class="stock ${p.in_stock ? "in" : "out"}">${p.in_stock ? "In stock" : "Out of stock"}
    ${canEdit ? ` · <button class="act" data-pid="${p.product_id}">Mark sold out</button>` : ""}</div></div>
    <div class="price">₹${fmt(p.price_inr, 0)}</div></li>`;
}
async function searchStore(ev) {
  ev?.preventDefault();
  const q = $("#q").value.trim(); if (!q) { $("#status-store").textContent = "Type something to search for."; return; }
  const store = +$("#store").value, compare = $("#compare").checked;
  $("#status-store").className = "status"; $("#status-store").textContent = "Searching…";
  try {
    if (!state.token) await getToken();
    const base = `/v1/search?q=${encodeURIComponent(q)}&store_id=${store}&limit=10&debug=true`;
    const [ltr, rrf] = await Promise.all([api(base + "&ranker=ltr"), compare ? api(base + "&ranker=hybrid") : null]);
    const editable = store === state.meta.demo_store;
    const col = (r, heading, prev) => `<div><h2>${heading}</h2><ol class="picklist">${r.results.map((p, i) => item(p, i, { editable, prev })).join("")}</ol></div>`;
    $("#cols").className = "cols" + (compare ? " compare" : "");
    $("#cols").innerHTML = compare
      ? col(rrf, "Ranker off (retrieval order)") + col(ltr, "Ranker on", rrf.results.map((p) => p.product_id))
      : col(ltr, `Results for “${esc(q)}”`);
    $("#unavail").innerHTML = (ltr.unavailable_matches || []).map((u) => `<div class="unavail"><h3>Sold out here: ${esc(u.title)}</h3>
      <p class="sub">In stock instead:</p><ol class="picklist">${u.substitutes.map((s, i) => item(s, i)).join("")}</ol></div>`).join("");
    const qu = ltr.query_understanding;
    const rows = [["You typed", esc(q)], ["Searched for", `<span class="${qu.rewritten !== q.toLowerCase() ? "rewrite" : ""}">${esc(qu.rewritten || "–")}</span>`],
      ["Spelling fixes", Object.entries(qu.corrections).map(([a, b]) => `${esc(a)} → ${esc(b)}`).join(", ") || "none"],
      ["Pack size", qu.size ? `${qu.size.value} ${qu.size.unit}` : "any"], ["Brand", qu.brands.join(", ") || "any"],
      ["Aisle", qu.category || "–"], ["Candidates", ltr.n_candidates], ["Cache", ltr.cache_hit ? "hit (retrieval reused)" : "miss"],
      ["Fallback used", ltr.degraded || "no"]];
    $("#kv").innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");
    stages("#stages", ltr.timings_ms || {});
    $("#status-store").textContent = "";
    document.querySelectorAll(".act").forEach((b) => (b.onclick = () => soldOut(+b.dataset.pid)));
  } catch (e) { $("#status-store").className = "status err"; $("#status-store").textContent = `Search failed: ${e.message}`; }
}
async function soldOut(pid) {
  try {
    await api("/v1/inventory/events", { method: "POST", body: JSON.stringify({ events: [{ store_id: state.meta.demo_store, product_id: pid, quantity: 0 }] }) });
    await searchStore();
    $("#status-store").textContent = "Marked sold out. The next search already reflects it.";
  } catch (e) { $("#status-store").className = "status err"; $("#status-store").textContent = `Could not update stock: ${e.message}`; }
}

// ---------------------------------------------------------------- catalog
async function searchCatalog(ev) {
  ev?.preventDefault();
  const q = $("#qc").value.trim(); if (!q) return;
  $("#status-cat").className = "status"; $("#status-cat").textContent = "Searching 1.2 million products…";
  try {
    if (!state.token) await getToken();
    const r = await api(`/v1/catalog/search?q=${encodeURIComponent(q)}&k=15`);
    $("#cat-results").innerHTML = r.results.map((p, i) => `<li><span class="rank">${i + 1}</span><div><div class="title">${esc(p.title)}</div>
      <div class="sub">${esc(p.brand || "no brand")}${p.color ? " · " + esc(p.color) : ""}</div>
      <div class="sub">found by ${p.retrieved_by.map((x) => (x === "bm25" ? "keywords" : "embeddings")).join(" and ")}</div></div>
      <div class="price">${fmt(p.score, 2)}</div></li>`).join("");
    stages("#cat-stages", r.timings_ms);
    $("#status-cat").textContent = r.results.length ? "" : "Nothing matched. Try fewer words.";
  } catch (e) { $("#status-cat").className = "status err"; $("#status-cat").textContent = `Search failed: ${e.message}`; }
}

// ---------------------------------------------------------------- evidence
function renderEvidence() {
  const r = state.meta?.reports || {};
  let html = "";
  const rank = r.esci_ranking?.test;
  if (rank) {
    const rows = Object.entries(rank).sort((a, b) => b[1].ndcg.mean - a[1].ndcg.mean);
    html += `<h2>Re-ranking Amazon search results <span class="provenance real">real human labels</span></h2>
      <p class="note">Amazon ESCI Task 1, US, official test split: ${r.esci_ranking.data.queries.test.toLocaleString()} queries. NDCG uses the official gains (Exact 1, Substitute 0.1, Complement 0.01). For reference, the dataset paper's fine-tuned cross-encoder baseline scores 0.83.</p>
      <table class="evidence"><thead><tr><th>System</th><th>NDCG</th><th>95% interval</th><th>NDCG@10</th><th>MRR@10</th></tr></thead><tbody>${rows.map(([n, m]) =>
      `<tr class="${n === "lgbm_lambdamart_all_features" ? "ours" : ""}"><td>${n}</td><td>${fmt(m.ndcg.mean, 4)}</td><td>${fmt(m.ndcg.ci_low, 4)} to ${fmt(m.ndcg.ci_high, 4)}</td><td>${fmt(m["ndcg@10"].mean, 4)}</td><td>${fmt(m["mrr@10"].mean, 4)}</td></tr>`).join("")}</tbody></table>`;
  }
  const ret = r.esci_retrieval?.systems;
  if (ret) {
    html += `<h2>Finding candidates in 1.2M products <span class="provenance real">real human labels</span></h2>
      <p class="note">Share of annotator-judged Exact matches found in the top 100 and top 1000. Unjudged relevant products also exist, so these numbers are conservative.</p>
      <table class="evidence"><thead><tr><th>Retriever</th><th>Recall@100</th><th>Recall@1000</th><th>p50 latency</th></tr></thead><tbody>${Object.entries(ret).map(([n, m]) =>
      `<tr><td>${n}</td><td>${fmt(m["recall@100"].mean, 4)}</td><td>${fmt(m["recall@1000"].mean, 4)}</td><td>${fmt(m.latency_ms.p50, 2)} ms</td></tr>`).join("")}</tbody></table>`;
  }
  const sim = r.simulator_eval?.systems;
  if (sim) {
    html += `<h2>Stock, position bias and personalisation <span class="provenance sim">simulated shoppers</span></h2>
      <p class="note">ESCI has no stock, users or clicks, so these effects are measured in a seeded simulation (${r.simulator_eval.n_sessions.toLocaleString()} held-out searches). They show the method works when the simulator's assumptions hold, not how it performs on real traffic.</p>
      <table class="evidence"><thead><tr><th>System</th><th>NDCG@10</th><th>Out of stock in top 10</th></tr></thead><tbody>${Object.entries(sim).map(([n, m]) =>
      `<tr class="${n === "quickrank" ? "ours" : ""}"><td>${n}</td><td>${fmt(m.ndcg.mean, 3)}</td><td>${fmt(100 * m.oos10.mean, 1)}%</td></tr>`).join("")}</tbody></table>`;
  }
  $("#evidence").innerHTML = html || `<p class="note">No reports are bundled with this deployment.</p>`;
}

// ---------------------------------------------------------------- boot
(async function boot() {
  chips("#ex-store", STORE_EXAMPLES, "#q", "#f-store");
  chips("#ex-cat", CAT_EXAMPLES, "#qc", "#f-cat");
  $("#f-store").addEventListener("submit", searchStore);
  $("#f-cat").addEventListener("submit", searchCatalog);
  $("#compare").addEventListener("change", () => searchStore());
  $("#store").addEventListener("change", () => searchStore());
  $("#persona").addEventListener("change", async (e) => { state.persona = e.target.value; await getToken(); searchStore(); });
  try {
    state.meta = await api("/v1/meta");
    $("#store").innerHTML = state.meta.stores.map((s) => `<option value="${s.store_id}">${esc(s.name)}</option>`).join("");
    $("#persona").innerHTML = Object.entries(state.meta.personas).map(([k, p]) => `<option value="${k}">${esc(p.label)}${p.purchases ? ` (${p.purchases} past orders)` : ""}</option>`).join("");
    $("#demo-note").textContent = `In the demo store you can mark items sold out and watch the ranking adapt; changes reset when the service restarts.`;
    if (!state.meta.catalog_enabled) {
      $("#t-catalog").title = "The catalog index is not loaded on this deployment";
      $("#f-cat").querySelector("button").disabled = true;
      $("#status-cat").textContent = "This deployment runs without the 1.2M-product catalog index. Dark store search and the results tab still work.";
    } else {
      $("#cat-kv").innerHTML = `<dt>Products</dt><dd>${state.meta.catalog_size.toLocaleString()}</dd><dt>Candidates</dt><dd>keywords + embeddings, top 100 re-ranked</dd><dt>Ranker</dt><dd>LightGBM LambdaMART</dd>`;
    }
    await getToken();
    searchStore();
  } catch (e) { $("#status-store").className = "status err"; $("#status-store").textContent = `The service is not responding: ${e.message}`; }
})();
