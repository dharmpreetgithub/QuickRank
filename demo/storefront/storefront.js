// QuickRank storefront: UI only. Every search, ranking, stock and cart decision is made in Python
// (demo/shop.py) by the real engines; this file renders the view model it receives and sends events back.

const ICONS = {
  fruits_vegetables: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M32 18c-9-6-22 0-20 16 2 14 11 22 20 20 9 2 18-6 20-20 2-16-11-22-20-16z" fill="currentColor"/><path d="M32 18c0-6 3-10 8-12-1 6-4 10-8 12z" fill="#7cc36b"/><path d="M32 20c-1-4-1-8 1-12" stroke="#5a3b1f" stroke-width="2.5" fill="none" stroke-linecap="round"/><ellipse cx="23" cy="30" rx="3" ry="5" fill="#fff" opacity=".35"/></svg>',
  dairy: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M22 8h20v8l6 10v30a2 2 0 0 1-2 2H18a2 2 0 0 1-2-2V26l6-10z" fill="#fff" stroke="currentColor" stroke-width="3" stroke-linejoin="round"/><path d="M16 34h32v14H16z" fill="currentColor"/><path d="M22 16h20" stroke="currentColor" stroke-width="3"/><circle cx="32" cy="41" r="3" fill="#fff"/></svg>',
  bakery: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M10 30c0-9 10-14 22-14s22 5 22 14c0 3-2 5-5 5v15a3 3 0 0 1-3 3H18a3 3 0 0 1-3-3V35c-3 0-5-2-5-5z" fill="currentColor"/><path d="M24 26c2 3 2 6 0 9M32 25c2 3 2 7 0 10M40 26c2 3 2 6 0 9" stroke="#fff" stroke-width="2.5" fill="none" stroke-linecap="round" opacity=".75"/></svg>',
  staples: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M20 14h24l-3 6c7 5 10 14 10 22 0 8-6 14-19 14S13 50 13 42c0-8 3-17 10-22z" fill="currentColor"/><path d="M22 20h20" stroke="#fff" stroke-width="3" stroke-linecap="round" opacity=".7"/><path d="M26 38h12M28 44h8" stroke="#fff" stroke-width="2.5" stroke-linecap="round" opacity=".8"/></svg>',
  snacks: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M18 10h28l-2 6 2 6-2 6 2 6-2 6 2 6-2 6 2 6H18l2-6-2-6 2-6-2-6 2-6-2-6 2-6z" fill="currentColor"/><circle cx="32" cy="34" r="9" fill="#ffe2a8"/><path d="M27 34h10" stroke="currentColor" stroke-width="2" opacity=".5"/></svg>',
  beverages: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M27 6h10v8c0 3 6 6 6 13v27a4 4 0 0 1-4 4H25a4 4 0 0 1-4-4V27c0-7 6-10 6-13z" fill="currentColor"/><path d="M21 32h22v12H21z" fill="#fff" opacity=".85"/><rect x="26" y="4" width="12" height="5" rx="1.5" fill="#1f5f60"/></svg>',
  instant_food: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M12 24h40l-5 30a3 3 0 0 1-3 2H20a3 3 0 0 1-3-2z" fill="currentColor"/><path d="M10 20h44v6H10z" fill="#f4a988"/><path d="M24 18c0-6 4-6 4-10M32 18c0-6 4-6 4-10M40 18c0-6 4-6 4-10" stroke="currentColor" stroke-width="2.5" fill="none" stroke-linecap="round" opacity=".6"/><path d="M20 36h24" stroke="#fff" stroke-width="3" opacity=".7"/></svg>',
  sweets_chocolates: '<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="14" y="12" width="36" height="42" rx="4" fill="currentColor"/><path d="M14 26h36M14 40h36M26 12v42M38 12v42" stroke="#a26b52" stroke-width="2"/><path d="M14 46l36-10v14a4 4 0 0 1-4 4H18a4 4 0 0 1-4-4z" fill="#e4b33d"/></svg>',
  meat_eggs: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M32 8c10 0 18 16 18 28 0 11-8 20-18 20s-18-9-18-20C14 24 22 8 32 8z" fill="#fff" stroke="currentColor" stroke-width="3"/><ellipse cx="32" cy="40" rx="9" ry="8" fill="#f2b33d"/><ellipse cx="25" cy="24" rx="3" ry="5" fill="currentColor" opacity=".15"/></svg>',
  personal_care: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M26 6h12v6h-4v6h8l-2 4H22l-2-4h8v-6h-2z" fill="#4d3a85"/><rect x="18" y="22" width="28" height="36" rx="6" fill="currentColor"/><rect x="24" y="32" width="16" height="14" rx="3" fill="#fff" opacity=".8"/></svg>',
  household: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M24 8h14l4 8H30v6h4c6 0 10 6 10 12v20a4 4 0 0 1-4 4H22a4 4 0 0 1-4-4V34c0-6 4-12 10-12z" fill="currentColor"/><path d="M42 16l8-4M42 16l8 2M42 16l7 7" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"/><path d="M22 38h18" stroke="#fff" stroke-width="3" opacity=".7"/></svg>',
  baby_care: '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M27 4h10l1 8h-12z" fill="#f2a6c3"/><path d="M24 12h16v6c4 2 6 6 6 10v26a4 4 0 0 1-4 4H22a4 4 0 0 1-4-4V28c0-4 2-8 6-10z" fill="#fff" stroke="currentColor" stroke-width="3"/><path d="M19 34h26M19 42h26" stroke="currentColor" stroke-width="2.5" opacity=".5"/></svg>',
};
const LOGO = '<svg class="qr-logo-mark" viewBox="0 0 40 40" aria-hidden="true"><rect width="40" height="40" rx="12" fill="#0b7a4b"/><circle cx="19" cy="19" r="9.5" fill="none" stroke="#fff" stroke-width="4"/><path d="M24 24l7 7" stroke="#ffc23d" stroke-width="4.5" stroke-linecap="round"/><path d="M15 21l3-4 2.5 3 2.5-4" stroke="#ffc23d" stroke-width="2.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>';
const SEARCH_ICON = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M20 20l-3.5-3.5"/></svg>';
const CART_ICON = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 4h2l2.4 11.2a2 2 0 0 0 2 1.6h7.7a2 2 0 0 0 2-1.5L21 8H6.2"/><circle cx="10" cy="20.5" r="1.3"/><circle cx="17.5" cy="20.5" r="1.3"/></svg>';
const SPARK = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 5h16v10H9l-5 4z"/><path d="M9 10h.01M12 10h.01M15 10h.01"/></svg>';
const ASK_EXAMPLES = ["Breakfast for a family of four under ₹300", "Ingredients for paneer butter masala",
  "Find a shampoo under ₹200", "A healthy alternative to chips", "doodh aur bread 100 ke andar", "Where is my order?",
  "Order my last order again"];
const HEART = '<svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20.5s-7.5-4.6-9.3-9.4C1.4 7.7 3.6 4.5 7 4.5c2 0 3.6 1.1 5 3 1.4-1.9 3-3 5-3 3.4 0 5.6 3.2 4.3 6.6-1.8 4.8-9.3 9.4-9.3 9.4z" fill="var(--qr-heart-fill, none)" stroke="currentColor" stroke-width="2" stroke-linejoin="round"/></svg>';
const STORE_KEY = "quickrank.visit.v1";      // this browser's demo state (cart, wishlist, orders); never sent anywhere else
const CLOCK = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>';

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const rupees = (n) => "₹" + (Math.round(n * 100) / 100).toLocaleString("en-IN", { maximumFractionDigits: 2 });
const icon = (cat) => ICONS[cat] || ICONS.staples;
const hhmm = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
const dayLabel = (t) => { const d = new Date(t * 1000), n = new Date(); const same = d.toDateString() === n.toDateString();
  return same ? "Today" : d.toLocaleDateString([], { day: "numeric", month: "short" }); };
function storeGet() { try { return JSON.parse(window.localStorage.getItem(STORE_KEY) || "null"); } catch (e) { return null; } }
function storeSet(v) { try { if (v === null) window.localStorage.removeItem(STORE_KEY); else window.localStorage.setItem(STORE_KEY, JSON.stringify(v)); } catch (e) { /* storage blocked: the visit just isn't kept */ } }

function controller(root) {
  const S = { data: null, vocab: null, seq: Date.now(), pending: 0, price: {}, drawer: false, modal: null, menu: false, sugg: false,
              suggIdx: -1, optimistic: {}, toastTimer: null, debounce: null, lastPage: null, send: null, retryTimer: null, queue: [], retries: 0 };

  // ---------------------------------------------------------------- events to Python
  // Delivery to Python: Streamlit keeps only the latest value of a trigger per rerun, so an event sent while the
  // previous one is still being handled can be overwritten (a lost click). So one event is in flight at a time;
  // later ones wait in a queue (a newer cart_set for the same product, or a newer live search, replaces a queued
  // one). The event in flight is re-sent if Python hasn't acknowledged it; Python ignores a seq it has already
  // handled, so a re-send can never apply an action twice.
  function send(type, payload = {}) {
    S.seq += 1;
    const evt = { type, seq: S.seq, ...payload };
    root.classList.add("qr-loading");
    if (S.pending) {
      S.queue = S.queue.filter((e) => !(e.type === type && ((type === "cart_set" && e.pid === evt.pid) ||
                                                            (type === "search" && e.live))));
      S.queue.push(evt);
      return;
    }
    transmit(evt);
  }
  function transmit(evt) {
    S.pending = evt.seq;
    if (window.__qrTestDrop > 0) window.__qrTestDrop -= 1;   // test hook: simulate a lost trigger (e2e only)
    else S.send("evt", evt);
    clearTimeout(S.retryTimer);
    const retry = (n) => {
      S.retryTimer = setTimeout(() => {
        if (S.pending !== evt.seq || n > 4) return;
        S.retries += 1;
        S.send("evt", { ...evt, retry: n });
        retry(n + 1);
      }, 3000 * n);
    };
    retry(1);
  }

  // ---------------------------------------------------------------- static shell (rendered once)
  root.innerHTML = `
    <header class="qr-header"><div class="qr-wrap qr-header-in">
      <a class="qr-logo" href="#" data-act="home" aria-label="QuickRank home">${LOGO}<span class="qr-logo-word">Quick<b>Rank</b></span></a>
      <button class="qr-loc" data-act="stores" aria-label="Change store"></button>
      <div class="qr-search">
        <div class="qr-search-box">${SEARCH_ICON}
          <input type="search" placeholder="Search for milk, atta, chips, shampoo…" aria-label="Search products" autocomplete="off" spellcheck="false">
          <button class="qr-search-clear" data-act="clear" aria-label="Clear search" hidden>×</button>
        </div>
        <div class="qr-suggest" hidden></div>
      </div>
      <button class="qr-profile" data-act="menu" aria-haspopup="true"></button>
      <button class="qr-askbtn" data-act="ask_open" aria-label="Ask the QuickRank shopping assistant">${SPARK}<span>Ask</span></button>
      <button class="qr-cartbtn" data-act="cart" aria-label="Open cart"></button>
    </div><div class="qr-progress"></div></header>
    <main class="qr-main"><div class="qr-wrap qr-page"></div></main>
    <footer class="qr-footer"><div class="qr-wrap qr-footer-in">
      <div><b>QuickRank</b> · a portfolio demo of AI product search. Prices, stores, stock, shoppers and delivery are simulated; the Amazon catalogue is real (ESCI dataset).</div>
      <div><button data-act="insights">How QuickRank works</button> · <a href="https://github.com/dharmpreetgithub/QuickRank" target="_blank" rel="noopener">Source on GitHub</a></div>
    </div></footer>
    <div class="qr-layer"></div>`;
  const $ = (sel) => root.querySelector(sel);
  const input = $(".qr-search input");
  const suggestEl = $(".qr-suggest");
  const page = $(".qr-page");
  const layer = $(".qr-layer");

  // ---------------------------------------------------------------- cart helpers
  const cartQty = (pid) => (pid in S.optimistic ? S.optimistic[pid] : (S.data?.cart_qty?.[pid] ?? 0));
  function setQty(pid, qty) {
    pid = Number(pid);
    S.optimistic[pid] = Math.max(0, qty);
    refreshSteppers(pid);
    refreshCartButton();
    send("cart_set", { pid, qty: S.optimistic[pid] });
  }
  function stepper(p, big = false) {
    if (!p.in_stock && cartQty(p.id) === 0) {
      return `<button class="qr-alt" data-act="product" data-pid="${p.id}">Alternatives</button>`;
    }
    const q = cartQty(p.id);
    if (!q) return `<button class="qr-add" data-act="add" data-pid="${p.id}" aria-label="Add ${esc(p.title)}">ADD</button>`;
    const max = p.left ?? 99;
    return `<span class="qr-step" data-step="${p.id}"><button data-act="dec" data-pid="${p.id}" aria-label="Remove one">−</button><span>${q}</span><button data-act="inc" data-pid="${p.id}" data-max="${max}" aria-label="Add one" ${q >= max ? "disabled" : ""}>+</button></span>`;
  }
  function refreshSteppers(pid) {
    root.querySelectorAll(`[data-foot="${pid}"]`).forEach((el) => {
      const p = JSON.parse(el.dataset.p);
      el.innerHTML = stepper(p);
    });
  }
  function refreshCartButton() {
    const c = S.data?.cart;
    let count = 0, total = c ? c.subtotal : 0;
    if (c) {
      const prices = {};
      c.items.forEach((i) => { prices[i.id] = i.available ? i.price : 0; count += i.available ? i.qty : 0; });
      Object.entries(S.optimistic).forEach(([pid, q]) => {
        const was = S.data.cart_qty[pid] || 0;
        const price = prices[pid] ?? S.price[pid] ?? 0;
        count += q - was; total += (q - was) * price;
      });
    }
    $(".qr-cartbtn").innerHTML = CART_ICON + (count > 0 ? `<span class="qr-cart-badge">${count}</span>` : "") + (count > 0
      ? `<span class="qr-cart-lines"><b>${count} item${count > 1 ? "s" : ""}</b>${rupees(total)}</span>`
      : `<span class="qr-cart-lines"><b>My cart</b>empty</span>`);
    $(".qr-cartbtn").setAttribute("aria-label", `Open cart, ${count} items`);
  }

  // ---------------------------------------------------------------- product card
  function card(p) {
    S.price[p.id] = p.price;
    const lite = { id: p.id, in_stock: p.in_stock, left: p.left, title: p.title };
    return `<article class="qr-card ${p.in_stock ? "" : "qr-oos"}">
      <div class="qr-card-media"><button class="qr-card-img qr-t-${esc(p.category)}" data-art="${esc(p.type_key)}" data-act="product" data-pid="${p.id}" aria-label="${esc(p.title)}">
        ${productArt(p)}
        <span class="qr-veg ${p.veg ? "" : "qr-nonveg"}" title="${p.veg ? "Vegetarian" : "Non-vegetarian"}"></span>
        ${p.low_stock && p.in_stock ? `<span class="qr-badge qr-badge-low">Only ${p.left} left</span>` : ""}
        ${p.in_stock ? "" : '<span class="qr-oos-tag">Out of stock here</span>'}
        <span class="qr-brandtag">${esc(p.brand)}</span>
      </button>${heart(p)}</div>
      <button class="qr-card-title" data-act="product" data-pid="${p.id}">${esc(p.title)}</button>
      <div class="qr-card-size">${esc(p.size)}</div>
      <div class="qr-card-foot"><span class="qr-price">${rupees(p.price)}</span>
        <span data-foot="${p.id}" data-p='${esc(JSON.stringify(lite))}'>${stepper(p)}</span></div>
    </article>`;
  }
  const wished = (pid) => (S.data?.wishlist || []).includes(Number(pid));
  function heart(p, big = false) {
    const on = wished(p.id);
    return big ? `<button class="qr-secondary qr-wish-big ${on ? "qr-on" : ""}" data-act="wish" data-pid="${p.id}" aria-pressed="${on}">${HEART}<span>${on ? "Saved to wishlist" : "Save to wishlist"}</span></button>`
      : `<button class="qr-heart ${on ? "qr-on" : ""}" data-act="wish" data-pid="${p.id}" aria-pressed="${on}" aria-label="${on ? "Remove from" : "Save to"} wishlist: ${esc(p.title)}">${HEART}</button>`;
  }
  function shelf(sec) {
    if (!sec.products.length) return "";
    return `<section class="qr-section">
      <div class="qr-section-h"><div><h2>${esc(sec.title)}</h2>${sec.note ? `<p>${esc(sec.note)}</p>` : ""}</div>
        ${sec.category ? `<button class="qr-link" data-act="category" data-key="${esc(sec.category)}">See all</button>` : ""}${sec.action || ""}</div>
      <div class="qr-shelf"><button class="qr-arrow qr-prev" data-act="scroll" data-dir="-1" aria-label="Scroll left">‹</button>
        <div class="qr-shelf-track">${sec.products.map(card).join("")}</div>
        <button class="qr-arrow qr-next" data-act="scroll" data-dir="1" aria-label="Scroll right">›</button></div>
    </section>`;
  }

  // ---------------------------------------------------------------- pages
  function home(v) {
    const d = S.data;
    const store = d.meta.stores.find((s) => s.id === d.state.store);
    const cats = d.vocab_categories.map((c) => `
      <button class="qr-cat" data-act="category" data-key="${c.key}">
        <div class="qr-cat-art qr-t-${c.key}">${icon(c.key).replace("<svg", '<svg width="40" height="40"')}</div>
        <div class="qr-cat-name">${esc(c.display)}</div><div class="qr-cat-count">${v.category_counts[c.key]} in stock</div>
      </button>`).join("");
    return `
      <div class="qr-hero">
        <button class="qr-banner qr-banner-main" data-act="category" data-key="fruits_vegetables">
          <div><h1>Groceries in minutes, ranked for you</h1>
          <p>Fresh picks from ${esc(store.city)} store ${esc(store.name)}. Search understands typos, Hinglish and pack sizes, and only shows what this store can deliver.</p></div>
          <span class="qr-banner-cta">Shop fresh produce</span>
          <svg class="qr-banner-art" viewBox="0 0 64 64" aria-hidden="true"><circle cx="40" cy="40" r="26" fill="#0f8f58"/><g transform="translate(18 14) scale(.7)" color="#ffc23d">${ICONS.fruits_vegetables.replace(/<\/?svg[^>]*>/g, "")}</g></svg>
        </button>
        <button class="qr-banner qr-banner-side" data-act="search" data-q="wireless earbuds for running">
          <div><div class="qr-kicker">REAL DATA · 1,215,854 PRODUCTS</div><h3>Search the Amazon catalogue</h3>
          <p>The same box also searches the real Amazon ESCI catalogue with BM25, a two-tower model over FAISS and a LightGBM ranker.</p></div>
          <span class="qr-banner-cta">Try "wireless earbuds for running"</span>
        </button>
      </div>
      <div class="qr-askstrip">${SPARK}<b>Ask QuickRank</b><div class="qr-chips">${ASK_EXAMPLES.slice(0, 3).map((x) => `<button class="qr-chip" data-act="ask_example" data-q="${esc(x)}">${esc(x)}</button>`).join("")}</div>
        <button class="qr-link" data-act="ask_open">Open assistant</button></div>
      ${orderStrip()}
      <section class="qr-section"><div class="qr-section-h"><div><h2>Shop by category</h2></div></div><div class="qr-cats">${cats}</div></section>
      ${(S.vocab?.collections || []).length ? `<section class="qr-section"><div class="qr-section-h"><div><h2>Collections</h2><p>groups of everyday items, put together for this demo</p></div></div>
        <div class="qr-colls">${S.vocab.collections.map((c) => `<button class="qr-coll" data-act="collection" data-key="${esc(c.key)}"><b>${esc(c.title)}</b><small>${esc(c.note)}</small></button>`).join("")}</div></section>` : ""}
      ${d.viewed.length ? shelf({ title: "Recently viewed", note: "products you opened on this visit", products: d.viewed,
        action: '<button class="qr-link" data-act="clearviewed">Clear</button>' }) : ""}
      ${v.sections.map(shelf).join("")}`;
  }
  function orderStrip() {
    const o = S.data.orders_brief?.[0];
    if (!o) return "";
    const st = liveStatus(o);
    const active = !["delivered", "cancelled"].includes(st.key);
    return `<button class="qr-orderstrip ${active ? "qr-active" : ""}" data-act="order" data-oid="${esc(o.id)}">
      <span class="qr-clock">${CLOCK}</span><span><b>${active ? st.label : "Your last demo order"}</b>
      <small>${esc(o.id)} · ${o.n_items} item${o.n_items > 1 ? "s" : ""} · ${rupees(o.total)} · ${active ? etaText(o, st) : st.label.toLowerCase()} · simulated</small></span>
      <span class="qr-link">${active ? "Track" : "View"}</span></button>`;
  }

  function filterBar(v, kind) {
    const f = v.filters || {};
    const sortSel = `<select class="qr-select" data-change="sort" aria-label="Sort">
      ${[["relevance", kind === "search" ? "Relevance" : "Popularity"], ["price_asc", "Price: low to high"], ["price_desc", "Price: high to low"], ["unit_price", "Price per kg / litre"]]
        .map(([k, l]) => `<option value="${k}" ${v.sort === k ? "selected" : ""}>${l}</option>`).join("")}</select>`;
    const brands = (kind === "search" ? v.facets.brands : v.brands) || [];
    const brandSel = `<select class="qr-select" data-change="brand" aria-label="Brand"><option value="">All brands</option>
      ${brands.map((b) => `<option ${f.brand === b ? "selected" : ""}>${esc(b)}</option>`).join("")}</select>`;
    const catSel = kind === "search" && v.facets.categories.length > 1 ? `<select class="qr-select" data-change="category" aria-label="Category"><option value="">All categories</option>
      ${v.facets.categories.map((c) => `<option ${f.category === c ? "selected" : ""}>${esc(c)}</option>`).join("")}</select>` : "";
    return `<div class="qr-toolbar">
      <button class="qr-chip ${f.veg ? "qr-on" : ""}" data-act="toggle" data-f="veg">Veg only</button>
      ${kind === "category" ? `<button class="qr-chip ${f.in_stock ? "qr-on" : ""}" data-act="toggle" data-f="in_stock">In stock only</button>` : ""}
      <button class="qr-chip ${f.max_price === 100 && !f.min_price ? "qr-on" : ""}" data-act="toggle" data-f="max_price">Under ₹100</button>
      ${catSel}${priceSel(f)}${brandSel}<span class="qr-sp"></span>${sortSel}</div>`;
  }
  const BANDS = [[null, 50], [50, 100], [100, 200], [200, 500], [500, null]];
  function priceSel(f) {
    const cur = `${f.min_price || ""}-${f.max_price || ""}`;
    const label = ([lo, hi]) => (lo && hi ? `₹${lo}–₹${hi}` : hi ? `Under ₹${hi}` : `Over ₹${lo}`);
    return `<select class="qr-select" data-change="price" aria-label="Price"><option value="-">Any price</option>
      ${BANDS.map((b) => { const v = `${b[0] || ""}-${b[1] || ""}`; return `<option value="${v}" ${v === cur ? "selected" : ""}>${label(b)}</option>`; }).join("")}</select>`;
  }

  function search(v) {
    if (!v.query) return emptyState("Start typing to search", "Try milk, atta 5kg, doodh, chips or a brand name.");
    const i = v.interpretation;
    const changed = i.changed ? `<div class="qr-interp">Showing results for <b>${esc(i.rewritten)}</b>
        ${Object.entries(i.corrections).map(([a, b]) => `<span class="qr-pill">${esc(a)} → ${esc(b)}</span>`).join("")}
        ${i.size ? `<span class="qr-pill">size ${esc(i.size)}</span>` : ""}${i.category ? `<span class="qr-pill">${esc(i.category)}</span>` : ""}
        <span style="color:var(--qr-muted)">· you typed “${esc(i.query)}”</span></div>`
      : (i.size || i.category ? `<div class="qr-interp">Understood ${i.category ? `<span class="qr-pill">${esc(i.category)}</span>` : ""}${i.size ? `<span class="qr-pill">size ${esc(i.size)}</span>` : ""}</div>` : "");
    const weak = i.keyword_match === false && v.products.length
      ? `<div class="qr-interp qr-interp-weak">No product matches the words “${esc(i.query)}”. These are the closest items by meaning, from the embedding search; check the spelling or try another word.</div>` : "";
    const store = S.data.meta.stores.find((s) => s.id === S.data.state.store);
    const results = v.products.length ? `<div class="qr-grid">${v.products.map(card).join("")}</div>`
      : `<div class="qr-empty"><h3>Nothing in stock at ${esc(store.name)} for this</h3><p>Try fewer words, remove a filter, switch store, or look at the alternatives below.</p>
         ${Object.keys(v.filters || {}).length ? '<button class="qr-secondary" data-act="clearfilters">Clear filters</button>' : ""}</div>`;
    const unav = v.unavailable.length ? `<div class="qr-unavail"><div class="qr-section-h" style="margin:0 0 6px"><div><h2 style="font-size:17px">Not available at this store</h2>
        <p>Exact matches that are out of stock here, with in-stock substitutes chosen by the substitution model.</p></div></div>
        ${v.unavailable.map((u) => `<div class="qr-unavail-row">${card(u.product)}<div><h4>In-stock alternatives</h4>
          ${u.substitutes.length ? `<div class="qr-grid">${u.substitutes.map(card).join("")}</div>` : "<p class='qr-count'>No close substitute in stock.</p>"}</div></div>`).join("")}</div>` : "";
    return `${changed}${weak}
      <div class="qr-section-h" style="margin-top:4px"><div><h2>In stock at ${esc(store.name)}</h2><p>${v.products.length} products · ranked for ${esc(S.data.meta.personas[S.data.state.persona].label.toLowerCase())}</p></div><span class="qr-tag-sim">SIMULATED STORE</span></div>
      ${filterBar(v, "search")}${v.sort_scope ? `<div class="qr-note qr-scope">Sorted within ${esc(v.sort_scope.type.toLowerCase())} only; ${v.sort_scope.left_out} other matches are not shown. <button class="qr-link" data-act="relevance">Sort by relevance</button> to see everything.</div>` : ""}${results}${unav}${amazon(v.amazon)}`;
  }

  function amazon(a) {
    if (!a) return "";
    const items = a.results.length ? a.results.map((h, n) => `<div class="qr-amz-item"><span class="qr-amz-rank">${n + 1}</span><div>
        <div class="qr-amz-title" title="${esc(h.title)}">${esc(h.title)}</div>
        <div class="qr-amz-meta">${h.brand ? `<span>${esc(h.brand)}</span>` : ""}${h.color ? `<span>· ${esc(h.color)}</span>` : ""}
          ${h.found_by.map((s) => `<span class="qr-src">${s === "bm25" ? "keyword" : "semantic"}</span>`).join("")}<span>· ASIN ${esc(h.asin)}</span></div></div></div>`).join("")
      : "<p class='qr-count'>No Amazon results.</p>";
    return `<section class="qr-amz"><div class="qr-amz-h"><div><h3>From the Amazon catalogue</h3>
        <p>${a.total_products.toLocaleString("en-IN")} real products from the Amazon Shopping Queries (ESCI) dataset. ${a.candidates} candidates from BM25 and a two-tower model over FAISS, re-ranked by LightGBM LambdaMART in ${a.ms} ms. The dataset has no prices or images, so these items can't be added to the cart.</p></div>
        <span class="qr-tag-real">REAL DATA</span></div><div class="qr-amz-list">${items}</div></section>`;
  }

  function category(v) {
    const f = v.filters || {};
    const n = (t) => (v.type_counts && t in v.type_counts ? `<small>${v.type_counts[t]}</small>` : "");
    const side = [`<button class="${f.type ? "" : "qr-on"}" data-act="ftype" data-type="">All ${esc(v.title)}</button>`]
      .concat(v.types.map((t) => `<button class="${f.type === t ? "qr-on" : ""}" data-act="ftype" data-type="${esc(t)}">${esc(t)}${n(t)}</button>`)).join("");
    const coll = v.page === "collection";
    return `<div class="qr-crumbs"><button data-act="home">Home</button> / ${coll ? "Collections / " : ""}${esc(v.title)}</div>
      <div class="qr-catpage"><nav class="qr-side" aria-label="Product types">${side}</nav><div>
        <h1 class="qr-h1">${esc(f.type || v.title)}</h1><div class="qr-count">${coll ? `${esc(v.note)} · ${v.total} in stock at this store · a demo collection`
          : `${v.total} products · ${v.in_stock} in stock at this store`}</div>
        ${filterBar(v, coll ? "collection" : "category")}
        ${v.products.length ? `<div class="qr-grid">${v.products.map(card).join("")}</div>` : emptyState("No products match these filters", "", true)}
      </div></div>`;
  }

  function product(v) {
    const p = v.product;
    const lite = { id: p.id, in_stock: p.in_stock, left: p.left, title: p.title };
    const others = v.other_stores.length ? `<div class="qr-note">Also in stock at:</div><div class="qr-stores">${v.other_stores.map((o) =>
      `<button class="qr-chip" data-act="setstore" data-store="${o.id}">${esc(o.store)} · ${o.left} left</button>`).join("")}</div>` : "";
    return `<div class="qr-crumbs"><button data-act="home">Home</button> / <button data-act="category" data-key="${esc(p.category)}">${esc(p.category_display)}</button> / ${esc(p.type)}</div>
      <div class="qr-pdp"><div class="qr-card-img qr-t-${esc(p.category)}">${productArt(p)}<span class="qr-veg ${p.veg ? "" : "qr-nonveg"}"></span><span class="qr-brandtag">${esc(p.brand)}</span></div>
        <div><div class="qr-pdp-brand">${esc(p.brand)}</div><h1>${esc(p.title)}</h1><div class="qr-card-size">${esc(p.size)} · ${p.veg ? "Vegetarian" : "Non-vegetarian"}</div>
          <div class="qr-pdp-price">${rupees(p.price)}</div><div class="qr-pdp-unit">${rupees(v.unit_price)} per ${v.unit} · simulated price, inclusive of taxes in this demo</div>
          <div class="qr-stockline"><span class="qr-dot ${p.in_stock ? "" : "qr-red"}"></span>${p.in_stock ? (p.low_stock ? `Only ${p.left} left at this store` : "In stock at this store") : "Out of stock at this store"}</div>
          <div class="qr-pdp-buy"><span data-foot="${p.id}" data-p='${esc(JSON.stringify(lite))}'>${p.in_stock || cartQty(p.id) ? stepper(p) : ""}</span>${heart(p, true)}</div>
          ${v.sizes.length ? `<div class="qr-note">Pack sizes</div><div class="qr-sizes">${v.sizes.map((x) => `<button class="qr-size ${x.current ? "qr-on" : ""}" ${x.current ? 'aria-current="true"' : `data-act="product" data-pid="${x.id}"`}>
            <b>${esc(x.size)}</b><span>${rupees(x.price)}</span><small>${rupees(x.unit_price)}/${v.unit === "piece" ? "pc" : v.unit === "litre" ? "l" : "kg"}${x.in_stock ? "" : " · out of stock"}</small></button>`).join("")}</div>` : ""}
          ${others}
          <div class="qr-facts"><div class="qr-fact"><small>Category</small><b>${esc(p.category_display)}</b></div><div class="qr-fact"><small>Type</small><b>${esc(p.type)}</b></div>
            <div class="qr-fact"><small>Pack size</small><b>${esc(p.size)}</b></div><div class="qr-fact"><small>Delivery</small><b>~${S.data.meta.delivery_minutes} min (simulated)</b></div></div>
          <div class="qr-note">Product photo not available in the dataset; the picture is an illustration of the product type.</div></div></div>
      ${v.substitutes.length ? `<section class="qr-section"><div class="qr-section-h"><div><h2>In-stock alternatives</h2><p>chosen by QuickRank's substitution model for this store</p></div></div><div class="qr-grid">${v.substitutes.map(card).join("")}</div></section>` : ""}
      ${v.similar.length ? shelf({ title: `More ${p.type.toLowerCase()} in stock`, products: v.similar }) : ""}
      ${shelf({ title: "Recently viewed", products: S.data.viewed.filter((x) => x.id !== p.id) })}`;
  }

  function checkout(v) {
    const c = S.data.cart;
    const store = S.data.meta.stores.find((s) => s.id === S.data.state.store);
    if (!c.count) return emptyState("Your cart is empty", "Add something first.", false, true);
    const slotBtn = (x) => `<button class="qr-slot ${x.id === v.slot ? "qr-on" : ""}" data-act="slot" data-slot="${esc(x.id)}" aria-pressed="${x.id === v.slot}">
        <b>${x.kind === "express" ? "Express" : `${dayLabel(x.start)}, ${hhmm(x.start)}–${hhmm(x.end)}`}</b>
        <small>${x.kind === "express" ? `~${S.data.meta.delivery_minutes} min` : "scheduled slot"}</small></button>`;
    const addr = v.addresses.map((a) => `<button class="qr-slot ${a.id === v.address ? "qr-on" : ""}" data-act="addr" data-addr="${a.id}" aria-pressed="${a.id === v.address}"><b>${esc(a.label)}</b><small>${esc(a.line)}</small></button>`).join("");
    const na = c.items.filter((i) => !i.available).length;
    return `<div class="qr-crumbs"><button data-act="home">Home</button> / Checkout</div><h1 class="qr-h1">Checkout</h1>
      <div class="qr-checkout"><div style="display:flex;flex-direction:column;gap:12px">
        <div class="qr-demo-note"><b>This is a demo.</b> No order is sent to a store, no payment is taken and nothing is delivered. Slots, addresses, offers and tracking are simulated.</div>
        <div class="qr-box"><b>Deliver to</b> <small class="qr-count">demo addresses only; the demo never asks for yours</small><div class="qr-slots">${addr}</div></div>
        <div class="qr-box"><b>Delivery time</b> <small class="qr-count">from ${esc(store.name)}, ${esc(store.city)}</small><div class="qr-slots">${v.slots.map(slotBtn).join("")}</div></div>
        <div class="qr-box"><b>${c.count} item${c.count > 1 ? "s" : ""}</b>${na ? `<div class="qr-line-sub" style="color:var(--qr-danger)">${na} unavailable item${na > 1 ? "s stay" : " stays"} in your cart and won't be ordered.</div>` : ""}
          ${c.items.filter((i) => i.available).map(lineItem).join("")}</div></div>
        <div style="display:flex;flex-direction:column;gap:12px">${offersBox(c)}
        <div class="qr-box">${bill(c)}<button class="qr-primary" style="margin-top:14px" data-act="place"><span>${rupees(c.total)}</span><span>Place demo order ›</span></button>
          <p class="qr-note">Payment is not supported in this demo.</p></div></div></div>
      <div class="qr-paybar"><span><b>${rupees(c.total)}</b><small>${c.discount ? `you save ${rupees(c.discount)} · ` : ""}demo order</small></span><button class="qr-primary" data-act="place">Place demo order ›</button></div>`;
  }
  function offersBox(c) {
    const cur = c.coupon;
    const row = (o) => `<div class="qr-offer ${o.eligible ? "" : "qr-offer-off"}"><div><b>${esc(o.code)}</b> · ${esc(o.title)}
        <div class="qr-line-sub">${o.eligible ? esc(o.rule) : esc(o.reason[0].toUpperCase() + o.reason.slice(1))}</div></div>
      ${cur && cur.code === o.code ? '<button class="qr-link" data-act="coupon" data-code="">Remove</button>'
        : `<button class="qr-link" data-act="coupon" data-code="${esc(o.code)}" ${o.eligible ? "" : "disabled"}>Apply</button>`}</div>`;
    return `<div class="qr-box"><b>Offers</b> <span class="qr-tag-sim">SIMULATED</span>
      ${cur ? `<div class="qr-applied ${cur.eligible ? "" : "qr-warn"}">${cur.eligible ? `${esc(cur.code)} applied: you save ${rupees(cur.discount)}` : `${esc(cur.code)} does not apply yet: ${esc(cur.reason)}`}</div>` : ""}
      ${c.offers.map(row).join("")}
      <form class="qr-coupon-form" data-form="coupon"><input class="qr-input" name="code" maxlength="20" placeholder="Have a demo code?" aria-label="Coupon code" autocomplete="off"><button class="qr-secondary" type="submit">Apply</button></form>
      <p class="qr-note">Demo coupons written for this project. No retailer offers them.</p></div>`;
  }

  // tracking is a fixed timeline (server-computed epochs); the browser only decides which stage "now" is in
  const nowS = () => Date.now() / 1000 + (S.clockSkew || 0);
  function liveStatus(o) {
    const st = o.status;
    if (st.key === "cancelled") return { key: "cancelled", label: "Cancelled", can_cancel: false, stages: st.stages };
    const t = nowS();
    const reached = st.stages.filter((x) => x.at <= t);
    const cur = reached.length ? reached[reached.length - 1] : st.stages[0];
    const out = st.stages.find((x) => x.key === "out");
    return { key: cur.key, label: cur.label, can_cancel: st.can_cancel && t < out.at, stages: st.stages };
  }
  function etaText(o, st) {
    const del = st.stages[st.stages.length - 1].at;
    const m = Math.max(1, Math.round((del - nowS()) / 60));
    return o.slot.kind === "express" ? `arriving in ~${m} min` : `slot ${hhmm(o.slot.start)}–${hhmm(o.slot.end)}`;
  }
  function order(v) {
    const o = v.order;
    const st = liveStatus(o);
    const steps = st.stages.map((x) => {
      const done = st.key !== "cancelled" && x.at <= nowS();
      return `<li class="${done ? "qr-done" : ""} ${x.key === st.key ? "qr-cur" : ""}"><span class="qr-dotstep"></span><div><b>${esc(x.label)}</b><small>${done ? hhmm(x.at) : (st.key === "cancelled" ? "—" : `expected ${hhmm(x.at)}`)}</small></div></li>`;
    }).join("");
    const head = v.just_placed && st.key !== "cancelled" ? "Demo order placed" : (st.key === "cancelled" ? "Order cancelled" : st.label);
    return `<div class="qr-crumbs"><button data-act="home">Home</button> / <button data-act="orders">My orders</button> / ${esc(o.id)}</div>
      <div class="qr-orderpage"><div style="display:flex;flex-direction:column;gap:12px">
        <div class="qr-box qr-track"><div class="qr-track-h">${st.key === "cancelled" ? "" : `<div class="qr-tick qr-tick-s"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg></div>`}
          <div><h1 class="qr-h1" style="margin:0">${esc(head)}</h1><div class="qr-count">${esc(o.id)} · ${st.key === "delivered" || st.key === "cancelled" ? "" : esc(etaText(o, st)) + " · "}tracking is simulated</div></div></div>
          <ol class="qr-steps ${st.key === "cancelled" ? "qr-cancelled" : ""}">${steps}</ol>
          <div class="qr-track-actions">${st.can_cancel ? `<button class="qr-secondary" data-act="cancelorder" data-oid="${esc(o.id)}">Cancel order</button>` : ""}
            <button class="qr-secondary" data-act="reorder" data-oid="${esc(o.id)}">Order these again</button>
            <button class="qr-link" data-act="home">Continue shopping</button></div></div>
        <div class="qr-demo-note">Nothing was ordered or charged. QuickRank is a search and ranking demo; there is no payment, store or delivery integration.</div>
        <div class="qr-box"><b>${o.items.length} item${o.items.length > 1 ? "s" : ""}</b>${o.items.map((i) => `<div class="qr-line-item"><div class="qr-line-thumb qr-t-${esc(i.category)}">${productArt(i)}</div>
          <div><button class="qr-line-title qr-link-plain" data-act="product" data-pid="${i.id}">${esc(i.title)}</button><div class="qr-line-sub">${esc(i.size)} · ${rupees(i.price)} × ${i.qty}</div></div>
          <div class="qr-line-right"><b>${rupees(i.line_total)}</b></div></div>`).join("")}</div></div>
        <div style="display:flex;flex-direction:column;gap:12px"><div class="qr-box"><b>Delivery</b><div class="qr-line-sub">${esc(o.address.label)} · ${esc(o.address.line)}</div>
          <div class="qr-line-sub">From ${esc(o.store)} · ${o.slot.kind === "express" ? "Express" : `${dayLabel(o.slot.start)}, ${hhmm(o.slot.start)}–${hhmm(o.slot.end)}`} · placed ${dayLabel(o.placed_at)} ${hhmm(o.placed_at)}</div></div>
          <div class="qr-box">${bill({ subtotal: o.subtotal, delivery_fee: o.delivery_fee, discount: o.discount, coupon: o.coupon ? { code: o.coupon, eligible: true } : null, total: o.total, to_free: 0 }, "Bill")}</div></div></div>`;
  }
  function orders(v) {
    if (!v.orders.length) return emptyState("No demo orders yet", "Orders you place in this demo show up here, with simulated tracking.", false, true);
    return `<div class="qr-crumbs"><button data-act="home">Home</button> / My orders</div><h1 class="qr-h1">My orders</h1>
      <p class="qr-count" style="margin-bottom:12px">Demo orders kept in this browser (the newest 10). Nothing was charged or delivered.</p>
      <div class="qr-orders">${v.orders.map((o) => { const st = liveStatus(o); return `<div class="qr-box qr-order-row">
        <button class="qr-order-main" data-act="order" data-oid="${esc(o.id)}"><b>${esc(o.id)}</b><span class="qr-status qr-st-${st.key}">${esc(st.label)}</span>
          <small>${dayLabel(o.placed_at)} ${hhmm(o.placed_at)} · ${o.items.length} item${o.items.length > 1 ? "s" : ""} · ${rupees(o.total)} · ${esc(o.store)}</small>
          <small>${esc(o.items.slice(0, 3).map((i) => i.title).join(", "))}${o.items.length > 3 ? ` +${o.items.length - 3} more` : ""}</small></button>
        <div class="qr-order-acts"><button class="qr-link" data-act="order" data-oid="${esc(o.id)}">${["delivered", "cancelled"].includes(st.key) ? "Details" : "Track"}</button><button class="qr-link" data-act="reorder" data-oid="${esc(o.id)}">Reorder</button></div></div>`; }).join("")}</div>`;
  }
  function wishlist(v) {
    if (!v.products.length) return emptyState("Your wishlist is empty", "Tap the heart on any product to save it for later.", false, true);
    return `<div class="qr-crumbs"><button data-act="home">Home</button> / Wishlist</div><h1 class="qr-h1">Wishlist</h1>
      <p class="qr-count" style="margin-bottom:12px">${v.products.length} saved · stock shown for ${esc(S.data.meta.stores.find((s) => s.id === S.data.state.store).name)}</p>
      <div class="qr-grid">${v.products.map(card).join("")}</div>`;
  }

  function insights(v) {
    const m = v.metrics;
    const met = (b, s, src) => `<div class="qr-metric"><b>${b}</b><span>${s}</span><small>${src}</small></div>`;
    return `<div class="qr-crumbs"><button data-act="home">Home</button> / How QuickRank works</div>
      <h1 class="qr-h1">How QuickRank works</h1><p class="qr-count" style="margin-bottom:16px">What runs behind the search box, what is real and what is simulated.</p>
      <div class="qr-prose">
        <h2>Two engines behind one search box</h2>
        <p><b>Dark store (simulated, shoppable).</b> A seeded quick-commerce world: ${m.world.products.toLocaleString("en-IN")} SKUs, ${m.world.stores} stores, ${m.world.users.toLocaleString("en-IN")} simulated shoppers and ${m.world.sessions.toLocaleString("en-IN")} simulated search sessions with position-biased clicks. Prices, stock, shoppers and delivery are all simulated.</p>
        <div class="qr-flow"><div><b>Query understanding</b>typo correction, Hinglish aliases (doodh → milk), pack sizes, brands</div><div><b>Hybrid retrieval</b>BM25F + a two-tower encoder fine-tuned on clicks, fused with RRF</div><div><b>Stock filter</b>only what this store can deliver; exact matches out of stock get substitutes</div><div><b>LambdaMART</b>from-scratch, trained on clicks with inverse-propensity weights to undo position bias</div><div><b>Personalisation</b>user features from each shopper's simulated history</div></div>
        <p><b>Amazon catalogue (real, view only).</b> ${m.catalog_size.toLocaleString("en-IN")} US products and human relevance labels from the Amazon Shopping Queries (ESCI) dataset.</p>
        <div class="qr-flow"><div><b>BM25</b>sparse keyword retrieval, 200 candidates</div><div><b>Two-tower + FAISS</b>hashed word and character n-gram encoder, IVF index (nprobe ${m.nprobe}), 200 candidates</div><div><b>RRF fusion</b>keeps the top 100</div><div><b>LightGBM LambdaMART</b>10 features, re-ranks the 100</div><div><b>Memory-lean serving</b>NumPy encoders and memory-mapped indexes, no PyTorch in this demo</div></div>
        <h2>Measured results</h2>
        <div class="qr-metrics">
          ${met(m.esci_lgbm.toFixed(4), "NDCG, LightGBM ranker on ESCI", `official ESCI ranking task, ${m.esci_test_queries.toLocaleString("en-IN")} test queries, gains E=1 S=0.1 C=0.01; BM25 alone ${m.esci_bm25.toFixed(4)}`)}
          ${met(m.e2e_rerank.toFixed(4), "NDCG@10 over the full catalogue", `retrieval + re-ranking on ${m.e2e_queries.toLocaleString("en-IN")} test queries; retrieval only ${m.e2e_retrieval.toFixed(4)}`)}
          ${met(m.recall_hybrid.toFixed(4), "Recall@100, hybrid retrieval", `exact-match products found in the top 100 of 1.2M; BM25 alone ${m.recall_bm25.toFixed(4)}`)}
          ${met(m.sim_quickrank.toFixed(4), "NDCG@10 in the simulator", `${m.sim_sessions.toLocaleString("en-IN")} held-out simulated sessions; stock-blind baseline ${m.sim_v0.toFixed(4)} with ${(m.sim_v0_oos * 100).toFixed(1)}% out-of-stock in the top 10`)}
        </div>
        <p class="qr-note">All numbers are read from the evaluation reports in the published <code>artifacts-v2</code> release. Simulator results show the system works under known assumptions; they are not real-traffic measurements.</p>
        <h2>What is real and what is not</h2>
        <table class="qr-table"><tr><th>Part</th><th>Status</th></tr>
          <tr><td>Amazon products, titles, brands, relevance labels</td><td><span class="qr-tag-real">REAL</span> ESCI dataset</td></tr>
          <tr><td>Dark-store products, prices, stores, stock, shoppers, clicks</td><td><span class="qr-tag-sim">SIMULATED</span></td></tr>
          <tr><td>Delivery time and fee, checkout</td><td><span class="qr-tag-sim">SIMULATED</span> no orders or payments</td></tr>
          <tr><td>Product images</td><td>not in either dataset; original illustrations of each product type are shown</td></tr>
          <tr><td>This website</td><td>Streamlit Community Cloud demo running the same models</td></tr>
          <tr><td>FastAPI service (search API, auth, metrics)</td><td>implemented and tested in Docker by CI; <b>not publicly deployed</b></td></tr></table>
        <p>Source, evaluation details and API docs: <a href="https://github.com/dharmpreetgithub/QuickRank" target="_blank" rel="noopener">github.com/dharmpreetgithub/QuickRank</a></p>
      </div>`;
  }

  function emptyState(title, text, clear = false, shop = false) {
    return `<div class="qr-empty"><div style="font-size:40px">🛒</div><h3>${esc(title)}</h3><p>${esc(text)}</p>
      ${clear ? '<button class="qr-secondary" data-act="clearfilters">Clear filters</button>' : ""}${shop ? '<button class="qr-secondary" data-act="home">Start shopping</button>' : ""}</div>`;
  }

  function lineItem(i) {
    return `<div class="qr-line-item ${i.available ? "" : "qr-na"}"><div class="qr-line-thumb qr-t-${esc(i.category)}">${productArt(i)}</div>
      <div><div class="qr-line-title">${esc(i.title)}</div><div class="qr-line-sub">${esc(i.size)} · ${rupees(i.price)}</div>
        ${i.available ? "" : `<div class="qr-line-sub" style="color:var(--qr-danger)">Not available at this store</div>
          ${i.swap ? `<button class="qr-swap" data-act="swap" data-pid="${i.id}">Swap for ${esc(i.swap.title)} · ${rupees(i.swap.price)}</button>` : ""}`}</div>
      <div class="qr-line-right">${i.available ? `<span data-foot="${i.id}" data-p='${esc(JSON.stringify({ id: i.id, in_stock: true, left: i.left, title: i.title }))}'>${stepper({ ...i, in_stock: true })}</span><b>${rupees(i.line_total)}</b>`
        : `<button class="qr-remove" data-act="remove" data-pid="${i.id}">Remove</button>`}</div></div>`;
  }
  function bill(c, title = "Bill details") {
    const pct = Math.min(100, (c.subtotal / c.free_delivery_from) * 100);
    return `<b>${title}</b>
      <div class="qr-bill-row"><span>Items total</span><span>${rupees(c.subtotal)}</span></div>
      ${c.discount ? `<div class="qr-bill-row qr-save"><span>Coupon ${esc(c.coupon?.code || "")} <small>(simulated offer)</small></span><span>−${rupees(c.discount)}</span></div>` : ""}
      <div class="qr-bill-row"><span>Delivery fee <small>(simulated)</small></span><span>${c.delivery_fee ? rupees(c.delivery_fee) : "FREE"}</span></div>
      ${c.to_free > 0 ? `<div class="qr-line-sub">Add ${rupees(c.to_free)} more for free delivery</div><div class="qr-freebar"><div style="width:${pct}%"></div></div>` : ""}
      <div class="qr-bill-row qr-total"><span>Grand total</span><span>${rupees(c.total)}</span></div>`;
  }

  // ---------------------------------------------------------------- overlays
  function chatMsg(m, isLast) {
    if (m.role === "user") return `<div class="qr-msg qr-me">${esc(m.text)}</div>`;
    const prods = (m.products || []).map((p, n) => `<div class="qr-chat-prod">
        <span class="qr-chat-n">${n + 1}</span>
        <button class="qr-line-thumb qr-t-${esc(p.category)}" data-act="product" data-pid="${p.id}" aria-label="${esc(p.title)}">${productArt(p)}</button>
        <div class="qr-chat-pt"><button class="qr-link-plain" data-act="product" data-pid="${p.id}">${esc(p.title)}</button>
          <div class="qr-line-sub">${rupees(p.price)} · ${p.in_stock ? (p.low_stock ? `only ${p.left} left` : "in stock") : "out of stock here"}</div>
          ${p.why ? `<div class="qr-why">${p.why.map(esc).join(" · ")}</div>` : ""}</div>
        <span data-foot="${p.id}" data-p='${esc(JSON.stringify({ id: p.id, in_stock: p.in_stock, left: p.left, title: p.title }))}'>${stepper(p)}</span>
      </div>`).join("");
    const prop = m.proposal && isLast && S.data.chat_pending ? `<div class="qr-chat-confirm">
        <button class="qr-primary qr-small" data-act="ask_yes" data-token="${esc(m.proposal.confirmation || "")}">${m.proposal.lines.every((l) => !l.action || l.action === "add") ? `Yes, add ${m.proposal.lines.length} item${m.proposal.lines.length > 1 ? "s" : ""}` : "Yes, change my cart"}</button>
        <button class="qr-secondary qr-small" data-act="ask_no">No</button></div>` : "";
    const plan = Object.entries(m.plan || {}).filter(([k]) => !["planner"].includes(k))
      .map(([k, v]) => `<code>${esc(k)}=${esc(typeof v === "object" ? JSON.stringify(v) : v)}</code>`).join(" ");
    const steps = (m.trace || []).map((t) => `<li><code>${esc(t.tool)}</code>(${esc(JSON.stringify(t.args))}) → ${t.ok ? esc(t.summary) : "error: " + esc(t.error)} <small>${t.ms} ms</small></li>`).join("");
    return `<div class="qr-msg qr-bot"><div class="qr-msg-text">${esc(m.text)}</div>${prods ? `<div class="qr-chat-prods">${prods}</div>` : ""}${prop}
      <details class="qr-how"><summary>How I got this</summary>
        <div>Planner: <b>${esc(m.plan?.planner || "rules")}</b> (deterministic, no LLM${m.tokens ? "" : ", 0 tokens"}) · ${m.ms} ms · reply ${m.grounded ? "verified against tool results" : "replaced: could not be verified"}</div>
        <div class="qr-how-plan">${plan || "<code>no constraints</code>"}</div>
        ${steps ? `<ol>${steps}</ol>` : "<div>No tools needed.</div>"}
      </details></div>`;
  }
  function chatPanel(enter, draft) {
    const chat = S.data.chat || [];
    const intro = `<div class="qr-msg qr-bot"><div class="qr-msg-text">I search this store with QuickRank, build baskets within a budget, compare products, find alternatives and check other stores. I only use the store's data: prices and stock are simulated, and there's no nutrition or review data. I'll ask before anything goes into your cart.</div>
      <div class="qr-chips">${ASK_EXAMPLES.map((x) => `<button class="qr-chip" data-act="ask_example" data-q="${esc(x)}">${esc(x)}</button>`).join("")}</div></div>`;
    return `<div class="qr-scrim" data-act="ask_close"></div><aside class="qr-drawer qr-chat${enter}" role="dialog" aria-label="Shopping assistant">
      <div class="qr-drawer-h"><h3>Ask QuickRank</h3><div>${chat.length ? '<button class="qr-link" data-act="ask_clear">Clear</button>' : ""}<button class="qr-x" data-act="ask_close" aria-label="Close assistant">×</button></div></div>
      <div class="qr-drawer-b qr-chat-log" aria-live="polite">${intro}${chat.map((m, n) => chatMsg(m, n === chat.length - 1)).join("")}
        ${S.asking ? '<div class="qr-msg qr-bot qr-typing">Searching the store…</div>' : ""}</div>
      <form class="qr-chat-form" data-form="ask"><input class="qr-chat-input" type="text" maxlength="300" placeholder="e.g. veg breakfast for 2 under ₹200" aria-label="Message the assistant" value="${esc(draft)}" autocomplete="off">
        <button class="qr-primary qr-small" type="submit" aria-label="Send">Send</button></form>
    </aside>`;
  }

  function renderLayer() {
    const d = S.data;
    let html = "";
    const enter = (S.drawer && !S.drawerWas) ? " qr-enter" : "";     // animate on open only, not on every update
    const menter = (S.modal && !S.modalWas) ? " qr-enter" : "";
    const center = (S.chat && !S.chatWas) ? " qr-enter" : "";
    S.drawerWas = S.drawer; S.modalWas = S.modal; S.chatWas = S.chat;
    const chatInput = layer.querySelector(".qr-chat-input");
    const draft = chatInput ? chatInput.value : (S.chatDraft || "");
    const chatFocused = chatInput && document.activeElement === chatInput;
    if (S.chat) html += chatPanel(center, draft);
    if (S.drawer) {
      const c = d.cart;
      const store = d.meta.stores.find((s) => s.id === d.state.store);
      html += `<div class="qr-scrim" data-act="close"></div><aside class="qr-drawer${enter}" role="dialog" aria-label="Cart">
        <div class="qr-drawer-h"><h3>My cart</h3><button class="qr-x" data-act="close" aria-label="Close cart">×</button></div>
        <div class="qr-drawer-b">${c.items.length ? `
          <div class="qr-box qr-eta-box"><span class="qr-clock">${CLOCK}</span><div><b>Delivery in ~${d.meta.delivery_minutes} minutes</b><div class="qr-line-sub">simulated · from ${esc(store.name)}, ${esc(store.city)}</div></div></div>
          ${c.unavailable ? `<div class="qr-demo-note">${c.unavailable} item${c.unavailable > 1 ? "s are" : " is"} not available at this store. Swap or remove ${c.unavailable > 1 ? "them" : "it"}.</div>` : ""}
          <div class="qr-box">${c.items.map(lineItem).join("")}</div><div class="qr-box">${bill(c)}
            ${c.coupon ? "" : (c.offers.some((o) => o.eligible) ? `<div class="qr-line-sub qr-hint">A demo offer applies to this cart: pick it at checkout.</div>` : "")}</div>`
          : `<div class="qr-empty" style="border:0;background:none"><div style="font-size:40px">🛍️</div><h3>Your cart is empty</h3><p>Items you add will show up here.</p><button class="qr-secondary" data-act="close">Continue shopping</button></div>`}</div>
        ${c.count ? `<div class="qr-drawer-f"><button class="qr-primary" data-act="checkout"><span>${rupees(c.total)} <small style="font-weight:600;opacity:.8">TOTAL</small></span><span>Proceed to checkout ›</span></button></div>` : ""}
      </aside>`;
    }
    if (S.modal === "stores") {
      const by = {};
      d.meta.stores.forEach((s) => { (by[s.city] = by[s.city] || []).push(s); });
      html += `<div class="qr-scrim" data-act="close"></div><div class="qr-modal${menter}" role="dialog" aria-label="Choose a store">
        <div style="display:flex;justify-content:space-between;align-items:center"><h3>Choose your dark store</h3><button class="qr-x" data-act="close" aria-label="Close">×</button></div>
        <p class="qr-count" style="margin:4px 0 0">Each store has its own (simulated) stock, so search results and availability change with the store.</p>
        ${Object.entries(by).map(([city, list]) => `<div class="qr-city"><h4>${esc(city)}</h4><div class="qr-store-list">${list.map((s) =>
          `<button class="qr-store ${s.id === d.state.store ? "qr-on" : ""}" data-act="setstore" data-store="${s.id}"><b>${esc(s.name)}</b><small>${s.in_stock.toLocaleString("en-IN")} of ${d.meta.n_products.toLocaleString("en-IN")} in stock</small></button>`).join("")}</div></div>`).join("")}
      </div>`;
    }
    const sc = layer.querySelector(".qr-drawer:not(.qr-chat) .qr-drawer-b")?.scrollTop || 0;
    const chatN = (S.data.chat || []).length;
    layer.innerHTML = html;
    const body = layer.querySelector(".qr-drawer:not(.qr-chat) .qr-drawer-b");
    if (body && !enter) body.scrollTop = sc;
    const log = layer.querySelector(".qr-chat-log");
    if (log) { if (S.chatSeen !== chatN || center) log.scrollTop = log.scrollHeight; else log.scrollTop = S.chatScroll || 0; }
    S.chatSeen = chatN;
    const ci = layer.querySelector(".qr-chat-input");
    if (ci && (chatFocused || center)) { ci.focus(); ci.setSelectionRange(ci.value.length, ci.value.length); }
  }

  function renderMenu() {
    const d = S.data;
    const cur = d.meta.personas[d.state.persona];
    const btn = $(".qr-profile");
    const initials = cur.label.split(" ").map((w) => w[0]).join("").slice(0, 2);
    btn.setAttribute("aria-label", `Demo shopper: ${cur.label}. Switch shopper`);
    btn.innerHTML = `<span class="qr-avatar">${esc(initials)}</span><span class="qr-profile-name">${esc(cur.label)}<small>demo shopper ▾</small></span>
      ${S.menu ? `<div class="qr-menu" role="menu"><div class="qr-menu-h">Switch demo shopper. No sign-in needed; each has a simulated purchase history used for personalisation.</div>
        ${Object.entries(d.meta.personas).map(([k, p]) => `<div class="qr-menu-item ${k === d.state.persona ? "qr-on" : ""}" role="menuitem" tabindex="0" data-act="persona" data-persona="${k}">
          <span class="qr-avatar">${esc(p.label.split(" ").map((w) => w[0]).join("").slice(0, 2))}</span><span>${esc(p.label)}<small>${p.purchases ? p.purchases + " simulated purchases" : "no history"}</small></span></div>`).join("")}
        <div class="qr-menu-sep"></div>
        <div class="qr-menu-item" role="menuitem" tabindex="0" data-act="orders"><span class="qr-avatar">${CLOCK}</span><span>My orders<small>${d.orders_brief.length ? d.orders_brief.length + " demo order" + (d.orders_brief.length > 1 ? "s" : "") : "none yet"}</small></span></div>
        <div class="qr-menu-item" role="menuitem" tabindex="0" data-act="wishlistpage"><span class="qr-avatar">${HEART}</span><span>Wishlist<small>${d.wishlist.length} saved</small></span></div>
        <div class="qr-menu-item" role="menuitem" tabindex="0" data-act="insights"><span class="qr-avatar">i</span><span>How QuickRank works<small>models, data and metrics</small></span></div>
        <div class="qr-menu-item" role="menuitem" tabindex="0" data-act="forget"><span class="qr-avatar">×</span><span>Forget this visit<small>clear cart, wishlist and demo orders saved in this browser</small></span></div></div>` : ""}`;
  }

  // ---------------------------------------------------------------- suggestions (instant, from real catalogue strings)
  function suggestions(q) {
    const v = S.vocab;
    if (!v) return [];
    const t = q.toLowerCase().trim();
    if (!t) return [];
    const words = t.split(/\s+/);
    const hit = (s) => { const l = s.toLowerCase(); return words.every((w) => l.split(/[\s-]+/).some((x) => x.startsWith(w))); };
    const out = [];
    v.categories.filter((c) => hit(c.display)).slice(0, 1).forEach((c) => out.push({ s: c.display, kind: "Category", key: c.key }));
    (v.collections || []).filter((c) => hit(c.title)).slice(0, 1).forEach((c) => out.push({ s: c.title, kind: "Collection", key: c.key }));
    v.types.filter(hit).slice(0, 3).forEach((s) => out.push({ s, kind: "Product type" }));
    v.brands.filter(hit).slice(0, 2).forEach((s) => out.push({ s, kind: "Brand" }));
    v.titles.filter(hit).slice(0, 8 - out.length).forEach((s) => out.push({ s, kind: "Product" }));
    return out.slice(0, 8);
  }
  function renderSuggest() {
    if (!S.sugg) { suggestEl.hidden = true; return; }
    const q = input.value;
    const recent = S.data.state.recent;
    let html = "";
    if (!q.trim()) {
      html += recent.length ? `<div class="qr-suggest-h">Recent searches <button data-act="clearrecent">Clear</button></div><div class="qr-chips">${recent.map((r) => `<button class="qr-chip" data-act="search" data-q="${esc(r)}">${esc(r)}</button>`).join("")}</div>` : "";
      if (S.vocab?.popular?.length) html += `<div class="qr-suggest-h">Popular in the simulated search logs</div><div class="qr-chips">${S.vocab.popular.map((r) => `<button class="qr-chip" data-act="search" data-q="${esc(r)}">${esc(r)}</button>`).join("")}</div>`;
      html += `<div class="qr-suggest-h">Try</div><div class="qr-chips">${["doodh 1 litre", "amul buter 500g", "atta 5kg", "chips", "shampoo", "wireless earbuds"].map((r) => `<button class="qr-chip" data-act="search" data-q="${r}">${r}</button>`).join("")}</div>`;
    } else {
      const list = suggestions(q);
      const words = q.toLowerCase().trim().split(/\s+/);
      const mark = (s) => esc(s).replace(new RegExp("\\b(" + words.map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "gi"), "<mark>$1</mark>");
      html += `<button class="qr-suggest-item ${S.suggIdx === -1 ? "" : ""}" data-act="search" data-q="${esc(q)}"><span class="qr-sic">${SEARCH_ICON}</span>Search for “${esc(q)}”<span class="qr-kind">typos are fine</span></button>`;
      const go = (x) => (x.kind === "Category" ? `data-act="sugg_nav" data-page="category" data-key="${esc(x.key)}"`
        : x.kind === "Collection" ? `data-act="sugg_nav" data-page="collection" data-key="${esc(x.key)}"` : `data-act="search" data-q="${esc(x.s)}"`);
      html += list.map((x, n) => `<button class="qr-suggest-item ${n === S.suggIdx ? "qr-active" : ""}" ${go(x)}><span class="qr-sic">${x.kind === "Brand" ? "B" : x.kind === "Product type" ? "#" : x.kind === "Category" || x.kind === "Collection" ? "▦" : "•"}</span><span>${mark(x.s)}</span><span class="qr-kind">${x.kind}</span></button>`).join("");
    }
    suggestEl.innerHTML = html;
    suggestEl.hidden = !html;
  }

  // ---------------------------------------------------------------- main render
  function render() {
    const d = S.data;
    const store = d.meta.stores.find((s) => s.id === d.state.store);
    $(".qr-loc").innerHTML = `<div class="qr-loc-eta">~${d.meta.delivery_minutes} min <small>simulated</small></div><div class="qr-loc-store">${esc(store.name)}, ${esc(store.city)}</div>`;
    renderMenu();
    refreshCartButton();
    const v = d.view;
    const pages = { home, search, category, collection: category, product, checkout, order, orders, wishlist, insights };
    const key = v.page + "|" + (v.category || v.collection || "") + "|" + (v.product?.id ?? "") + "|" + (v.order?.id || "");
    page.innerHTML = (pages[v.page] || home)(v);
    if (S.lastPage !== null && S.lastPage !== key) {   // new page, not a refresh: start at the top
      // Streamlit scrolls its main section, not the window, so scroll whichever ancestor actually scrolls
      for (let el = root.parentElement; el; el = el.parentElement) if (el.scrollTop > 0) el.scrollTop = 0;
      window.scrollTo({ top: 0 });
    }
    S.lastPage = key;
    if (v.page === "search" && document.activeElement !== input && input.value !== v.query) input.value = v.query;
    if (v.page !== "search" && S.lastShown === "search" && document.activeElement !== input) input.value = "";   // left search
    S.lastShown = v.page;
    $(".qr-search-clear").hidden = !input.value;
    renderLayer();
    renderSuggest();
    if (d.toast) toast(d.toast);
  }
  function toast(msg) {
    clearTimeout(S.toastTimer);
    let t = root.querySelector(".qr-toast");
    if (!t) { t = document.createElement("div"); t.className = "qr-toast"; t.setAttribute("role", "status"); root.appendChild(t); }
    t.textContent = msg;
    S.toastTimer = setTimeout(() => t.remove(), 3500);
  }

  // ---------------------------------------------------------------- interaction
  function runSearch(q) {
    q = (q || "").trim();
    clearTimeout(S.debounce);
    S.sugg = false; renderSuggest();
    if (!q) return;
    input.value = q;
    $(".qr-search-clear").hidden = false;
    page.classList?.add("qr-dim");
    $(".qr-main").classList.add("qr-dim");
    send("search", { q });
  }
  input.addEventListener("focus", () => { S.sugg = true; S.suggIdx = -1; renderSuggest(); });
  input.addEventListener("input", () => {
    S.sugg = true; S.suggIdx = -1; renderSuggest();
    $(".qr-search-clear").hidden = !input.value;
    clearTimeout(S.debounce);
    const q = input.value.trim();
    if (q.length >= 2) S.debounce = setTimeout(() => { $(".qr-main").classList.add("qr-dim"); send("search", { q, live: true }); }, 350);
  });
  input.addEventListener("keydown", (e) => {
    const items = suggestions(input.value);
    if (e.key === "Enter") {
      e.preventDefault();
      const it = S.suggIdx >= 0 ? items[S.suggIdx] : null;
      if (it && it.key) { S.sugg = false; renderSuggest(); input.value = ""; send("nav", { page: it.kind === "Category" ? "category" : "collection", key: it.key }); }
      else runSearch(it ? it.s : input.value);
      input.blur();
    }
    else if (e.key === "ArrowDown") { e.preventDefault(); S.suggIdx = Math.min(items.length - 1, S.suggIdx + 1); renderSuggest(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); S.suggIdx = Math.max(-1, S.suggIdx - 1); renderSuggest(); }
    else if (e.key === "Escape") { S.sugg = false; renderSuggest(); input.blur(); }
  });
  document.addEventListener("mousedown", (e) => {
    if (!root.contains(e.target) || !e.target.closest(".qr-search")) { if (S.sugg) { S.sugg = false; renderSuggest(); } }
    if (S.menu && !e.target.closest(".qr-profile")) { S.menu = false; renderMenu(); }
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && (S.drawer || S.modal || S.chat)) { S.drawer = false; S.modal = null; S.chat = false; renderLayer(); } });

  function askSend(text, confirmation) {
    text = (text || "").trim();
    if (!text || S.asking) return;
    S.asking = true; S.chatDraft = ""; S.chat = true; S.drawer = false;
    const ci = layer.querySelector(".qr-chat-input"); if (ci) ci.value = "";
    renderLayer();
    send("ask", confirmation ? { text, confirmation } : { text });
  }
  root.addEventListener("submit", (e) => {
    const c = e.target.closest("[data-form=coupon]");
    if (c) { e.preventDefault(); const code = c.querySelector("input").value.trim(); if (code) send("set_coupon", { code }); return; }
    const f = e.target.closest("[data-form=ask]");
    if (!f) return;
    e.preventDefault();
    askSend(f.querySelector(".qr-chat-input").value);
  });
  root.addEventListener("change", (e) => {
    const sel = e.target.closest("[data-change]");
    if (!sel) return;
    const v = S.data.view;
    const f = { ...(v.filters || {}) };
    if (sel.dataset.change === "sort") return send("refine", { sort: sel.value, filters: f });
    if (sel.dataset.change === "price") {
      const [lo, hi] = sel.value.split("-").map((x) => (x ? Number(x) : null));
      delete f.min_price; delete f.max_price;
      if (lo) f.min_price = lo;
      if (hi) f.max_price = hi;
      return send("refine", { sort: v.sort, filters: f });
    }
    if (sel.value) f[sel.dataset.change] = sel.value; else delete f[sel.dataset.change];
    send("refine", { sort: v.sort, filters: f });
  });

  root.addEventListener("click", (e) => {
    const el = e.target.closest("[data-act]");
    if (!el || !root.contains(el)) return;
    const a = el.dataset.act;
    const pid = el.dataset.pid !== undefined ? Number(el.dataset.pid) : null;
    if (el.tagName === "A" && el.getAttribute("href") === "#") e.preventDefault();
    const v = S.data.view;
    switch (a) {
      case "home": S.drawer = false; S.modal = null; send("nav", { page: "home" }); break;
      case "insights": S.menu = false; S.drawer = false; send("nav", { page: "insights" }); break;
      case "category": send("nav", { page: "category", key: el.dataset.key }); break;
      case "collection": send("nav", { page: "collection", key: el.dataset.key }); break;
      case "sugg_nav": S.sugg = false; renderSuggest(); input.value = ""; input.blur(); send("nav", { page: el.dataset.page, key: el.dataset.key }); break;
      case "product": S.drawer = false; S.chat = false; send("nav", { page: "product", id: pid }); break;
      case "search": runSearch(el.dataset.q); break;
      case "clear": input.value = ""; input.focus(); $(".qr-search-clear").hidden = true; S.sugg = true; renderSuggest(); break;
      case "clearrecent": send("clear_recent"); break;
      case "add": setQty(pid, 1); break;
      case "inc": setQty(pid, Math.min(cartQty(pid) + 1, Number(el.dataset.max || 99))); break;
      case "dec": setQty(pid, cartQty(pid) - 1); break;
      case "remove": setQty(pid, 0); break;
      case "swap": send("swap", { pid }); break;
      case "cart": S.chat = false; S.drawer = true; renderLayer(); break;
      case "ask_open": S.drawer = false; S.modal = null; S.chat = true; renderLayer(); break;
      case "ask_close": S.chatDraft = layer.querySelector(".qr-chat-input")?.value || ""; S.chat = false; renderLayer(); break;
      case "ask_example": askSend(el.dataset.q); break;
      case "ask_yes": askSend("yes", el.dataset.token); break;   // confirms this proposal, not whichever is newest
      case "ask_no": askSend("no"); break;
      case "ask_clear": send("ask_clear"); break;
      case "close": S.drawer = false; S.modal = null; renderLayer(); break;
      case "checkout": S.drawer = false; renderLayer(); send("nav", { page: "checkout" }); break;
      case "place": send("place_order"); break;
      case "stores": S.modal = "stores"; renderLayer(); break;
      case "setstore": S.modal = null; send("set_store", { store: Number(el.dataset.store) }); break;
      case "menu": if (!e.target.closest(".qr-menu")) { S.menu = !S.menu; renderMenu(); } break;
      case "persona": S.menu = false; send("set_persona", { persona: el.dataset.persona }); break;
      case "scroll": { const t = el.parentElement.querySelector(".qr-shelf-track"); t.scrollBy({ left: Number(el.dataset.dir) * t.clientWidth * 0.8, behavior: "smooth" }); break; }
      case "toggle": { const f = { ...(v.filters || {}) }; const k = el.dataset.f;
        if (k === "max_price") { const on = f.max_price === 100 && !f.min_price; delete f.min_price; delete f.max_price; if (!on) f.max_price = 100; }
        else if (f[k]) delete f[k]; else f[k] = true;
        send("refine", { sort: v.sort, filters: f }); break; }
      case "ftype": { const f = { ...(v.filters || {}) }; if (el.dataset.type) f.type = el.dataset.type; else delete f.type; send("refine", { sort: v.sort, filters: f }); break; }
      case "clearfilters": send("refine", { sort: v.sort, filters: {} }); break;
      case "relevance": send("refine", { sort: "relevance", filters: v.filters || {} }); break;
      case "wish": send("wish", { pid }); break;
      case "wishlistpage": S.menu = false; S.drawer = false; send("nav", { page: "wishlist" }); break;
      case "orders": S.menu = false; S.drawer = false; send("nav", { page: "orders" }); break;
      case "order": send("nav", { page: "order", id: el.dataset.oid }); break;
      case "cancelorder": send("cancel_order", { id: el.dataset.oid }); break;
      case "reorder": send("reorder", { id: el.dataset.oid }); break;
      case "clearviewed": send("clear_viewed"); break;
      case "coupon": send("set_coupon", { code: el.dataset.code || null }); break;
      case "slot": send("set_slot", { slot: el.dataset.slot }); break;
      case "addr": send("set_address", { address: Number(el.dataset.addr) }); break;
      case "forget": S.menu = false; storeSet(null); send("forget"); break;
    }
  });

  return {
    update(data, setTrigger) {
      S.send = setTrigger;
      if (data.meta?.build) root.dataset.build = data.meta.build;
      if (data.meta?.mem) for (const [k, v] of Object.entries(data.meta.mem)) root.dataset["mem" + k.replace(/(^|_)(\w)/g, (_, __, c) => c.toUpperCase())] = v;
      if (data.vocab) S.vocab = data.vocab;
      if (data.now) S.clockSkew = data.now - Date.now() / 1000;
      S.data = data;
      // Keep this visit across reloads: first offer the saved snapshot to Python (which validates it), and only
      // after Python has answered start saving, so a fresh empty session never overwrites what was saved.
      if (!data.state.restored && !S.restoreSent) { S.restoreSent = true; send("restore", { snapshot: storeGet() }); }
      else if (data.state.restored && data.snapshot) storeSet(data.snapshot);
      if (!S.ticker) S.ticker = setInterval(() => {      // tracking moves on the clock: redraw order pages
        const p = S.data?.view?.page;
        if (S.pending) return;
        if (p === "order" || p === "orders") render();
        else if (p === "home") { const el = page.querySelector(".qr-orderstrip"); if (el) el.outerHTML = orderStrip(); }
      }, 20000);
      root.dataset.retries = S.retries;
      if (S.pending && data.ack >= S.pending && S.queue.length) {
        clearTimeout(S.retryTimer);
        transmit(S.queue.shift());                        // next queued event; keep the optimistic cart
      } else if (data.ack >= S.pending) {
        S.pending = 0;
        clearTimeout(S.retryTimer);
        S.optimistic = {};
        root.classList.remove("qr-loading");
        S.asking = false;
        $(".qr-main").classList.remove("qr-dim");
      }
      render();
      if (!S.vocab && !S.askedVocab) { S.askedVocab = true; send("need_vocab"); }
    },
  };
}

export default function (component) {
  const { data, setTriggerValue, parentElement } = component;
  let root = parentElement.querySelector(".qr-app");
  if (!root) {
    root = document.createElement("div");
    root.className = "qr-app";
    parentElement.appendChild(root);
    root.__qr = controller(root);
  }
  if (data) root.__qr.update(data, setTriggerValue);
}
