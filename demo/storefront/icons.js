// Original product-type illustrations for the storefront (64x64, flat). One per product type in the simulated
// catalogue; productArt() falls back to a neutral labelled placeholder, never to another product's picture.

const _fs = (label, base, width) => Math.min(base, (width / Math.max(label.length, 1)) * 1.75).toFixed(1);
const _svg = (body) => `<svg viewBox="0 0 64 64" aria-hidden="true">${body}</svg>`;
// a labelled pack with a window showing its contents
const _pouch = (bag, contents, label) => _svg(`
  <path d="M16 12h32l3 6v34a4 4 0 0 1-4 4H17a4 4 0 0 1-4-4V18z" fill="${bag}"/>
  <path d="M16 12h32l3 6H13z" fill="#000" opacity=".15"/>
  <rect x="20" y="24" width="24" height="18" rx="5" fill="#fff" opacity=".92"/>${contents}
  <text x="32" y="51" text-anchor="middle" font-size="${_fs(label, 6.5, 30)}" font-weight="800" fill="#fff" font-family="sans-serif">${label}</text>`);
const _grains = (c, r = 1.6) => [[25, 29], [30, 28], [35, 30], [40, 28], [27, 34], [32, 35], [37, 34], [24, 38], [30, 39], [36, 39], [41, 37]]
  .map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`).join("");
const _bottle = (body, cap, label, liquid) => _svg(`
  <rect x="27" y="5" width="10" height="6" rx="1.5" fill="${cap}"/><path d="M27 11h10v6c5 3 8 7 8 12v24a4 4 0 0 1-4 4H23a4 4 0 0 1-4-4V29c0-5 3-9 8-12z" fill="${body}"/>
  ${liquid ? `<path d="M19 36h26v17a4 4 0 0 1-4 4H23a4 4 0 0 1-4-4z" fill="${liquid}"/>` : ""}
  <rect x="22" y="30" width="20" height="12" rx="2" fill="#fff" opacity=".9"/>
  <text x="32" y="38.5" text-anchor="middle" font-size="${_fs(label, 6, 18)}" font-weight="800" fill="#33415c" font-family="sans-serif">${label}</text>`);
const _box = (c, label, art = "") => _svg(`
  <path d="M14 16l6-6h24l6 6v38a2 2 0 0 1-2 2H16a2 2 0 0 1-2-2z" fill="${c}"/><path d="M14 16h36" stroke="#000" stroke-opacity=".18" stroke-width="2"/>
  ${art}<rect x="18" y="44" width="28" height="8" rx="2" fill="#fff" opacity=".92"/>
  <text x="32" y="50" text-anchor="middle" font-size="${_fs(label, 6, 26)}" font-weight="800" fill="#33415c" font-family="sans-serif">${label}</text>`);
const _tube = (c, cap, label) => _svg(`
  <path d="M12 26l34-10 6 4-34 26-6-2z" fill="${c}"/><path d="M46 16l8-2 2 6-4 0z" fill="${cap}"/>
  <path d="M18 31l24-8" stroke="#fff" stroke-width="5" stroke-linecap="round" opacity=".9"/>
  <text x="30" y="30" text-anchor="middle" font-size="5" font-weight="800" fill="${c}" font-family="sans-serif" transform="rotate(-17 30 30)">${label}</text>`);

const TYPE_ART = {
  // fruits & vegetables
  apple: _svg('<path d="M32 20c-9-6-21 0-19 15 2 13 10 21 19 19 9 2 17-6 19-19 2-15-10-21-19-15z" fill="#d83a34"/><path d="M32 20c0-6 3-9 8-11-1 6-4 9-8 11z" fill="#4c9a2a"/><path d="M32 22c-1-4 0-8 1-11" stroke="#6b4423" stroke-width="2.5" fill="none" stroke-linecap="round"/><ellipse cx="22" cy="31" rx="3" ry="5" fill="#fff" opacity=".35"/>'),
  banana: _svg('<path d="M12 22c4 20 22 30 40 22 2-1 1-4-1-4-15 4-29-4-34-20-1-3-5-2-5 2z" fill="#f2c230"/><path d="M14 22c6 16 20 23 35 19" stroke="#c99a1b" stroke-width="2" fill="none"/><path d="M10 19l4 4 3-3-3-4z" fill="#6b4423"/>'),
  coriander: _svg('<path d="M32 58V30M32 40l-9-10M32 36l9-10M32 48l-12-6M32 46l11-7" stroke="#3f7f2b" stroke-width="2.5" fill="none" stroke-linecap="round"/><g fill="#5aa83a"><circle cx="20" cy="26" r="6"/><circle cx="44" cy="22" r="6"/><circle cx="32" cy="22" r="7"/><circle cx="17" cy="40" r="5"/><circle cx="46" cy="37" r="5"/></g><g fill="#3f7f2b" opacity=".5"><circle cx="32" cy="22" r="2"/><circle cx="20" cy="26" r="1.6"/><circle cx="44" cy="22" r="1.6"/></g>'),
  garlic: _svg('<path d="M32 12c-4 6-5 9-8 12-8 4-12 10-12 18 0 9 9 14 20 14s20-5 20-14c0-8-4-14-12-18-3-3-4-6-8-12z" fill="#f3eee4" stroke="#cfc4ae" stroke-width="2"/><path d="M32 26v28M24 30c-3 7-3 16 0 22M40 30c3 7 3 16 0 22" stroke="#d8cdb6" stroke-width="2" fill="none"/><path d="M29 10h6" stroke="#b9ad93" stroke-width="3" stroke-linecap="round"/>'),
  ginger: _svg('<path d="M10 38c0-6 6-8 10-6 2-6 8-9 13-6 4-6 12-6 15 0 6 0 9 6 6 11 2 6-3 11-9 9-4 5-11 5-15 1-6 3-12 1-14-3-5 1-7-2-6-6z" fill="#d9a35c"/><path d="M20 36c4 2 8 2 13-1M38 30c2 4 6 5 10 4" stroke="#b07a3a" stroke-width="2" fill="none" stroke-linecap="round"/>'),
  green_chilli: _svg('<path d="M14 46c10-2 22-10 30-24 2-4 7-3 7 1-4 18-20 30-37 28-3 0-3-4 0-5z" fill="#3e9b2f"/><path d="M44 22c1-5 4-8 8-9" stroke="#2e6f22" stroke-width="3" fill="none" stroke-linecap="round"/><path d="M20 44c9-3 18-10 24-19" stroke="#7cc26b" stroke-width="2" fill="none" stroke-linecap="round" opacity=".7"/>'),
  lemon: _svg('<ellipse cx="32" cy="34" rx="20" ry="15" fill="#f5d63d"/><path d="M12 34l-4-2 4-2M52 34l4-2-4-2" fill="#e6c21f"/><path d="M13 34l-5-1M51 34l5-1" stroke="#e6c21f" stroke-width="4" stroke-linecap="round"/><ellipse cx="25" cy="29" rx="6" ry="3" fill="#fff" opacity=".4"/><path d="M38 20c4-6 9-7 12-6-2 4-6 7-12 6z" fill="#4c9a2a"/>'),
  mango: _svg('<path d="M20 18c12-6 30 4 30 20 0 12-9 18-19 18-12 0-19-8-17-18 1-6 5-7 6-10 1-4-4-7 0-10z" fill="#f4a72b"/><path d="M26 56c-8-3-12-10-11-18 6 8 14 12 26 12-4 4-9 6-15 6z" fill="#e66e2a" opacity=".75"/><path d="M22 18c-2-4 0-8 4-10" stroke="#6b4423" stroke-width="2.5" fill="none"/><path d="M26 10c6-2 11 0 14 4-6 2-11 0-14-4z" fill="#4c9a2a"/>'),
  onion: _svg('<path d="M32 10c1 6 3 9 8 13 8 5 12 11 12 18 0 10-9 15-20 15s-20-5-20-15c0-7 4-13 12-18 5-4 7-7 8-13z" fill="#a8445e"/><path d="M32 22c-6 8-7 20-3 32M32 22c6 8 7 20 3 32M24 28c-6 7-6 18 0 26M40 28c6 7 6 18 0 26" stroke="#d27b92" stroke-width="1.8" fill="none"/><path d="M26 56h12" stroke="#7a2e42" stroke-width="3" stroke-linecap="round"/>'),
  potato: _svg('<path d="M12 36c-1-12 10-20 22-19 11 1 19 7 18 17-1 12-11 20-23 19-11-1-16-8-17-17z" fill="#c89a5b"/><g fill="#a37741"><circle cx="24" cy="30" r="1.8"/><circle cx="38" cy="27" r="1.6"/><circle cx="43" cy="39" r="1.8"/><circle cx="29" cy="44" r="1.6"/><circle cx="20" cy="40" r="1.4"/></g><ellipse cx="24" cy="25" rx="5" ry="2.5" fill="#fff" opacity=".25"/>'),
  tomato: _svg('<circle cx="32" cy="36" r="19" fill="#e0412f"/><path d="M32 20l-4-5 4 2 4-2-4 5 8-1-7 4 6 4-7-2-1 5-1-5-7 2 6-4-7-4z" fill="#3f8f2e"/><ellipse cx="23" cy="31" rx="4" ry="6" fill="#fff" opacity=".3"/>'),
  // dairy
  milk: _svg('<path d="M22 8h20v8l6 10v30a2 2 0 0 1-2 2H18a2 2 0 0 1-2-2V26l6-10z" fill="#fff" stroke="#3a6fb5" stroke-width="3" stroke-linejoin="round"/><path d="M16 34h32v14H16z" fill="#3a6fb5"/><path d="M22 16h20" stroke="#3a6fb5" stroke-width="3"/><text x="32" y="44" text-anchor="middle" font-size="7" font-weight="800" fill="#fff" font-family="sans-serif">MILK</text>'),
  butter: _svg('<path d="M10 34l14-10h30v14l-14 10H10z" fill="#e9c547"/><path d="M10 34h30v14H10z" fill="#f6dc6f"/><path d="M40 34l14-10v14l-14 10z" fill="#d8b33a"/><path d="M10 34l14-10h30L40 34z" fill="#fbe9a0"/><rect x="16" y="38" width="18" height="6" rx="1" fill="#fff" opacity=".85"/>'),
  cheese: _svg('<path d="M8 40l40-20 8 6v18H8z" fill="#f3c33f"/><path d="M8 40l40-20 8 6L16 44z" fill="#f9dc72"/><g fill="#e0a92a"><circle cx="22" cy="50" r="3"/><circle cx="40" cy="48" r="2.5"/><circle cx="48" cy="38" r="2"/><circle cx="30" cy="40" r="2"/></g><rect x="8" y="44" width="48" height="10" fill="#f3c33f"/><g fill="#e0a92a"><circle cx="20" cy="49" r="2.5"/><circle cx="36" cy="50" r="2"/><circle cx="48" cy="48" r="2.5"/></g>'),
  curd: _svg('<path d="M12 26h40l-5 26a4 4 0 0 1-4 3H21a4 4 0 0 1-4-3z" fill="#3a6fb5"/><ellipse cx="32" cy="26" rx="20" ry="5" fill="#f7f4ec" stroke="#3a6fb5" stroke-width="2"/><path d="M24 24c3-4 8-5 12-2" stroke="#e4dfd2" stroke-width="2" fill="none"/><rect x="20" y="34" width="24" height="9" rx="2" fill="#fff"/><text x="32" y="40.5" text-anchor="middle" font-size="6" font-weight="800" fill="#3a6fb5" font-family="sans-serif">CURD</text>'),
  ghee: _svg('<rect x="16" y="14" width="32" height="8" rx="2" fill="#c98f1c"/><path d="M14 22h36v28a6 6 0 0 1-6 6H20a6 6 0 0 1-6-6z" fill="#f2c04a"/><path d="M14 22h36v8H14z" fill="#fff" opacity=".25"/><rect x="20" y="34" width="24" height="10" rx="2" fill="#fff" opacity=".92"/><text x="32" y="41.5" text-anchor="middle" font-size="6.5" font-weight="800" fill="#a8741a" font-family="sans-serif">GHEE</text>'),
  paneer: _svg('<path d="M12 28l10-8h30v20l-10 8H12z" fill="#ece6d6"/><path d="M12 28h30v20H12z" fill="#fbf8ef" stroke="#d9d0bb" stroke-width="1.5"/><path d="M42 28l10-8v20l-10 8z" fill="#ddd4bf"/><path d="M12 28l10-8h30L42 28z" fill="#fffdf6" stroke="#d9d0bb" stroke-width="1.5"/><path d="M22 34h12M18 40h18" stroke="#e3dbc8" stroke-width="2"/>'),
  // bakery
  bread: _svg('<path d="M14 30c-4 0-6-4-6-8 0-6 8-10 24-10s24 4 24 10c0 4-2 8-6 8v22a2 2 0 0 1-2 2H16a2 2 0 0 1-2-2z" fill="#d99a4e"/><path d="M18 30c-3 0-4-3-4-6 0-4 6-7 18-7s18 3 18 7c0 3-1 6-4 6v20H18z" fill="#f6e2bc"/>'),
  cake: _svg('<path d="M12 34h40v18a2 2 0 0 1-2 2H14a2 2 0 0 1-2-2z" fill="#f3d6a6"/><path d="M12 34h40v6H12z" fill="#e87d9c"/><path d="M12 34c0-4 4-6 8-6h24c4 0 8 2 8 6" fill="#f7a8c1"/><path d="M12 40c4 3 8 3 10 0 3 3 7 3 10 0 3 3 7 3 10 0 3 3 7 3 10 0" stroke="#e87d9c" stroke-width="3" fill="none"/><rect x="30" y="16" width="4" height="12" fill="#6da7e0"/><path d="M32 9c3 3 3 6 0 7-3-1-3-4 0-7z" fill="#f2b33d"/>'),
  pav: _svg('<g fill="#d99a4e"><rect x="8" y="22" width="16" height="16" rx="7"/><rect x="24" y="22" width="16" height="16" rx="7"/><rect x="40" y="22" width="16" height="16" rx="7"/><rect x="8" y="36" width="16" height="16" rx="7"/><rect x="24" y="36" width="16" height="16" rx="7"/><rect x="40" y="36" width="16" height="16" rx="7"/></g><g fill="#eab572" opacity=".8"><ellipse cx="16" cy="27" rx="4" ry="2"/><ellipse cx="32" cy="27" rx="4" ry="2"/><ellipse cx="48" cy="27" rx="4" ry="2"/></g>'),
  rusk: _svg('<g transform="rotate(-12 32 32)"><rect x="10" y="20" width="40" height="12" rx="4" fill="#c98a45"/><rect x="12" y="22" width="36" height="8" rx="3" fill="#e9b877"/><rect x="14" y="36" width="40" height="12" rx="4" fill="#c98a45"/><rect x="16" y="38" width="36" height="8" rx="3" fill="#e9b877"/></g><g fill="#b57635"><circle cx="22" cy="25" r="1"/><circle cx="34" cy="23" r="1"/><circle cx="30" cy="41" r="1"/><circle cx="42" cy="39" r="1"/></g>'),
  // beverages
  coffee: _svg('<path d="M14 24h32v20a10 10 0 0 1-10 10h-12a10 10 0 0 1-10-10z" fill="#fff" stroke="#6b4423" stroke-width="3"/><path d="M46 28h4a6 6 0 0 1 0 12h-4" stroke="#6b4423" stroke-width="3" fill="none"/><ellipse cx="30" cy="26" rx="14" ry="3" fill="#6b4423"/><path d="M24 16c0-4 4-4 4-8M32 16c0-4 4-4 4-8" stroke="#a37741" stroke-width="2.5" fill="none" stroke-linecap="round"/>'),
  tea: _svg('<path d="M12 28h34v16a10 10 0 0 1-10 10H22a10 10 0 0 1-10-10z" fill="#e7f1e0" stroke="#3f7f5b" stroke-width="3"/><path d="M46 32h4a5 5 0 0 1 0 10h-4" stroke="#3f7f5b" stroke-width="3" fill="none"/><ellipse cx="29" cy="30" rx="15" ry="3" fill="#b5712a"/><path d="M36 28V12" stroke="#cfc4ae" stroke-width="1.5"/><rect x="31" y="8" width="10" height="7" rx="1" fill="#3f7f5b"/>'),
  water: _svg('<rect x="27" y="4" width="10" height="5" rx="1.5" fill="#2f7bbf"/><path d="M26 9h12l2 6c4 2 6 6 6 10v28a3 3 0 0 1-3 3H21a3 3 0 0 1-3-3V25c0-4 2-8 6-10z" fill="#d9ecfa" stroke="#8fc0e6" stroke-width="2"/><path d="M18 32h28M18 44h28" stroke="#8fc0e6" stroke-width="2"/><path d="M32 34c3 4 4 6 4 7a4 4 0 0 1-8 0c0-1 1-3 4-7z" fill="#2f7bbf"/>'),
  juice: _box("#f39a2b", "JUICE", '<circle cx="32" cy="29" r="9" fill="#fff" opacity=".9"/><circle cx="32" cy="29" r="6" fill="#f7b84a"/><path d="M32 23v12M26 29h12M28 25l8 8M36 25l-8 8" stroke="#fff" stroke-width="1"/><path d="M40 10v-6h6" stroke="#fff" stroke-width="2.5" fill="none"/>'),
  soft_drink: _bottle("#2b8a6e", "#c8443b", "SODA", "#1f6b55"),
  energy_drink: _svg('<rect x="20" y="10" width="24" height="46" rx="5" fill="#2c3e8f"/><rect x="22" y="8" width="20" height="5" rx="2" fill="#aab4c6"/><path d="M34 20l-8 14h6l-3 12 9-16h-6l3-10z" fill="#f2c230"/>'),
  // staples
  atta: _pouch("#c98f3c", _grains("#e4c58a", 2.2), "ATTA"),
  besan: _pouch("#d9a520", _grains("#f2d36b", 2.2), "BESAN"),
  cooking_oil: _bottle("#e8c23a", "#c98f1c", "OIL", "#f5d547"),
  cumin: _pouch("#7a5a2e", `<g stroke="#8a6a3c" stroke-width="2.4" stroke-linecap="round">${[[24, 28], [31, 27], [38, 29], [26, 34], [33, 35], [40, 33], [28, 39], [36, 39]].map(([x, y]) => `<path d="M${x} ${y}l3 1.5"/>`).join("")}</g>`, "JEERA"),
  moong_dal: _pouch("#4f9a3a", _grains("#e8c94a", 1.9), "MOONG"),
  rice: _pouch("#3a6fb5", `<g fill="#f4f1e8" stroke="#d8d2c0" stroke-width=".6">${[[25, 29], [31, 28], [37, 30], [27, 34], [34, 35], [40, 34], [24, 38], [31, 39], [38, 39]].map(([x, y]) => `<ellipse cx="${x}" cy="${y}" rx="2.6" ry="1.2" transform="rotate(25 ${x} ${y})"/>`).join("")}</g>`, "RICE"),
  salt: _box("#2f7bbf", "SALT", '<path d="M24 22h16l-2 16H26z" fill="#fff" opacity=".9"/><g fill="#2f7bbf"><circle cx="29" cy="20" r="1"/><circle cx="32" cy="18" r="1"/><circle cx="35" cy="20" r="1"/></g>'),
  sugar: _pouch("#7d8fa8", `<g fill="#fff" stroke="#cfd6e0" stroke-width=".8">${[[24, 28], [30, 28], [36, 29], [27, 34], [33, 34], [39, 34], [24, 38], [30, 39], [36, 39]].map(([x, y]) => `<rect x="${x}" y="${y - 2}" width="4" height="4" rx=".6"/>`).join("")}</g>`, "SUGAR"),
  toor_dal: _pouch("#b5542a", _grains("#efb43a", 1.9), "TOOR"),
  turmeric: _pouch("#d9a520", '<path d="M22 40c6-12 14-14 20-12-2 8-10 14-20 12z" fill="#f0b81f"/><path d="M24 38c4-6 9-8 14-8" stroke="#c98f1c" stroke-width="1.5" fill="none"/>', "HALDI"),
  // snacks
  biscuits: _svg('<g transform="rotate(-10 32 32)"><rect x="10" y="20" width="44" height="24" rx="4" fill="#d99a4e"/><rect x="13" y="23" width="38" height="18" rx="3" fill="#f0c98a"/><g fill="#c98a45"><circle cx="20" cy="29" r="1.5"/><circle cx="28" cy="29" r="1.5"/><circle cx="36" cy="29" r="1.5"/><circle cx="44" cy="29" r="1.5"/><circle cx="20" cy="35" r="1.5"/><circle cx="28" cy="35" r="1.5"/><circle cx="36" cy="35" r="1.5"/><circle cx="44" cy="35" r="1.5"/></g></g>'),
  chips: _svg('<path d="M18 10h28l-2 6 2 6-2 6 2 6-2 6 2 6-2 6 2 6H18l2-6-2-6 2-6-2-6 2-6-2-6 2-6z" fill="#e85b3a"/><circle cx="32" cy="34" r="9" fill="#f6cf5c"/><path d="M27 33c3-2 7-2 10 1" stroke="#d9a520" stroke-width="1.5" fill="none"/>'),
  dry_fruits: _svg('<path d="M10 36h44a22 14 0 0 1-44 0z" fill="#8a5a2e"/><path d="M10 36h44" stroke="#6b4423" stroke-width="2"/><g><ellipse cx="22" cy="32" rx="5" ry="3" fill="#e9c58a" transform="rotate(-20 22 32)"/><ellipse cx="32" cy="30" rx="4" ry="6" fill="#c98a45"/><path d="M38 33c2-6 10-6 11 0-3 2-8 2-11 0z" fill="#d9b06b"/><circle cx="28" cy="35" r="3" fill="#6b3a1e"/><ellipse cx="44" cy="35" rx="4" ry="2.5" fill="#e9c58a"/></g>'),
  namkeen: _svg('<path d="M18 10h28l-2 6 2 6-2 6 2 6-2 6 2 6-2 6 2 6H18l2-6-2-6 2-6-2-6 2-6-2-6 2-6z" fill="#f2b33d"/><rect x="22" y="26" width="20" height="16" rx="3" fill="#fff" opacity=".92"/><g stroke="#d97a2a" stroke-width="2" stroke-linecap="round"><path d="M25 30l5 2M31 36l5-2M27 38l3-4M35 30l3 3"/></g>'),
  popcorn: _svg('<path d="M16 30h32l-5 26H21z" fill="#fff"/><path d="M19 30l3 26h5l-2-26zM33 30l-1 26h5l3-26z" fill="#d83a34"/><g fill="#fbeec6" stroke="#ecd38e" stroke-width="1"><circle cx="20" cy="26" r="6"/><circle cx="30" cy="22" r="7"/><circle cx="41" cy="24" r="6"/><circle cx="25" cy="16" r="5"/><circle cx="37" cy="14" r="5"/></g>'),
  // sweets & chocolates
  chocolate: _svg('<rect x="14" y="10" width="36" height="44" rx="3" fill="#6b3a1e"/><path d="M14 22h36M14 34h36M26 10v44M38 10v44" stroke="#4e2914" stroke-width="2"/><path d="M14 40l36-12v24a2 2 0 0 1-2 2H16a2 2 0 0 1-2-2z" fill="#c8443b"/>'),
  ice_cream: _svg('<path d="M22 32l10 26 10-26z" fill="#e0a95e"/><path d="M24 34l14 8M26 40l10 6M38 34l-12 10" stroke="#c98a45" stroke-width="1.5"/><circle cx="25" cy="26" r="8" fill="#f7a8c1"/><circle cx="39" cy="26" r="8" fill="#f3e3c3"/><circle cx="32" cy="17" r="8" fill="#8a5a2e"/>'),
  indian_sweets: _svg('<ellipse cx="32" cy="46" rx="24" ry="8" fill="#c9cfd8"/><ellipse cx="32" cy="44" rx="22" ry="6" fill="#e6e9ee"/><g><circle cx="23" cy="36" r="8" fill="#f2a33a"/><circle cx="41" cy="36" r="8" fill="#f2a33a"/><circle cx="32" cy="28" r="8" fill="#f5b452"/></g><g fill="#d97a2a" opacity=".7"><circle cx="21" cy="34" r="1"/><circle cx="25" cy="38" r="1"/><circle cx="40" cy="34" r="1"/><circle cx="43" cy="38" r="1"/><circle cx="31" cy="26" r="1"/><circle cx="34" cy="30" r="1"/></g>'),
  // instant food
  cornflakes: _box("#f2b33d", "FLAKES", '<path d="M18 26h28l-4 12H22z" fill="#fff" opacity=".92"/><g fill="#e0a12a"><path d="M24 30l4-2 2 3-4 2z"/><path d="M31 28l5 1-1 4-4-1z"/><path d="M37 31l3-1 1 3-3 1z"/></g>'),
  ketchup: _bottle("#d83a34", "#2f2f2f", "KETCHUP"),
  noodles: _svg('<path d="M12 24h40l-5 30a3 3 0 0 1-3 2H20a3 3 0 0 1-3-2z" fill="#e85b3a"/><path d="M10 20h44v6H10z" fill="#f4a988"/><path d="M18 34c4-4 6 4 10 0s6 4 10 0 6 4 10 0M18 42c4-4 6 4 10 0s6 4 10 0 6 4 10 0" stroke="#f6cf5c" stroke-width="2.5" fill="none" stroke-linecap="round"/><path d="M38 6l-6 22M44 8l-8 20" stroke="#8a5a2e" stroke-width="2" stroke-linecap="round"/>'),
  oats: _box("#8a6a3c", "OATS", '<ellipse cx="32" cy="30" rx="12" ry="7" fill="#fff" opacity=".9"/><g fill="#d9c08a"><ellipse cx="27" cy="29" rx="2.5" ry="1.5"/><ellipse cx="33" cy="31" rx="2.5" ry="1.5"/><ellipse cx="38" cy="28" rx="2.5" ry="1.5"/><ellipse cx="30" cy="26" rx="2" ry="1.2"/></g>'),
  pasta: _svg('<g fill="#f2c45a" stroke="#d9a520" stroke-width="1.2"><path d="M10 24l12-4 4 10-12 4z"/><path d="M30 14l10-2 2 10-10 2z"/><path d="M42 30l10 2-2 10-10-2z"/><path d="M18 40l10 2-2 10-10-2z"/><path d="M32 34l8 4-4 8-8-4z"/></g><g stroke="#d9a520" stroke-width="1"><path d="M13 26l10-3M15 30l10-3M33 15l6 7M41 33l6 6M21 43l5 7"/></g>'),
  // meat & eggs
  chicken: _svg('<path d="M30 16c10-6 22 2 20 14-2 10-12 14-20 12l-8 8c1 3-1 6-4 5-1 2-5 2-5-1-3 0-4-4-1-5 0-3 3-4 5-3l8-8c-3-8-2-17 5-22z" fill="#e8a25c"/><path d="M15 49l-4 5M13 47l-5 2" stroke="#e9dcc6" stroke-width="4.5" stroke-linecap="round"/><circle cx="10" cy="55" r="3" fill="#e9dcc6"/><circle cx="7" cy="50" r="3" fill="#e9dcc6"/><ellipse cx="36" cy="24" rx="5" ry="3" fill="#fff" opacity=".3"/>'),
  eggs: _svg('<ellipse cx="22" cy="38" rx="11" ry="14" fill="#f6eee0" stroke="#e2d6bf" stroke-width="2"/><ellipse cx="42" cy="36" rx="11" ry="14" fill="#f3dcc0" stroke="#e0c4a0" stroke-width="2"/><ellipse cx="18" cy="32" rx="3" ry="5" fill="#fff" opacity=".7"/><ellipse cx="38" cy="30" rx="3" ry="5" fill="#fff" opacity=".5"/>'),
  fish: _svg('<path d="M8 32c8-10 20-14 30-10 4 1 8 4 10 8l8-6v16l-8-6c-2 4-6 7-10 8-10 4-22 0-30-10z" fill="#5d8fb5"/><path d="M8 32c8-10 20-14 30-10 4 1 8 4 10 8" fill="#8ab4d4" opacity=".7"/><circle cx="18" cy="30" r="2" fill="#15221c"/><path d="M26 26c2 4 2 8 0 12" stroke="#3f6f94" stroke-width="2" fill="none"/>'),
  mutton: _svg('<path d="M14 26c4-10 20-14 30-8 10 6 12 18 4 26-8 8-24 8-32 0-4-4-4-12-2-18z" fill="#c8443b"/><path d="M18 28c4-6 16-9 24-5 7 4 8 12 3 17-6 6-17 6-23 1-4-3-6-9-4-13z" fill="#e27a6e"/><ellipse cx="34" cy="34" rx="6" ry="5" fill="#f6e7d4"/><circle cx="34" cy="34" r="2.5" fill="#e6d2b8"/>'),
  // personal care
  hair_oil: _bottle("#2f8a6e", "#1f5f4a", "HAIR OIL", "#e8c23a"),
  sanitary_pads: _box("#8f5ab5", "PADS", '<path d="M22 22c4-4 16-4 20 0 2 3 2 9 0 12-4 4-16 4-20 0-2-3-2-9 0-12z" fill="#fff" opacity=".9"/><path d="M26 28h12" stroke="#c9a8de" stroke-width="2"/>'),
  shampoo: _bottle("#4d3a85", "#2d2257", "SHAMPOO"),
  soap: _svg('<rect x="10" y="22" width="44" height="26" rx="12" fill="#f2a6c3"/><rect x="14" y="26" width="36" height="18" rx="9" fill="#f8c7d9"/><g fill="#fff" opacity=".8"><circle cx="46" cy="16" r="4"/><circle cx="52" cy="22" r="2.5"/><circle cx="40" cy="12" r="2"/></g>'),
  toothpaste: _tube("#2f7bbf", "#fff", "PASTE"),
  // household
  detergent: _box("#2f7bbf", "DETERGENT", '<circle cx="32" cy="29" r="9" fill="#fff" opacity=".9"/><path d="M26 30c2-4 8-6 12-2" stroke="#2f7bbf" stroke-width="2" fill="none"/><g fill="#8fc0e6"><circle cx="28" cy="25" r="2"/><circle cx="36" cy="33" r="2"/></g>'),
  dishwash: _bottle("#5aa83a", "#2e6f22", "DISHWASH", "#9fd47e"),
  floor_cleaner: _bottle("#8f5ab5", "#5d3a7a", "FLOOR", "#c9a8de"),
  garbage_bags: _svg('<path d="M14 26c0-6 8-8 18-8s18 2 18 8v24a6 6 0 0 1-6 6H20a6 6 0 0 1-6-6z" fill="#33415c"/><path d="M24 18c0-6 4-10 8-10s8 4 8 10" stroke="#33415c" stroke-width="4" fill="none"/><path d="M20 30v20M28 30v20M36 30v20M44 30v20" stroke="#4a5a78" stroke-width="2"/>'),
  tissues: _svg('<path d="M12 30h40v22a2 2 0 0 1-2 2H14a2 2 0 0 1-2-2z" fill="#6da7e0"/><path d="M12 30h40v6H12z" fill="#8fc0e6"/><path d="M24 30c0-10 4-16 8-18 4 2 8 8 8 18" fill="#fff" stroke="#d8e3ee" stroke-width="1.5"/>'),
  // baby care
  baby_wipes: _svg('<rect x="10" y="22" width="44" height="28" rx="8" fill="#9fd4e8"/><rect x="22" y="18" width="20" height="10" rx="4" fill="#5fb3d1"/><path d="M26 22c2-6 10-6 12 0" fill="#fff" stroke="#d8e3ee" stroke-width="1"/><rect x="16" y="34" width="32" height="10" rx="3" fill="#fff" opacity=".92"/><text x="32" y="41" text-anchor="middle" font-size="6" font-weight="800" fill="#2f7bbf" font-family="sans-serif">WIPES</text>'),
  diapers: _svg('<path d="M8 20h48v10c-6 2-12 8-14 18H22C20 38 14 32 8 30z" fill="#fff" stroke="#9fd4e8" stroke-width="3" stroke-linejoin="round"/><path d="M8 20h48v6H8z" fill="#9fd4e8"/><path d="M22 48h20" stroke="#9fd4e8" stroke-width="3"/><circle cx="20" cy="34" r="2" fill="#f2a6c3"/><circle cx="44" cy="34" r="2" fill="#f2a6c3"/>'),
};

// A neutral placeholder: a plain tile with the product type's name, used for any type without its own drawing.
function placeholderArt(label) {
  const t = String(label || "Product").replace(/[&<>"']/g, "").slice(0, 14);
  return _svg(`<rect x="12" y="14" width="40" height="36" rx="8" fill="none" stroke="#8a9890" stroke-width="2" stroke-dasharray="4 3"/>
    <text x="32" y="35" text-anchor="middle" font-size="7" font-weight="700" fill="#5c6b63" font-family="sans-serif">${t}</text>`);
}

function productArt(p) {
  return TYPE_ART[p.type_key] || placeholderArt(p.type);
}
