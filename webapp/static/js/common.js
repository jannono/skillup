// Shared helpers for every page: navigation, API calls, toasts, chips, charts.

// The product is for students: they see only "My skill plan". The project tools
// (data entry and evaluation for the FYP) are not linked from the student pages.
const NAV = [
  { group: "Students", items: [{ href: "/", label: "Home page", ico: "⌂" },
                               { href: "/plan", label: "My skill plan", ico: "◆" }] },
  { group: "Project tools", items: [
    { href: "/dashboard", label: "Dashboard", ico: "▦" },
    { href: "/graduates", label: "Graduate records", ico: "☰" },
    { href: "/jobs", label: "Job postings", ico: "✚" },
    { href: "/labelling", label: "Relevance labelling", ico: "✓" },
    { href: "/evaluation", label: "Model evaluation", ico: "◎" },
  ] },
];

const STUDENT_NAV = [
  { group: "Your career", items: [
    { href: "/", label: "Home" },
    { href: "/plan", label: "My skill plan" },
  ] },
];

const BRAND = '<img class="logo" src="/static/img/logo.png" alt="" width="38" height="38">SkillUp';
// Sign-in state for the student pages. AUTH.enabled is true once the server answers (email and
// password always work); AUTH.clientId is set only when Google sign-in is switched on too.
const AUTH = { enabled: false, user: null, clientId: null };
const authReady = document.body.dataset.mode !== "student" ? Promise.resolve(AUTH) : (async () => {
  try {
    const [cfg, me] = await Promise.all(["/api/auth/config", "/api/auth/me"].map(u => fetch(u).then(r => r.json())));
    AUTH.clientId = cfg.google_client_id;
    AUTH.enabled = true;
    AUTH.user = me.user;
  } catch { /* the pages still work without an account */ }
  return AUTH;
})();

function renderAuthBar() {
  const bar = document.getElementById("authbar");
  if (!bar || !AUTH.enabled) return;
  if (AUTH.user) {
    const first = AUTH.user.name.split(" ")[0];
    bar.innerHTML = (AUTH.user.picture
        ? `<img class="avatar" src="${esc(AUTH.user.picture)}" alt="" referrerpolicy="no-referrer">`
        : `<span class="avatar">${esc((first[0] || "?").toUpperCase())}</span>`)
      + `<span class="who">${esc(first)}</span><button type="button" class="topbtn" id="logout">Log out</button>`;
    document.getElementById("logout").onclick = async () => {
      await fetch("/api/auth/logout", { method: "POST" });
      location.href = "/";
    };
  } else {
    bar.innerHTML = '<a class="topbtn" href="/login?mode=login">Log in</a>'
      + '<a class="topbtn solid" href="/login?mode=signup">Sign up</a>';
  }
}

const PROXY_NOTE = "Global job postings used as a proxy for the Brunei labour market.";

function renderNav() {
  const path = location.pathname.replace(/\/$/, "") || "/";
  const here = path === "/login" ? "" : path;
  const sidebar = document.querySelector(".sidebar");
  const student = document.body.dataset.mode === "student";
  if (student) {   // student pages: navy top bar and a footer, no sidebar
    const top = document.createElement("header");
    top.className = "topbar";
    top.innerHTML = `<div class="topbar-inner"><a class="brand" href="/" style="text-decoration:none">${BRAND}</a>
      <nav class="topnav">${STUDENT_NAV.flatMap(g => g.items).map(i =>
        `<a href="${i.href}" class="${i.href === here ? "active" : ""}">${i.label}</a>`).join("")}</nav>
      <div class="authbar" id="authbar"></div></div>`;
    document.body.prepend(top);
    authReady.then(renderAuthBar);
    const foot = document.createElement("footer");
    foot.className = "site-footer";
    foot.textContent = `SkillUp · ${PROXY_NOTE}`;
    document.body.append(foot);
    return;
  }
  sidebar.innerHTML = `
    <div class="brand">${BRAND}<span class="tag-tools">tools</span></div>
    <nav class="nav">${NAV.map(g => `
      <div class="nav-group">${g.group}</div>
      ${g.items.map(i => `<a href="${i.href}" class="${i.href === here ? "active" : ""}">
        <span class="ico">${i.ico}</span>${i.label}</a>`).join("")}`).join("")}
    </nav>
    <p class="small muted" style="margin:24px 8px 0">${PROXY_NOTE}</p>`;
  const main = document.querySelector(".main");
  const btn = document.createElement("button");
  btn.className = "btn menu-btn";
  btn.textContent = "☰ Menu";
  btn.onclick = () => sidebar.classList.toggle("open");
  main.prepend(btn);
}

async function api(path, options = {}) {
  const opts = { ...options, headers: { "Content-Type": "application/json", ...(options.headers || {}) } };
  if (opts.body && typeof opts.body !== "string") opts.body = JSON.stringify(opts.body);
  const res = await fetch(path, opts);
  if (res.status === 204) return null;
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    let msg = data.detail || res.statusText;
    if (Array.isArray(msg)) msg = msg.map(d => `${d.loc.slice(-1)[0]}: ${d.msg}`).join("; ");
    toast(msg, true);
    throw new Error(msg);
  }
  return data;
}

function qs(params) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (Array.isArray(v)) v.forEach(x => p.append(k, x));
    else if (v !== undefined && v !== null && v !== "") p.append(k, v);
  }
  return p.toString();
}

function toast(message, error = false) {
  let box = document.getElementById("toast");
  if (!box) { box = document.createElement("div"); box.id = "toast"; document.body.append(box); }
  const t = document.createElement("div");
  t.className = "toast" + (error ? " error" : "");
  t.textContent = message;
  box.append(t);
  setTimeout(() => t.remove(), error ? 6000 : 3000);
}

const esc = s => String(s ?? "").replace(/[&<>"']/g, c =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = v => `${(v * 100).toFixed(1)}%`;
const fmtDate = s => s ? new Date(s).toLocaleString() : "";
const chips = (list, cls = "") => `<div class="chips">${(list || []).map(s =>
  `<span class="chip ${cls}">${esc(s)}</span>`).join("") || '<span class="muted small">None</span>'}</div>`;
const splitSkills = s => String(s || "").split(" | ").filter(Boolean);
const bandClass = label => (label || "").split(" ")[0].toLowerCase();
const scoreBar = v => `<div class="score"><div class="bar"><span style="width:${Math.min(v, 1) * 100}%"></span></div>
  <span class="num">${v.toFixed(3)}</span></div>`;

// Skill chip input with autocomplete from the vocabulary.
function chipInput(container, { suggestions = [], initial = [], onChange = () => {} } = {}) {
  const skills = [...initial];
  const listId = "skills-" + Math.random().toString(36).slice(2);
  container.classList.add("chip-input");
  container.innerHTML = `<input list="${listId}" placeholder="Type a skill and press Enter">
    <datalist id="${listId}">${suggestions.map(s => `<option value="${esc(s)}">`).join("")}</datalist>`;
  const input = container.querySelector("input");
  const render = () => {
    container.querySelectorAll(".chip").forEach(c => c.remove());
    skills.forEach((s, i) => {
      const c = document.createElement("span");
      c.className = "chip";
      c.innerHTML = `${esc(s)}<button type="button" aria-label="Remove ${esc(s)}">×</button>`;
      c.querySelector("button").onclick = () => { skills.splice(i, 1); render(); onChange(skills); };
      container.insertBefore(c, input);
    });
  };
  const add = raw => {
    raw.split(",").map(s => s.trim().toLowerCase()).filter(Boolean).forEach(s => {
      if (!skills.includes(s)) skills.push(s);
    });
    input.value = ""; render(); onChange(skills);
  };
  input.addEventListener("keydown", e => {
    if ((e.key === "Enter" || e.key === ",") && input.value.trim()) { e.preventDefault(); add(input.value); }
    if (e.key === "Backspace" && !input.value && skills.length) { skills.pop(); render(); onChange(skills); }
  });
  input.addEventListener("change", () => { if (suggestions.includes(input.value.trim().toLowerCase())) add(input.value); });
  render();
  return {
    get: () => { if (input.value.trim()) add(input.value); return [...skills]; },
    set: list => { skills.splice(0, skills.length, ...list); render(); },
    // fill in autocomplete suggestions after the box is already on screen
    setSuggestions: list => {
      suggestions.splice(0, suggestions.length, ...list);
      container.querySelector("datalist").innerHTML = list.map(s => `<option value="${esc(s)}">`).join("");
    },
  };
}

// Chart.js helpers --------------------------------------------------------------
const PALETTE = ["#3f55a8", "#c98be0", "#2f7d6d", "#d98a3d", "#759bda", "#8764a2", "#c0506e", "#6b8f2a"];
const charts = {};
function chart(id, config) {
  if (charts[id]) charts[id].destroy();
  const css = getComputedStyle(document.documentElement);
  Chart.defaults.color = css.getPropertyValue("--muted").trim();
  Chart.defaults.borderColor = css.getPropertyValue("--border").trim();
  Chart.defaults.font.family = css.fontFamily;
  charts[id] = new Chart(document.getElementById(id), {
    ...config,
    options: { responsive: true, maintainAspectRatio: false, ...config.options },
  });
  return charts[id];
}
function hbar(id, labels, values, { label = "", color = PALETTE[0], format = v => v } = {}) {
  return chart(id, {
    type: "bar",
    data: { labels, datasets: [{ label, data: values, backgroundColor: color, borderRadius: 4 }] },
    options: {
      indexAxis: "y",
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: c => format(c.raw) } } },
      scales: { x: { ticks: { callback: v => format(v) } }, y: { ticks: { autoSkip: false } } },
    },
  });
}

document.addEventListener("DOMContentLoaded", renderNav);
