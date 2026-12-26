"use strict";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const params = new URLSearchParams(location.hash.slice(1));

let state = null; // what /api/state said last
let line = { frames: [], fate: {} }; // sampled frames and what each policy did with them
let policy = params.get("policy");
let result = null; // the last search, for every policy
let answers = {}; // policy -> answer to the last question
let asked = 0; // counts questions, so that a late reply to an old one is ignored
let chosen = null; // index of the frame shown
let cursor = -1; // position in line.frames under the pointer or the arrow keys
let video = null;

/** An element with properties and children. Text is always set as text, never as HTML. */
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function svg(tag, attrs) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

const number = (n) => n.toLocaleString("en-US");

function clock(t) {
  const s = Math.floor(t + 1e-6);
  const two = (n) => String(n).padStart(2, "0");
  const h = Math.floor(s / 3600);
  const m = Math.floor(s / 60) % 60;
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
}

async function call(path, body) {
  const options = body && {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  let reply;
  try {
    reply = await fetch(path, options);
  } catch {
    throw new Error("svu does not answer. Is it still running?");
  }
  const value = await reply.json();
  if (!reply.ok) throw new Error(value.error);
  return value;
}

function complain(text) {
  $("alert").textContent = text;
  $("alert").hidden = !text;
}

function remember() {
  const p = new URLSearchParams({ policy });
  if (result) p.set("q", result.question);
  if (chosen !== null) p.set("frame", chosen);
  history.replaceState(null, "", `#${p}`);
}

// -- the top line --------------------------------------------------------------------------

function drawState() {
  const s = state;
  const doing = { starting: "starting", running: "reading", finished: "finished", failed: "stopped" };
  const kind = { live: "live stream", file: "video file", recorded: "recorded run" }[s.kind];
  $("source").textContent = `${s.name}, ${kind}, ${doing[s.status]} at ${clock(s.now)}`;
  $("model").textContent = s.model.connected
    ? `Answering model: ${s.model.name}`
    : s.model.connected === null
      ? "Looking for an answering model"
      : "No answering model connected: search only";
  $("note").textContent = s.note;
  $("note").hidden = !s.note;
  if (s.error) complain(s.error);

  const p = s.policies.find((x) => x.name === policy);
  const kib = (b) => number(Math.round(b / 1024));
  const budget = (label, used, limit, show, unit) => {
    const dd = el("dd", {}, limit ? `${show(used)} of ${show(limit)}${unit}` : `${show(used)}${unit}, no limit`);
    if (limit) dd.append(el("meter", { min: 0, max: limit, value: used, ariaLabel: label }));
    return [label, dd];
  };
  const live = s.kind === "live";
  const facts = [
    budget("Frames in memory", p.items, s.max_items, number, ""),
    budget("Memory", p.bytes, s.max_bytes, kib, " KiB"),
    ["Sampled", el("dd", {}, number(s.sampled))],
    ["Dropped", el("dd", {}, live ? number(s.dropped) : "0, a file waits")],
    ["Reconnects", el("dd", {}, live ? `${s.reconnects}, ${s.outage_s} s away` : "not a live stream")],
  ];
  $("stats").replaceChildren(...facts.map(([k, dd]) => el("div", {}, el("dt", {}, k), dd)));
}

// -- the timelines -------------------------------------------------------------------------

const span = () => Math.max(state.duration || 0, state.now, 1);

function marks(name) {
  if (!result) return { found: [], cited: [] };
  const cited = answers[name]?.cited || [];
  const ids = new Set(cited.map((f) => f.index));
  return { found: result.found[name].filter((f) => !ids.has(f.index)), cited };
}

/** Ticks for one policy: tall when in memory, short when forgotten. */
function plot(name, width, top, bottom) {
  const x = (t) => ((t / span()) * width).toFixed(1);
  const fate = line.fate[name] || "";
  let kept = "";
  let lost = "";
  const half = top + (bottom - top) * 0.55;
  line.frames.forEach(([, t], i) => {
    if (fate[i] === "2") kept += `M${x(t)} ${top}V${bottom}`;
    else if (fate[i] === "1") lost += `M${x(t)} ${half}V${bottom}`;
  });
  const parts = [];
  for (const [a, b] of result?.moments || []) {
    const left = Number(x(a));
    const right = Math.max(Number(x(b)), left + 3);
    parts.push(svg("path", { class: "moment", d: `M${left} ${top - 2}H${right}V${bottom + 2}H${left}Z` }));
  }
  parts.push(svg("path", { class: "base", d: `M0 ${bottom}H${width}` }));
  parts.push(svg("path", { class: "lost", d: lost }));
  parts.push(svg("path", { class: "kept", d: kept }));
  return parts;
}

function drawTrack() {
  const box = $("track");
  const width = box.clientWidth;
  if (!width || !state) return;
  const x = (t) => (t / span()) * width;
  const root = svg("svg", { "aria-hidden": "true" });
  root.append(...plot(policy, width, 16, 44));
  const { found, cited } = marks(policy);
  for (const [cls, list] of [["found", found], ["cited", cited]]) {
    for (const f of list) {
      const c = x(f.t);
      root.append(svg("path", { class: cls, d: `M${c - 5} 3H${c + 5}L${c} 12Z` }));
    }
  }
  const step = [5, 10, 30, 60, 120, 300, 600, 1800, 3600, 7200, 21600].find((s) => span() / s <= width / 60) || 86400;
  for (let t = 0; t <= span(); t += step) {
    const label = svg("text", { x: Math.min(x(t), width - 28), y: 59 });
    label.textContent = clock(t);
    root.append(label);
  }
  if (video?.readyState) root.append(svg("path", { class: "head", id: "head", d: headPath() }));
  if (cursor >= 0 && line.frames[cursor]) {
    const c = x(line.frames[cursor][1]);
    root.append(svg("path", { class: "cursor", d: `M${c} 12V47` }));
  }
  box.replaceChildren(root);
  box.setAttribute("aria-valuemax", Math.max(0, line.frames.length - 1));
  $("time-h").textContent = `Memory over the video: ${policy}`;
}

function headPath() {
  const c = (video.currentTime / span()) * $("track").clientWidth;
  return `M${c} 12V47`;
}

const FATES = ["never stored", "forgotten", "in memory"];
let detailTimer = 0;

/** Say what happened to the frame under the cursor: at once in short, then with the reason. */
function point(i) {
  if (!line.frames.length) return;
  cursor = Math.max(0, Math.min(line.frames.length - 1, i));
  const [index, t] = line.frames[cursor];
  const fate = FATES[line.fate[policy][cursor]];
  const short = `${clock(t)} (${t.toFixed(1)} s), frame ${number(index)}, ${fate}`;
  $("detail").textContent = short;
  $("track").setAttribute("aria-valuenow", cursor);
  $("track").setAttribute("aria-valuetext", short);
  drawTrack();
  clearTimeout(detailTimer);
  detailTimer = setTimeout(async () => {
    try {
      const f = await call(`/api/frame?policy=${policy}&index=${index}`);
      if (line.frames[cursor]?.[0] !== index) return;
      const saw = f.labels?.length ? `, detector saw ${f.labels.join(", ").replaceAll("_", " ")}` : "";
      $("detail").textContent = `${short}${saw}. Reason: ${f.why}`;
    } catch { /* the short text stays */ }
  }, 120);
}

function nearest(t) {
  let best = 0;
  line.frames.forEach(([, at], i) => {
    if (Math.abs(at - t) < Math.abs(line.frames[best][1] - t)) best = i;
  });
  return best;
}

function drawTable() {
  const rows = $("rows");
  if (!rows.children.length) {
    for (const p of state.policies) {
      const radio = el("input", { type: "radio", name: "policy", value: p.name, checked: p.name === policy });
      radio.addEventListener("change", () => choosePolicy(p.name));
      const name = el("td", {}, el("label", { title: p.about }, radio, ` ${p.name}`, el("small", {}, p.about)));
      rows.append(el("tr", {}, name, el("td", { className: "strip" }), ...Array.from({ length: 6 }, () => el("td"))));
    }
  }
  const labelled = Boolean(result?.moments.length);
  $("hits-h").hidden = !labelled;
  $("moment-key").hidden = !labelled;
  state.policies.forEach((p, i) => {
    const tr = rows.children[i];
    const [, strip, items, kib, lost, never, best, hits] = tr.children;
    tr.className = p.name === policy ? "on" : "";
    items.textContent = number(p.items);
    kib.textContent = number(Math.round(p.bytes / 1024));
    lost.textContent = number(p.forgotten);
    never.textContent = number(p.skipped);
    const found = result?.found[p.name];
    const top = found?.[0];
    best.textContent = !found ? "" : top
      ? clock(top.t) + (top.similarity === null ? "" : `, ${top.similarity.toFixed(3)}`)
      : "none";
    hits.hidden = !labelled;
    hits.textContent = labelled ? `${found.filter((f) => f.moment).length} of ${found.length}` : "";
    const width = strip.clientWidth - 16;
    const root = svg("svg", { role: "img", "aria-label": `${p.name}: ${p.items} frames in memory, ${p.forgotten} forgotten` });
    if (width > 0) root.append(...plot(p.name, width, 4, 15));
    strip.replaceChildren(root);
  });
}

function draw() {
  if (!state) return;
  drawState();
  drawTable();
  drawTrack();
}

// -- the picture ---------------------------------------------------------------------------

function setUpScreen() {
  const screen = $("screen");
  if (state.media) {
    video = el("video", { src: "/media", controls: true, muted: true, preload: "metadata", ariaLabel: state.name });
    video.addEventListener("timeupdate", () => $("head")?.setAttribute("d", headPath()));
    video.addEventListener("loadedmetadata", () => {
      drawTrack();
      const f = line.frames.find(([i]) => i === chosen);
      if (f) video.currentTime = f[1];
    });
    video.addEventListener("error", () => {
      video = null;
      screen.replaceChildren(el("p", {}, "This browser cannot play the file. Choosing a frame still shows it."));
    });
    screen.replaceChildren(video);
  } else if (state.kind === "live") {
    goLive();
  } else {
    screen.replaceChildren(el("p", {}, "The film is not on this machine."));
  }
}

let liveImage = null;

/** Show each sampled frame of the stream as it arrives. */
function goLive() {
  const img = el("img", { alt: "Latest sampled frame of the live stream" });
  liveImage = img;
  chosen = null;
  const next = () => {
    if (liveImage !== img) return;
    if (state.seen) img.src = `/api/latest.jpg?${Date.now()}`;
    else setTimeout(next, 300);
  };
  img.addEventListener("load", () => {
    if (!img.isConnected) $("screen").replaceChildren(img);
    setTimeout(next, 500);
  });
  img.addEventListener("error", () => setTimeout(next, 1000));
  $("screen").replaceChildren(el("p", {}, "Waiting for the first frame."));
  next();
}

function show(index, t, fate) {
  chosen = index;
  $("caption").textContent = `Showing ${clock(t)} (${t.toFixed(1)} s), ${fate}.`;
  for (const b of $("frames").querySelectorAll("button")) {
    b.setAttribute("aria-pressed", String(Number(b.dataset.index) === index));
  }
  if (video) {
    video.pause();
    video.currentTime = t;
  } else {
    liveImage = null;
    const img = el("img", { alt: `Frame at ${clock(t)}`, src: `/api/picture?policy=${policy}&index=${index}` });
    img.addEventListener("error", () => {
      img.replaceWith(el("p", {}, "No picture of this frame is left."));
    });
    $("screen").replaceChildren(img);
    if (state.kind === "live") {
      const back = el("button", { type: "button" }, "Back to live");
      back.addEventListener("click", () => {
        goLive();
        $("caption").textContent = "Live.";
        remember();
      });
      $("screen").append(back);
    }
  }
  remember();
}

// -- questions -----------------------------------------------------------------------------

function drawFrames() {
  if (!result) return;
  const { found, cited } = marks(policy);
  const about = new Map(result.found[policy].map((f) => [f.index, f]));
  const cards = [...cited.map((f) => ({ ...about.get(f.index), ...f, cited: true })), ...found].map((f) => {
    const img = el("img", { alt: "", loading: "lazy", src: `/api/picture?policy=${policy}&index=${f.index}` });
    img.addEventListener("error", () => img.replaceWith(el("span", { className: "gone" }, "no picture")));
    const labels = f.labels.length ? f.labels.join(", ").replaceAll("_", " ") : "no known object";
    const score = f.similarity == null ? "" : `, ${f.similarity.toFixed(3)}`;
    const why = f.why ? f.why.join(", ") : "";
    const b = el("button", { type: "button", title: `${t1(f.t)}${score && ` similarity ${f.similarity.toFixed(3)}`}. ${labels}. ${why}` }, img,
      el("span", {}, el("strong", {}, clock(f.t)), score),
      el("span", { className: "quiet" }, labels));
    if (f.cited) b.append(el("span", { className: "tag" }, "supports the answer"));
    b.dataset.index = f.index;
    b.setAttribute("aria-pressed", String(f.index === chosen));
    b.addEventListener("click", () => show(f.index, f.t, "in memory when asked"));
    return el("li", {}, b);
  });
  $("frames").replaceChildren(...cards);
  $("cited-key").hidden = !cited.length;
}

const t1 = (t) => `${t.toFixed(1)} s`;

function drawAnswer() {
  if (!result) return;
  const box = $("answer");
  const a = answers[policy];
  const n = result.found[policy].length;
  const lines = [];
  if (a?.text) {
    lines.push(el("p", { className: "said" }, a.text));
    if (!a.cited.length) lines.push(el("p", { className: "quiet" }, "The model cited no remembered frame, so nothing supports this answer."));
  } else if (a) {
    lines.push(el("p", {}, el("strong", {}, a.why), " ", n ? "These are the remembered frames closest to the question, not an answer." : ""));
  } else {
    lines.push(el("p", { className: "quiet" }, state.model.connected ? "Asking the model. The frames below are what it gets." : "Looking for an answering model."));
  }
  if (!n) lines.push(el("p", {}, `${policy} has no frame in memory for this question.`));
  if (!result.by_content) {
    lines.push(el("p", { className: "quiet" }, "This wording was not recorded, so only object names and times in it were searched. The suggestions in the box are searched by content."));
  }
  if (state.status === "running") {
    lines.push(el("p", { className: "quiet" }, `Asked at ${clock(result.at)} of the stream.`));
  }
  box.replaceChildren(...lines);
}

async function ask(text) {
  const mine = ++asked;
  complain("");
  $("frames").replaceChildren();
  $("answer").replaceChildren(el("p", { className: "quiet" }, "Searching memory."));
  try {
    const found = await call("/api/search", { question: text });
    if (mine !== asked) return;
    result = found;
    answers = {};
    remember();
    await answerFor(policy);
  } catch (e) {
    if (mine !== asked) return;
    result = null;
    $("answer").replaceChildren();
    complain(e.message);
    draw();
  }
}

async function answerFor(name) {
  const mine = asked;
  if (state.model.connected && !answers[name]?.text) delete answers[name];
  drawAnswer();
  drawFrames();
  draw();
  if (answers[name]) return;
  if (state.model.connected === false) {
    answers[name] = { text: null, why: "No answering model is connected." };
    drawAnswer();
    return;
  }
  const a = await call("/api/answer", { question: result.question, policy: name });
  if (mine !== asked) return;
  answers[name] = a;
  drawAnswer();
  drawFrames();
  draw();
}

function choosePolicy(name) {
  policy = name;
  remember();
  if (cursor >= 0) point(cursor);
  if (result) answerFor(name).catch((e) => complain(e.message));
  else draw();
}

// -- start ---------------------------------------------------------------------------------

async function refresh() {
  let wait = 1000;
  try {
    const before = state;
    state = await call("/api/state");
    if (!state.policies.some((p) => p.name === policy)) policy = state.policies[0].name;
    if (before?.sampled !== state.sampled || before?.status !== state.status || !line.frames.length) {
      line = await call("/api/timeline");
    }
    if (!before) {
      setUpScreen();
      $("known").append(...state.questions.map((q) => el("option", { value: q })));
      $("hint").textContent = state.questions.length
        ? `${state.questions.length} questions were recorded for this film. Click the box to see them.`
        : "For example: When did a person last appear?";
    }
    if (before && !before.model.connected && state.model.connected && result) {
      answerFor(policy).catch((e) => complain(e.message));
    }
    if (before && $("alert").textContent.startsWith("svu does not answer")) complain("");
    draw();
    if (line.frames.length > 5000) wait = 3000;
    if (!["starting", "running"].includes(state.status)) wait = 5000;
  } catch (e) {
    complain(e.message);
    wait = 3000;
  }
  setTimeout(refresh, wait);
}

$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("q").value.trim();
  if (text && state) ask(text);
});

$("track").addEventListener("pointermove", (e) => {
  if (!state) return;
  const box = $("track").getBoundingClientRect();
  point(nearest(((e.clientX - box.left) / box.width) * span()));
});
$("track").addEventListener("click", (e) => {
  if (!state || !line.frames.length) return;
  const box = $("track").getBoundingClientRect();
  point(nearest(((e.clientX - box.left) / box.width) * span()));
  showCursor();
});
$("track").addEventListener("keydown", (e) => {
  const step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 20, PageDown: -20 }[e.key];
  if (step) point(cursor + step);
  else if (e.key === "Home") point(0);
  else if (e.key === "End") point(line.frames.length - 1);
  else if ((e.key === "Enter" || e.key === " ") && cursor >= 0) showCursor();
  else return;
  e.preventDefault();
});

function showCursor() {
  const [index, t] = line.frames[cursor];
  show(index, t, FATES[line.fate[policy][cursor]]);
}

new ResizeObserver(draw).observe(document.body);

refresh().then(async () => {
  const q = params.get("q");
  if (!state || !q) return;
  $("q").value = q;
  await ask(q);
  const f = line.frames.find(([i]) => i === Number(params.get("frame")));
  if (params.has("frame") && f) show(f[0], f[1], FATES[line.fate[policy][line.frames.indexOf(f)]]);
});
