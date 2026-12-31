const MAX_BYTES = 25 * 1024 * 1024;
const PREVIEW_MIN = 480;
const PREVIEW_MAX = 1600;

const VERDICTS = {
  likely_ai: "Likely AI-generated",
  likely_human: "Likely human-made",
  inconclusive: "Inconclusive",
};

const TONES = {
  ai: "Points to AI",
  human: "Points to a person",
  neutral: "Neutral",
  caution: "Take care",
};

const CREDENTIALS = {
  none: "None in this file",
  valid: "Signed, and the signature checks out",
  untrusted: "Signed, but by an issuer that is not on the trust list",
  invalid: "Present, but the signature does not match the file",
  unreadable: "Present, but could not be read",
};

const OWN_WORK = {
  likely_ai: "Detectors get human work wrong, so this result is not evidence against you. How you made the piece is far better evidence than any score. Any of these will help.",
  inconclusive: "ArtReal could not tell, and that does not count against you. If someone is asking, any of these will say more than a score can.",
  provenance: "This verdict comes from a declaration signed into the file. Some software adds one when an AI tool touches only part of a picture. If that is what happened, these show what you did yourself.",
};

const BASIS = {
  likely_ai: "This verdict comes from a model’s reading of the image. It is an opinion, not proof.",
  likely_human: "This verdict comes from a model’s reading of the image. It is an opinion, not proof.",
  inconclusive: "The model’s reading did not settle the question, so ArtReal does not guess.",
  provenance: "This verdict comes from a signed declaration inside the file, not from the model’s score.",
};

const ERRORS = {
  empty_file: ["That file is empty", "Choose the image again, or export a fresh copy."],
  too_large: ["That file is too large", "The limit is 25 MB. Export a smaller copy and try that."],
  too_many_pixels: ["That image has too many pixels", "The limit is 80 megapixels. Export a smaller copy and try that."],
  unsupported_format: ["That file type is not supported", "Try a JPEG, PNG or WebP copy of the image."],
  corrupt_image: ["That image could not be opened", "The file may be damaged. Export a fresh copy and try that."],
  too_small: ["That image is too small to judge", "The short side must be at least 64 pixels. Use the original rather than a thumbnail."],
  busy: ["The server is busy", "Another image is being examined. Wait a few seconds and try again."],
  internal: ["The examination failed", "Something went wrong on the server. Try again."],
  network: ["The server did not answer", "Check your connection and try again."],
  no_file: ["No image file arrived", "Save the picture to your device first, then drop the file here."],
};
const RETRYABLE = ["busy", "internal", "network"];

const METRICS = [
  ["false_positive_rate", "False positive rate", "Human images called AI", percent],
  ["false_negative_rate", "False negative rate", "AI images missed or left inconclusive", percent],
  ["accuracy", "Accuracy", "Calls that were right", percent],
  ["precision", "Precision", "AI calls that were right", percent],
  ["recall", "Recall", "AI images that were caught", percent],
  ["f1", "F1", "Precision and recall combined", decimal],
  ["mean_inference_ms", "Mean model time", "Per image", seconds],
];

const CELLS = {
  tp: "AI images called AI",
  fn: "AI images missed or left inconclusive",
  fp: "Human images called AI",
  tn: "Human images not called AI",
};

const $ = (id) => document.getElementById(id);
const current = { file: null, example: null, report: null, request: null, timer: null };

function el(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children.filter((child) => child !== null));
  return node;
}

function icon(id) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#${id}`);
  svg.setAttribute("aria-hidden", "true");
  svg.append(use);
  return svg;
}

function setState(state) {
  document.body.dataset.state = state;
  for (const node of document.querySelectorAll("[data-when]")) {
    node.hidden = !node.dataset.when.split(" ").includes(state);
  }
  $("examples").hidden = state !== "empty" || !$("example-list").children.length;
}

function announce(text) {
  $("status").textContent = text;
}

function decimal(value) {
  return value.toFixed(2);
}

function percent(value) {
  return `${(value * 100).toFixed(1)}%`;
}

function seconds(value) {
  return `${(value / 1000).toFixed(1)} s`;
}

function scoreText(score) {
  if (score > 0.999) return ">0.999";
  if (score < 0.001) return "<0.001";
  return score.toFixed(3);
}

function threshold(value) {
  return String(Number(value.toFixed(5)));
}

function fileSize(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function fact(name, value, className) {
  return el("div", "", el("dt", "", name), el("dd", className, String(value)));
}

async function drawPreview(file, request) {
  const canvas = $("canvas");
  canvas.hidden = true;
  $("placeholder").hidden = true;
  canvas.setAttribute("aria-label", `Preview of ${file.name}`);
  try {
    const bitmap = await createImageBitmap(file);
    if (request.signal.aborted) return bitmap.close();
    const long = Math.max(bitmap.width, bitmap.height);
    const scale = Math.min(PREVIEW_MAX, Math.max(PREVIEW_MIN, long)) / long;
    canvas.width = Math.max(1, Math.round(bitmap.width * scale));
    canvas.height = Math.max(1, Math.round(bitmap.height * scale));
    const context = canvas.getContext("2d");
    context.imageSmoothingQuality = "high";
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    bitmap.close();
    canvas.hidden = false;
  } catch {
    if (!request.signal.aborted) showPlaceholder(file);
  }
}

function showPlaceholder(file) {
  const extension = file.name.includes(".") ? file.name.split(".").pop().toUpperCase() : "";
  $("placeholder-title").textContent = "No preview";
  $("placeholder-detail").textContent = extension && extension.length < 6
    ? `This browser cannot display this ${extension} file. The examination does not depend on the preview.`
    : "This browser cannot display this file. The examination does not depend on the preview.";
  $("placeholder").hidden = false;
}

function startClock() {
  const began = Date.now();
  $("elapsed").textContent = "0";
  clearInterval(current.timer);
  current.timer = setInterval(() => {
    $("elapsed").textContent = Math.round((Date.now() - began) / 1000);
  }, 1000);
}

function stop() {
  clearInterval(current.timer);
  current.request?.abort();
}

async function send(file, signal) {
  const body = new FormData();
  body.append("file", file, file.name || "pasted-image.png");
  const response = await fetch("/api/analyze", { method: "POST", body, signal });
  const data = await response.json().catch(() => null);
  if (response.ok && data) return data;
  throw data?.error || { code: "internal" };
}

async function examine(file, example = null) {
  stop();
  if (!file) return showError({ code: "no_file" });
  const request = new AbortController();
  Object.assign(current, { file, example, report: null, request });
  showRegions(false);
  $("reaction").hidden = true;
  if (file.size > MAX_BYTES) {
    showPlaceholder(file);
    $("canvas").hidden = true;
    return showError({ code: "too_large" });
  }
  $("working-file").textContent = example?.title || file.name;
  setState("working");
  startClock();
  announce("Examining the image.");
  window.scrollTo(0, 0);
  $("working-title").focus({ preventScroll: true });
  const preview = drawPreview(file, request);
  try {
    const report = await send(file, request.signal);
    await preview;
    if (request.signal.aborted) return;
    clearInterval(current.timer);
    current.report = report;
    showReport(report, example);
  } catch (error) {
    if (request.signal.aborted) return;
    clearInterval(current.timer);
    showError(error.code in ERRORS ? error : { code: error instanceof TypeError ? "network" : "internal" });
  }
}

function showError({ code, message }) {
  const [title, advice] = ERRORS[code];
  $("error-title").textContent = title;
  $("error-detail").textContent = message && code !== "internal" ? message : advice;
  $("retry").hidden = !RETRYABLE.includes(code) || !current.file;
  $("choose").classList.toggle("primary", $("retry").hidden);
  if (code === "no_file") {
    $("canvas").hidden = true;
    $("placeholder").hidden = false;
    $("placeholder-title").textContent = "Nothing to show";
    $("placeholder-detail").textContent = "";
  }
  setState("error");
  announce(title);
  window.scrollTo(0, 0);
  $("error-title").focus({ preventScroll: true });
}

function showReport(report, example) {
  document.body.dataset.verdict = report.verdict;
  showLabel(report, example);
  showOwnWork(report);
  showFindings(report.findings);
  showScore(report);
  showViews(report.detector);
  buildRegions(report.detector.regions);
  showProvenance(report.provenance);
  fillList("limitations", report.limitations);
  $("limits").hidden = !report.limitations.length;
  setState("result");
  announce(`Result: ${VERDICTS[report.verdict]}. ${report.headline}`);
  window.scrollTo(0, 0);
  $("verdict-title").focus({ preventScroll: true });
}

function showLabel(report, example) {
  const { file } = report;
  $("verdict-icon").setAttribute("href", `#icon-${report.verdict}`);
  $("verdict-title").replaceChildren(...VERDICTS[report.verdict].split(" ").flatMap((word) => [el("span", "word", word), " "]));
  $("headline").textContent = report.headline;
  $("basis").textContent = BASIS[report.basis === "provenance" ? "provenance" : report.verdict];
  $("tomb-title").textContent = example?.title || file.name;
  $("tomb-medium").textContent = `${file.format}, ${file.width} × ${file.height} pixels, ${fileSize(file.bytes)}`;
  $("tomb-date").textContent = `Examined ${new Date().toLocaleString("en-GB", { dateStyle: "long", timeStyle: "short" })}`;
  $("tomb-truth").textContent = example ? `Example image. Known origin: ${origin(example)}.` : "";
}

function origin(example) {
  return example.truth === "ai" ? "made with AI" : "made by a person";
}

function showOwnWork(report) {
  $("own-work").hidden = report.verdict === "likely_human";
  $("own-intro").textContent = OWN_WORK[report.basis === "provenance" ? "provenance" : report.verdict] || "";
}

function showFindings(findings) {
  $("findings").replaceChildren(...findings.map((finding) => {
    const tone = finding.tone in TONES ? finding.tone : "neutral";
    return el("li", "",
      el("span", `tone tone-${tone}`, icon(`tone-${tone}`), TONES[tone]),
      el("div", "", el("strong", "", finding.title), el("p", "", finding.detail)));
  }));
}

function showScore({ detector, basis }) {
  const { score, thresholds } = detector;
  const human = threshold(thresholds.human_at);
  const ai = threshold(thresholds.ai_at);
  $("score").style.setProperty("--score", score);
  $("score").style.setProperty("--human-at", thresholds.human_at);
  $("score").style.setProperty("--ai-at", thresholds.ai_at);
  $("needle-value").textContent = scoreText(score);
  $("zones").setAttribute("aria-label", `Model score ${scoreText(score)} on a scale from 0 to 1. Human zone up to ${human}, inconclusive between, AI zone from ${ai}.`);
  $("zone-key").replaceChildren(
    zoneKey("human", `Human zone, ${human} or less`),
    zoneKey("unsure", "Inconclusive, in between"),
    zoneKey("ai", `AI zone, ${ai} or more`));
  $("score-note").textContent = scoreNote(detector, basis);
}

function zoneKey(name, text) {
  return el("li", "", el("i", `swatch-${name}`), text);
}

function scoreNote(detector, basis) {
  const notes = [];
  if (basis === "provenance") notes.push(`The score did not decide this verdict. On its own, the model’s reading would be: ${VERDICTS[detector.verdict].toLowerCase().replace("ai-", "AI-")}.`);
  if (detector.thresholds.calibrated === false) notes.push("The zone boundaries are provisional and have not been calibrated yet.");
  return notes.join(" ");
}

function showViews({ views, spread, thresholds }) {
  $("views").replaceChildren(...views.map((view) => {
    const track = el("span", "track");
    track.style.setProperty("--score", view.score);
    return el("li", "", el("span", "", view.label), track, el("b", "", scoreText(view.score)));
  }));
  const limit = threshold(thresholds.max_spread);
  $("spread-note").textContent = spread > thresholds.max_spread
    ? `The scores differ by ${scoreText(spread)}, more than the limit of ${limit}. When small changes move the score this much, ArtReal does not make a call from it.`
    : `The scores differ by ${scoreText(spread)} at most. Above ${limit}, the model’s reading would be treated as inconclusive.`;
}

function buildRegions(regions) {
  $("reaction").hidden = !regions;
  if (!regions) return;
  const grid = $("regions");
  grid.style.gridTemplate = `repeat(${regions.rows}, 1fr) / repeat(${regions.cols}, 1fr)`;
  grid.replaceChildren(...regions.scores.map((score) => {
    const cell = el("div", "region", el("span", "", scoreText(score)));
    cell.style.setProperty("--strength", 0.08 + score * 0.6);
    return cell;
  }));
}

function showRegions(visible) {
  $("regions").hidden = !visible;
  $("region-note").hidden = !visible;
  $("region-toggle").setAttribute("aria-pressed", visible);
}

function showProvenance(provenance) {
  const credentials = provenance.content_credentials;
  $("provenance-summary").textContent = provenance.summary;
  $("credential-status").textContent = CREDENTIALS[credentials.status] || credentials.status;
  $("credential-detail").textContent = credentials.detail === provenance.summary ? "" : credentials.detail || "";
  $("credential-facts").replaceChildren(...credentialFacts(credentials));
  showMarkers(provenance.ai_markers);
  showMetadata(provenance.metadata);
}

function credentialFacts(credentials) {
  if (["none", "unreadable"].includes(credentials.status)) return [];
  const rows = [
    ["Declares AI use", credentials.declares_ai ? "Yes" : "No"],
    ["Declares camera capture", credentials.declares_capture ? "Yes" : "No"],
    ["Issuer", credentials.issuer],
    ["Made with", credentials.generator],
    ["Signed", credentials.signed_at],
    ["Source types", credentials.source_types?.join(", ")],
    ["Recorded actions", credentials.actions?.join(", ")],
  ];
  return rows.filter(([, value]) => value).map(([name, value]) => fact(name, value));
}

function showMarkers(markers) {
  if (!markers.length) {
    $("markers").replaceChildren(el("p", "", "None found. They are easily lost when a file is re-saved or shared, so this does not show that a person made it."));
    return;
  }
  const facts = el("dl", "facts", ...markers.map((marker) =>
    fact([marker.tool, marker.source, marker.field].filter(Boolean).join(", "), marker.value, "marker")));
  $("markers").replaceChildren(facts, el("p", "after", "Anyone can add or remove these, so they never change the verdict."));
}

function showMetadata(metadata) {
  if (!metadata.length) {
    $("metadata").replaceChildren(el("p", "", "None to show. Screenshots, messaging apps and social sites strip metadata, so its absence is not a sign of AI."));
    return;
  }
  const groups = new Map();
  for (const entry of metadata) {
    groups.set(entry.group, [...(groups.get(entry.group) || []), fact(entry.field, entry.value)]);
  }
  const count = metadata.length === 1 ? "1 field" : `${metadata.length} fields`;
  $("metadata").replaceChildren(el("details", "",
    el("summary", "", `Metadata recorded in the file, ${count}`),
    ...[...groups].flatMap(([group, rows]) => [el("h4", "", group), el("dl", "facts", ...rows)])));
}

function fillList(id, items) {
  $(id).replaceChildren(...items.map((item) => el("li", "", item)));
}

function reset() {
  stop();
  Object.assign(current, { file: null, example: null, report: null });
  delete document.body.dataset.verdict;
  $("reaction").hidden = true;
  setState("empty");
  announce("Ready for an image.");
  window.scrollTo(0, 0);
  $("drop").focus({ preventScroll: true });
}

function downloadReport() {
  const name = current.report.file.name.replace(/\.[^.]*$/, "").replace(/[^\w-]+/g, "-") || "image";
  const blob = new Blob([JSON.stringify(current.report, null, 2)], { type: "application/json" });
  const link = el("a");
  link.href = URL.createObjectURL(blob);
  link.download = `artreal-${name}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function openPicker() {
  $("picker").value = "";
  $("picker").click();
}

function exampleUrl(example) {
  return `/examples/${example.file.split("/").map(encodeURIComponent).join("/")}`;
}

async function examineExample(example) {
  try {
    const response = await fetch(exampleUrl(example));
    if (!response.ok) throw new Error();
    const blob = await response.blob();
    examine(new File([blob], example.file.split("/").pop(), { type: blob.type }), example);
  } catch {
    showError({ code: "network" });
  }
}

function exampleItem(example) {
  const image = el("img");
  image.src = exampleUrl(example);
  image.alt = "";
  image.loading = "lazy";
  const button = el("button", "", image);
  button.type = "button";
  button.setAttribute("aria-label", `Examine ${example.title}`);
  button.addEventListener("click", () => examineExample(example));
  return el("li", "", button,
    el("p", "", example.title, el("br"), `Known origin: ${origin(example)}`),
    creditLine(example));
}

function creditLine({ credit, license, source_url: url }) {
  const text = [credit, license].filter(Boolean).join(", ");
  if (!text) return null;
  if (!/^https?:\/\//.test(url || "")) return el("p", "credit", text);
  const link = el("a", "", text);
  link.href = url;
  link.rel = "noopener noreferrer";
  link.target = "_blank";
  return el("p", "credit", link);
}

async function getJson(url) {
  try {
    const response = await fetch(url);
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

async function loadExamples() {
  const examples = await getJson("/api/examples");
  if (!Array.isArray(examples)) return;
  $("example-list").replaceChildren(...examples.filter((item) => item?.file && item.title).map(exampleItem));
  $("examples").hidden = document.body.dataset.state !== "empty" || !$("example-list").children.length;
}

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function findMetrics(root) {
  const queue = [root];
  while (queue.length) {
    const node = queue.shift();
    if (METRICS.some(([key]) => Number.isFinite(node[key]))) return node;
    queue.push(...Object.values(node).filter(isObject));
  }
  return null;
}

function confusionFacts(matrix) {
  if (!isObject(matrix)) return null;
  const rows = Object.keys(CELLS).filter((key) => Number.isFinite(matrix[key]));
  if (!rows.length) return null;
  return el("dl", "facts", ...rows.map((key) => fact(CELLS[key], matrix[key])));
}

function verdictTable(rows) {
  if (!Array.isArray(rows) || !rows.length) return null;
  const heads = ["Images of known origin", "Tested", "Called AI", "Inconclusive", "Called human"];
  const share = (count, n) => `${count} (${percent(count / n)})`;
  const cell = (label, text) => {
    const td = el("td", "", text);
    td.dataset.label = label;
    return td;
  };
  return el("div", "table-wrap", el("table", "verdicts",
    el("thead", "", el("tr", "", ...heads.map((head) => el("th", "", head)))),
    el("tbody", "", ...rows.map((row) => el("tr", "",
      el("th", "", row.name), cell(heads[1], String(row.n)), cell(heads[2], share(row.likely_ai, row.n)),
      cell(heads[3], share(row.inconclusive, row.n)), cell(heads[4], share(row.likely_human, row.n)))))));
}

async function loadEvaluation() {
  const data = await getJson("/api/evaluation");
  const metrics = isObject(data) ? findMetrics(data) : null;
  if (!metrics) return;
  const rows = METRICS.filter(([key]) => Number.isFinite(metrics[key])).map(([key, name, meaning, format]) =>
    el("div", "", el("dt", "", name, el("small", "", meaning)), el("dd", "", format(metrics[key]))));
  const n = [metrics.n, data.n].find(Number.isFinite);
  const matrix = confusionFacts(metrics.confusion_matrix || data.confusion_matrix);
  $("evaluation-body").replaceChildren(
    ...(n ? [el("p", "lead", `Measured on ${n.toLocaleString("en-GB")} images of known origin.`)] : []),
    ...[verdictTable(data.summary)].filter(Boolean),
    ...(Array.isArray(data.notes) ? data.notes.map((note) => el("p", "", note)) : []),
    el("dl", "facts", ...rows),
    ...(matrix ? [el("h3", "", "Every call it made"), matrix] : []));
  $("evaluation").hidden = false;
}

function hasFiles(event) {
  return [...(event.dataTransfer?.types || [])].some((type) => type === "Files" || type === "text/uri-list");
}

function listen() {
  let depth = 0;
  const setDragging = (on) => document.body.classList.toggle("dragging", on);
  document.addEventListener("dragenter", (event) => {
    if (!hasFiles(event)) return;
    depth += 1;
    setDragging(true);
  });
  document.addEventListener("dragleave", (event) => {
    if (!hasFiles(event)) return;
    depth = Math.max(0, depth - 1);
    setDragging(depth > 0);
  });
  document.addEventListener("dragover", (event) => hasFiles(event) && event.preventDefault());
  document.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    depth = 0;
    setDragging(false);
    examine(event.dataTransfer.files[0]);
  });
  document.addEventListener("paste", (event) => {
    const file = event.clipboardData?.files[0];
    if (file) examine(file);
  });
  window.addEventListener("beforeprint", () => {
    for (const details of document.querySelectorAll("details")) details.open = true;
  });
  $("picker").addEventListener("change", (event) => event.target.files[0] && examine(event.target.files[0]));
  $("drop").addEventListener("click", openPicker);
  $("choose").addEventListener("click", openPicker);
  $("cancel").addEventListener("click", reset);
  $("again").addEventListener("click", reset);
  $("retry").addEventListener("click", () => examine(current.file, current.example));
  $("download").addEventListener("click", downloadReport);
  $("print").addEventListener("click", () => window.print());
  $("region-toggle").addEventListener("click", () => showRegions($("regions").hidden));
}

listen();
loadExamples();
loadEvaluation();
