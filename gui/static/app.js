(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const browseBtn = document.getElementById("browseBtn");
  const uploadStatus = document.getElementById("uploadStatus");
  const tierSelect = document.getElementById("tierSelect");
  const tierHelp = document.getElementById("tierHelp");
  const surfaceSelect = document.getElementById("surfaceSelect");
  const surfaceHelp = document.getElementById("surfaceHelp");
  const jobNameInput = document.getElementById("jobName");
  const startBtn = document.getElementById("startBtn");
  const jobHistory = document.getElementById("jobHistory");

  const progressSection = document.getElementById("progressSection");
  const stageLabel = document.getElementById("stageLabel");
  const pctLabel = document.getElementById("pctLabel");
  const progressBarFill = document.getElementById("progressBarFill");
  const elapsedLabel = document.getElementById("elapsedLabel");
  const etaLabel = document.getElementById("etaLabel");

  const terminal = document.getElementById("terminal");
  const jobIdLabel = document.getElementById("jobIdLabel");

  const resultSection = document.getElementById("resultSection");
  const resultBadge = document.getElementById("resultBadge");
  const turntable = document.getElementById("turntable");
  const openFolderBtn = document.getElementById("openFolderBtn");
  const exportBtn = document.getElementById("exportBtn");

  let tiersConfig = {};
  let upload = null;      // {upload_id, input_path, kind, filename}
  let currentSource = null;
  let currentJobId = null;

  function fmtDuration(s) {
    if (s == null || !isFinite(s) || s < 0) return "estimating…";
    s = Math.round(s);
    const m = Math.floor(s / 60), sec = s % 60;
    if (m === 0) return `${sec}s`;
    const h = Math.floor(m / 60), min = m % 60;
    if (h === 0) return `${min}m ${sec}s`;
    return `${h}h ${min}m`;
  }

  function friendlyTier(key, t) {
    return `${key} — ${t.max_frames} frames max, ${t.work_res}px, ~${(t.export_tris / 1000).toFixed(0)}k tri export`;
  }

  async function loadConfig() {
    const res = await fetch("/api/config");
    const cfg = await res.json();
    tiersConfig = cfg.tiers;
    tierSelect.innerHTML = "";
    for (const [key, t] of Object.entries(cfg.tiers)) {
      if (key === "preview") continue;
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = friendlyTier(key, t);
      if (key === "print") opt.selected = true;
      tierSelect.appendChild(opt);
    }
    surfaceSelect.innerHTML = "";
    for (const s of cfg.surface_options) {
      const opt = document.createElement("option");
      opt.value = s.value;
      opt.textContent = s.label;
      opt.dataset.help = s.help;
      if (s.value === "auto") opt.selected = true;
      surfaceSelect.appendChild(opt);
    }
    updateSurfaceHelp();
    tierHelp.textContent = "Print is the default export-quality mode; Full uses more frames and takes longer.";
  }

  function updateSurfaceHelp() {
    const opt = surfaceSelect.selectedOptions[0];
    surfaceHelp.textContent = opt ? opt.dataset.help : "";
  }
  surfaceSelect.addEventListener("change", updateSurfaceHelp);

  function setUploadStatus(msg, cls) {
    uploadStatus.textContent = msg;
    uploadStatus.className = "upload-status" + (cls ? " " + cls : "");
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList);
    if (!files.length) return;
    setUploadStatus(`Uploading ${files.length} file(s)…`);
    startBtn.disabled = true;
    const fd = new FormData();
    for (const f of files) fd.append("files", f, f.name);
    try {
      const res = await fetch("/api/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        setUploadStatus(data.error || "Upload failed.", "err");
        upload = null;
        return;
      }
      upload = data;
      setUploadStatus(`Ready: ${data.filename} (${data.kind})`, "ok");
      startBtn.disabled = false;
    } catch (e) {
      setUploadStatus("Upload failed: " + e, "err");
      upload = null;
    }
  }

  ["dragenter", "dragover"].forEach(ev =>
    dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach(ev =>
    dropzone.addEventListener(ev, e => { e.preventDefault(); dropzone.classList.remove("dragover"); }));
  dropzone.addEventListener("drop", e => uploadFiles(e.dataTransfer.files));
  browseBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => uploadFiles(fileInput.files));

  function resetTerminal() {
    terminal.textContent = "";
  }
  function appendLine(line) {
    terminal.textContent += line + "\n";
    terminal.scrollTop = terminal.scrollHeight;
  }

  function renderProgress(snap) {
    progressSection.classList.remove("hidden");
    const pct = snap.pct || 0;
    progressBarFill.style.width = pct + "%";
    pctLabel.textContent = pct.toFixed(1) + "%";
    stageLabel.textContent = snap.stage_label || snap.stage || "Starting…";
    elapsedLabel.textContent = "elapsed " + fmtDuration(snap.elapsed_s);
    etaLabel.textContent = snap.status === "running"
      ? (snap.eta_s == null ? "estimating…" : "~" + fmtDuration(snap.eta_s) + " remaining")
      : "";
  }

  function badgeText(snap) {
    if (snap.status === "complete") return `Complete — ${snap.score}/100 (${snap.badge})`;
    if (snap.status === "complete_with_warnings") return `Complete with warnings — ${snap.score}/100 (${snap.badge})`;
    if (snap.status === "error" || snap.status === "failed") return `Failed${snap.error ? ": " + (snap.error.user_message || JSON.stringify(snap.error)) : ""}`;
    return snap.status;
  }

  function showResult(jobId, snap) {
    resultSection.classList.remove("hidden");
    resultBadge.textContent = badgeText(snap);
    resultBadge.className = "result-badge " + snap.status;
    turntable.src = `/api/jobs/${jobId}/file/preview/turntable.png?ts=${Date.now()}`;
    turntable.onerror = () => { turntable.style.display = "none"; };
    turntable.onload = () => { turntable.style.display = ""; };
    openFolderBtn.onclick = () => fetch(`/api/jobs/${jobId}/open-folder`, { method: "POST" });
    exportBtn.onclick = async () => {
      exportBtn.disabled = true;
      exportBtn.textContent = "Copying…";
      await fetch(`/api/jobs/${jobId}/export`, { method: "POST" });
      exportBtn.textContent = "Copied ✓";
    };
  }

  function attachToJob(jobId) {
    if (currentSource) currentSource.close();
    currentJobId = jobId;
    jobIdLabel.textContent = jobId;
    resetTerminal();
    resultSection.classList.add("hidden");
    progressSection.classList.remove("hidden");
    exportBtn.disabled = false;
    exportBtn.textContent = "Copy to outputs/";

    const src = new EventSource(`/api/jobs/${jobId}/events`);
    currentSource = src;
    src.onmessage = (ev) => {
      const payload = JSON.parse(ev.data);
      renderProgress(payload);
      if (payload.type === "log") appendLine(payload.line);
      if (payload.type === "end") {
        src.close();
        showResult(jobId, payload);
        refreshHistory();
        startBtn.disabled = false;
      }
    };
    src.onerror = () => { /* server closes normally at job end */ };
  }

  startBtn.addEventListener("click", async () => {
    if (!upload) return;
    startBtn.disabled = true;
    const body = {
      upload_id: upload.upload_id,
      input_path: upload.input_path,
      tier: tierSelect.value,
      surface: surfaceSelect.value,
      name: jobNameInput.value,
    };
    const res = await fetch("/api/jobs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) {
      setUploadStatus(data.error || "Could not start job.", "err");
      startBtn.disabled = false;
      return;
    }
    attachToJob(data.id);
    refreshHistory();
  });

  function jobRow(j) {
    const row = document.createElement("div");
    row.className = "job-row";
    const status = j.status || "unknown";
    const scoreTxt = j.score != null ? ` ${j.score}/100` : "";
    row.innerHTML = `<span class="jr-id">${j.id}</span><span class="jr-status ${status}">${status}${scoreTxt}</span>`;
    row.addEventListener("click", () => {
      if (status === "running") {
        attachToJob(j.id);
      } else {
        progressSection.classList.add("hidden");
        jobIdLabel.textContent = j.id;
        resetTerminal();
        showResult(j.id, j);
      }
    });
    return row;
  }

  async function refreshHistory() {
    const res = await fetch("/api/jobs");
    const data = await res.json();
    jobHistory.innerHTML = "";
    for (const j of data.jobs) jobHistory.appendChild(jobRow(j));
  }

  loadConfig();
  refreshHistory();
  setInterval(refreshHistory, 8000);
})();
