/* PDFWork AI Mistake Management System — Zero-Build Modular Frontend */

const state = {
  overview: { subjects: [], error_reasons: [], total_mistakes: 0, due_today: 0, mastered: 0 },
  docs: [],
  currentDoc: null,
  currentPage: 1,
  cropTarget: "question", // "question" | "answer"
  questionBoxes: [], // [{page: 0-based, x0, y0, x1, y1}]
  answerBoxes: [],
  autoCandidates: [], // [{label, preview, x0, y0, x1, y1}]
  pastedQuestionFile: null,
  pastedAnswerFile: null,
  mistakes: [],
  selectedIds: new Set(),
  currentMistake: null,
  reviewQueue: [],
  aiConfig: { providers: [], vision_provider_id: "", text_provider_id: "", presets: [] },
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

/* ==================== Helpers ==================== */

let toastTimer = null;
function showToast(msg, isError = false) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.toggle("error", isError);
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), 3200);
}

async function apiFetch(url, options = {}) {
  const resp = await fetch(url, options);
  if (resp.status === 401) {
    $("#auth-overlay").classList.remove("hidden");
    throw new Error("需要登录验证");
  }
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      if (data && data.detail) detail = data.detail;
    } catch (_) {}
    throw new Error(detail);
  }
  const ct = resp.headers.get("content-type") || "";
  if (ct.includes("application/json")) return resp.json();
  return resp;
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdownWithMath(targetEl, rawMd) {
  const text = (rawMd || "").trim();
  if (!text) {
    targetEl.innerHTML = '<div class="muted">暂无解析内容</div>';
    return;
  }
  if (window.marked && typeof window.marked.parse === "function") {
    // Protect LaTeX blocks from marked underscore/backslash mangling
    const mathTokens = [];
    const protectedText = text
      .replace(/\$\$[\s\S]+?\$\$/g, (m) => {
        mathTokens.push(m);
        return `@@MATH_${mathTokens.length - 1}@@`;
      })
      .replace(/(?<!\$)\$(?!\$)([^$\n]+?)\$(?!\$)/g, (m) => {
        mathTokens.push(m);
        return `@@MATH_${mathTokens.length - 1}@@`;
      });
    let html = window.marked.parse(protectedText, { breaks: true });
    html = html.replace(/@@MATH_(\d+)@@/g, (_, idx) => mathTokens[Number(idx)] || "");
    targetEl.innerHTML = html;
  } else {
    targetEl.innerHTML = `<pre style="white-space:pre-wrap;">${escapeHtml(text)}</pre>`;
  }

  if (typeof window.renderMathInElement === "function") {
    try {
      window.renderMathInElement(targetEl, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    } catch (_) {}
  }
}

function masteryLabel(m) {
  if (m === "mastered") return '<span class="mastery-pill mastery-mastered">已掌握</span>';
  if (m === "learning") return '<span class="mastery-pill mastery-learning">复习中</span>';
  return '<span class="mastery-pill mastery-new">新入库</span>';
}

/* ==================== Auth & Boot ==================== */

async function checkAuthAndBoot() {
  const status = await fetch("/api/auth/status").then((r) => r.json());
  if (status.auth_required) {
    $("#btn-logout").classList.remove("hidden");
  }
  if (status.auth_required && !status.authenticated) {
    $("#auth-overlay").classList.remove("hidden");
    return;
  }
  $("#auth-overlay").classList.add("hidden");
  await refreshAll();
}

$("#auth-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("#auth-error").textContent = "";
  try {
    await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password: $("#auth-password").value }),
    }).then(async (r) => {
      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        throw new Error(d.detail || "密码错误");
      }
    });
    $("#auth-password").value = "";
    $("#auth-overlay").classList.add("hidden");
    await refreshAll();
  } catch (err) {
    $("#auth-error").textContent = err.message;
  }
});

$("#btn-logout").addEventListener("click", async () => {
  await fetch("/api/auth/logout", { method: "POST" });
  location.reload();
});

async function refreshAll() {
  await Promise.all([loadOverview(), loadDocs(), loadAIConfig()]);
  await loadMistakes();
}

/* ==================== Navigation ==================== */

$$("#nav-tabs .nav-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    const tab = btn.dataset.tab;
    $$("#nav-tabs .nav-tab").forEach((b) => b.classList.toggle("active", b === btn));
    $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
    if (tab === "bank") loadMistakes();
    if (tab === "review") loadReviewQueue();
    if (tab === "settings") loadAIConfig();
  });
});

/* ==================== Overview / Subjects / Reasons ==================== */

function fillSelectOptions(sel, items, { emptyLabel = null, valueKey = "id", textKey = "name" } = {}) {
  const prev = sel.value;
  sel.innerHTML = "";
  if (emptyLabel !== null) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = emptyLabel;
    sel.appendChild(opt);
  }
  items.forEach((item) => {
    const opt = document.createElement("option");
    if (typeof item === "string") {
      opt.value = item;
      opt.textContent = item;
    } else {
      opt.value = String(item[valueKey]);
      opt.textContent = item[textKey];
    }
    sel.appendChild(opt);
  });
  if (prev && Array.from(sel.options).some((o) => o.value === prev)) {
    sel.value = prev;
  }
}

async function loadOverview() {
  state.overview = await apiFetch("/api/overview");
  const { subjects, error_reasons, total_mistakes, due_today, mastered } = state.overview;

  $("#badge-total").textContent = String(total_mistakes);
  $("#badge-due").textContent = String(due_today);

  fillSelectOptions($("#upload-doc-subject"), subjects, { emptyLabel: "关联默认科目（可选）" });
  fillSelectOptions($("#form-subject"), subjects);
  fillSelectOptions($("#filter-subject"), subjects, { emptyLabel: "全部科目" });
  fillSelectOptions($("#review-subject"), subjects, { emptyLabel: "全部科目待复习" });
  fillSelectOptions($("#detail-subject"), subjects);

  fillSelectOptions($("#form-reason"), error_reasons, { emptyLabel: "选择错因（可选）" });
  fillSelectOptions($("#filter-reason"), error_reasons, { emptyLabel: "全部错因" });
  fillSelectOptions($("#detail-reason"), error_reasons, { emptyLabel: "未填写" });

  // Stats strip on Bank tab
  const strip = $("#stats-strip");
  strip.innerHTML = `
    <div class="stat-card"><div class="stat-label">全部错题</div><div class="stat-val">${total_mistakes}</div></div>
    <div class="stat-card"><div class="stat-label">今日待复习</div><div class="stat-val" style="color:var(--warn)">${due_today}</div></div>
    <div class="stat-card"><div class="stat-label">已掌握</div><div class="stat-val" style="color:var(--success)">${mastered}</div></div>
    ${subjects
      .map(
        (s) =>
          `<div class="stat-card"><div class="stat-label">${escapeHtml(s.name)}</div><div class="stat-val" style="color:${escapeHtml(s.color)}">${s.total} <span class="muted">(待复习 ${s.due_count})</span></div></div>`
      )
      .join("")}
  `;

  // Settings subject list & error reasons textarea
  $("#subject-manage-list").innerHTML = subjects
    .map(
      (s) =>
        `<span class="subject-chip" style="background:${escapeHtml(s.color)}">${escapeHtml(s.name)} <button data-del-subject="${s.id}" title="删除">×</button></span>`
    )
    .join("");
  $("#textarea-error-reasons").value = error_reasons.join("\n");
}

/* ==================== Tab 1: PDF Bookshelf & Cropper ==================== */

async function loadDocs() {
  state.docs = await apiFetch("/api/docs");
  const container = $("#doc-list");
  if (!state.docs.length) {
    container.innerHTML = '<div class="empty-hint">暂未导入 PDF，可上传、关联本机路径，或直接在右侧粘贴截图入库。</div>';
    return;
  }
  container.innerHTML = state.docs
    .map(
      (d) => `
      <div class="doc-item ${state.currentDoc && state.currentDoc.id === d.id ? "active" : ""}" data-doc-id="${d.id}">
        <div>
          <div class="doc-title">${escapeHtml(d.title)}</div>
          <div class="doc-meta">${d.page_count} 页 · ${escapeHtml(d.subject_name || "未指定科目")}${d.exists ? "" : " · 文件缺失"}</div>
        </div>
        <button class="doc-del" data-del-doc="${d.id}" title="移除">✕</button>
      </div>`
    )
    .join("");
}

$("#doc-list").addEventListener("click", async (e) => {
  const delBtn = e.target.closest("[data-del-doc]");
  if (delBtn) {
    e.stopPropagation();
    const id = Number(delBtn.dataset.delDoc);
    if (!confirm("确定从书架移除这份 PDF？（已入库的错题不会受影响）")) return;
    await apiFetch(`/api/docs/${id}`, { method: "DELETE" });
    if (state.currentDoc && state.currentDoc.id === id) {
      state.currentDoc = null;
      $("#crop-wrapper").classList.add("hidden");
      $("#canvas-placeholder").classList.remove("hidden");
    }
    await loadDocs();
    showToast("已移除 PDF");
    return;
  }
  const item = e.target.closest(".doc-item");
  if (item) {
    const doc = state.docs.find((d) => d.id === Number(item.dataset.docId));
    if (doc) selectDoc(doc);
  }
});

function selectDoc(doc) {
  state.currentDoc = doc;
  state.currentPage = 1;
  state.questionBoxes = [];
  state.answerBoxes = [];
  state.autoCandidates = [];
  if (doc.subject_id) $("#form-subject").value = String(doc.subject_id);
  $("#span-page-total").textContent = String(doc.page_count);
  $("#input-page-num").max = String(doc.page_count);
  $("#input-page-num").value = "1";
  loadDocs();
  loadPreviewPage();
  renderCropBoxes();
}

function loadPreviewPage() {
  if (!state.currentDoc) return;
  const whiten = $("#chk-preview-whiten").checked ? "true" : "false";
  state.autoCandidates = [];
  $("#auto-split-hint").textContent = "";
  $("#canvas-placeholder").classList.add("hidden");
  $("#crop-wrapper").classList.remove("hidden");
  $("#pdf-preview-img").src = `/api/docs/${state.currentDoc.id}/page/${state.currentPage}?whiten=${whiten}&dpi=150`;
  renderCropBoxes();
}

$("#input-pdf-upload").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  if ($("#upload-doc-subject").value) fd.append("subject_id", $("#upload-doc-subject").value);
  showToast("正在上传并解析 PDF...");
  try {
    const doc = await apiFetch("/api/docs/upload", { method: "POST", body: fd });
    await loadDocs();
    selectDoc(doc);
    showToast(`已导入《${doc.title}》（${doc.page_count} 页）`);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    e.target.value = "";
  }
});

$("#btn-pdf-link").addEventListener("click", async () => {
  const file_path = $("#input-pdf-link").value.trim();
  if (!file_path) return showToast("请输入本机 PDF 路径", true);
  try {
    const doc = await apiFetch("/api/docs/link", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        file_path,
        subject_id: $("#upload-doc-subject").value ? Number($("#upload-doc-subject").value) : null,
      }),
    });
    $("#input-pdf-link").value = "";
    await loadDocs();
    selectDoc(doc);
    showToast(`已关联《${doc.title}》`);
  } catch (err) {
    showToast(err.message, true);
  }
});

$("#btn-prev-page").addEventListener("click", () => {
  if (!state.currentDoc || state.currentPage <= 1) return;
  state.currentPage -= 1;
  $("#input-page-num").value = String(state.currentPage);
  loadPreviewPage();
});

$("#btn-next-page").addEventListener("click", () => {
  if (!state.currentDoc || state.currentPage >= state.currentDoc.page_count) return;
  state.currentPage += 1;
  $("#input-page-num").value = String(state.currentPage);
  loadPreviewPage();
});

$("#input-page-num").addEventListener("change", () => {
  if (!state.currentDoc) return;
  const p = Math.max(1, Math.min(state.currentDoc.page_count, Number($("#input-page-num").value) || 1));
  state.currentPage = p;
  $("#input-page-num").value = String(p);
  loadPreviewPage();
});

$("#chk-preview-whiten").addEventListener("change", loadPreviewPage);

$$("#crop-target-switch .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.cropTarget = b.dataset.target;
    $$("#crop-target-switch .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
  });
});

$("#btn-clear-boxes").addEventListener("click", () => {
  state.questionBoxes = [];
  state.answerBoxes = [];
  state.autoCandidates = [];
  renderCropBoxes();
});

$("#btn-auto-split").addEventListener("click", async () => {
  if (!state.currentDoc) return showToast("请先选择一份 PDF", true);
  const btn = $("#btn-auto-split");
  btn.disabled = true;
  btn.textContent = "识别中...";
  try {
    const res = await apiFetch(`/api/docs/${state.currentDoc.id}/page/${state.currentPage}/auto-split`, {
      method: "POST",
    });
    state.autoCandidates = res.blocks || [];
    $("#auto-split-hint").textContent = `已识别 ${state.autoCandidates.length} 个候选题目框，点击虚线框即可加入当前选区`;
    renderCropBoxes();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "自动识别题号框";
  }
});

// Interactive drag-to-crop on overlay
let dragStart = null;
let draftEl = null;

const overlay = $("#crop-overlay");
overlay.addEventListener("pointerdown", (e) => {
  if (e.target.closest(".crop-box")) return;
  const rect = overlay.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  dragStart = {
    x: Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)),
    y: Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height)),
  };
  draftEl = document.createElement("div");
  draftEl.className = `crop-box draft ${state.cropTarget === "answer" ? "answer" : ""}`;
  overlay.appendChild(draftEl);
  overlay.setPointerCapture(e.pointerId);
});

overlay.addEventListener("pointermove", (e) => {
  if (!dragStart || !draftEl) return;
  const rect = overlay.getBoundingClientRect();
  const cx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const cy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  const x0 = Math.min(dragStart.x, cx);
  const y0 = Math.min(dragStart.y, cy);
  const x1 = Math.max(dragStart.x, cx);
  const y1 = Math.max(dragStart.y, cy);
  draftEl.style.left = `${x0 * 100}%`;
  draftEl.style.top = `${y0 * 100}%`;
  draftEl.style.width = `${(x1 - x0) * 100}%`;
  draftEl.style.height = `${(y1 - y0) * 100}%`;
});

overlay.addEventListener("pointerup", (e) => {
  if (!dragStart || !draftEl) return;
  const rect = overlay.getBoundingClientRect();
  const cx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
  const cy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
  const box = {
    page: state.currentPage - 1,
    x0: Math.min(dragStart.x, cx),
    y0: Math.min(dragStart.y, cy),
    x1: Math.max(dragStart.x, cx),
    y1: Math.max(dragStart.y, cy),
  };
  draftEl.remove();
  draftEl = null;
  dragStart = null;
  if (box.x1 - box.x0 > 0.015 && box.y1 - box.y0 > 0.01) {
    if (state.cropTarget === "answer") state.answerBoxes.push(box);
    else state.questionBoxes.push(box);
    renderCropBoxes();
  }
});

function renderCropBoxes() {
  overlay.innerHTML = "";
  const curIdx = state.currentPage - 1;

  // Render auto-detected dashed candidate boxes first
  state.autoCandidates.forEach((cand, idx) => {
    const el = document.createElement("div");
    el.className = "crop-box auto-candidate";
    el.style.left = `${cand.x0 * 100}%`;
    el.style.top = `${cand.y0 * 100}%`;
    el.style.width = `${(cand.x1 - cand.x0) * 100}%`;
    el.style.height = `${(cand.y1 - cand.y0) * 100}%`;
    el.title = `点击选中：${cand.preview}`;
    el.innerHTML = `<span class="crop-box-tag">候选 ${escapeHtml(cand.label)}</span>`;
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const chosen = { page: curIdx, x0: cand.x0, y0: cand.y0, x1: cand.x1, y1: cand.y1 };
      if (state.cropTarget === "answer") state.answerBoxes.push(chosen);
      else state.questionBoxes.push(chosen);
      state.autoCandidates.splice(idx, 1);
      renderCropBoxes();
    });
    overlay.appendChild(el);
  });

  const drawList = (list, kind) => {
    list.forEach((box, idx) => {
      if (box.page !== curIdx) return;
      const el = document.createElement("div");
      el.className = `crop-box ${kind === "answer" ? "answer" : ""}`;
      el.style.left = `${box.x0 * 100}%`;
      el.style.top = `${box.y0 * 100}%`;
      el.style.width = `${(box.x1 - box.x0) * 100}%`;
      el.style.height = `${(box.y1 - box.y0) * 100}%`;
      el.innerHTML = `<span class="crop-box-tag">${kind === "answer" ? "答案" : "题干"} #${idx + 1}<span class="crop-box-remove">×</span></span>`;
      el.querySelector(".crop-box-remove").addEventListener("click", (ev) => {
        ev.stopPropagation();
        list.splice(idx, 1);
        renderCropBoxes();
      });
      overlay.appendChild(el);
    });
  };
  drawList(state.questionBoxes, "question");
  drawList(state.answerBoxes, "answer");

  $("#count-q-boxes").textContent = String(state.questionBoxes.length);
  $("#count-a-boxes").textContent = String(state.answerBoxes.length);
}

/* ==================== Paste / Photo Ingest ==================== */

function updatePastePreview() {
  const wrap = $("#paste-preview");
  wrap.innerHTML = "";
  const hasAny = Boolean(state.pastedQuestionFile || state.pastedAnswerFile);
  wrap.classList.toggle("hidden", !hasAny);
  $("#btn-clear-paste").classList.toggle("hidden", !hasAny);

  if (state.pastedQuestionFile) {
    const img = document.createElement("img");
    img.src = URL.createObjectURL(state.pastedQuestionFile);
    wrap.appendChild(img);
  }
  if (state.pastedAnswerFile) {
    const lbl = document.createElement("div");
    lbl.className = "muted";
    lbl.textContent = "已附原书答案图：";
    const img = document.createElement("img");
    img.src = URL.createObjectURL(state.pastedAnswerFile);
    wrap.appendChild(lbl);
    wrap.appendChild(img);
  }
}

$("#input-paste-q").addEventListener("change", (e) => {
  if (e.target.files[0]) {
    state.pastedQuestionFile = e.target.files[0];
    updatePastePreview();
  }
});
$("#input-paste-a").addEventListener("change", (e) => {
  if (e.target.files[0]) {
    state.pastedAnswerFile = e.target.files[0];
    updatePastePreview();
  }
});
$("#btn-clear-paste").addEventListener("click", () => {
  state.pastedQuestionFile = null;
  state.pastedAnswerFile = null;
  $("#input-paste-q").value = "";
  $("#input-paste-a").value = "";
  updatePastePreview();
});

document.addEventListener("paste", (e) => {
  if (!$("#tab-ingest").classList.contains("active")) return;
  const items = e.clipboardData && e.clipboardData.items;
  if (!items) return;
  for (const it of items) {
    if (it.type.startsWith("image/")) {
      const file = it.getAsFile();
      if (file) {
        if (!state.pastedQuestionFile) {
          state.pastedQuestionFile = file;
          showToast("已粘贴为【题干图片】，再次粘贴可补充答案图");
        } else {
          state.pastedAnswerFile = file;
          showToast("已粘贴为【答案图片】");
        }
        updatePastePreview();
        break;
      }
    }
  }
});

async function submitIngest(autoAnalyze) {
  const subjectId = Number($("#form-subject").value);
  if (!subjectId) return showToast("请选择科目", true);

  const chapter = $("#form-chapter").value.trim();
  const tagsRaw = $("#form-tags").value.trim();
  const tags = tagsRaw ? tagsRaw.replace(/，/g, ",").split(",").map((s) => s.trim()).filter(Boolean) : [];
  const error_reason = $("#form-reason").value;
  const difficulty = Number($("#form-difficulty").value) || 3;
  const user_note = $("#form-note").value.trim();
  const whiten = $("#form-whiten").checked;

  const btn1 = $("#btn-save-mistake");
  const btn2 = $("#btn-save-and-ai");
  btn1.disabled = btn2.disabled = true;

  try {
    let created;
    if (state.pastedQuestionFile) {
      const fd = new FormData();
      fd.append("question_file", state.pastedQuestionFile);
      if (state.pastedAnswerFile) fd.append("answer_file", state.pastedAnswerFile);
      fd.append("subject_id", String(subjectId));
      fd.append("chapter", chapter);
      fd.append("tags", tags.join(","));
      fd.append("error_reason", error_reason);
      fd.append("difficulty", String(difficulty));
      fd.append("user_note", user_note);
      fd.append("whiten", String(whiten));
      fd.append("auto_analyze", String(autoAnalyze));
      created = await apiFetch("/api/mistakes/from-paste", { method: "POST", body: fd });
      state.pastedQuestionFile = null;
      state.pastedAnswerFile = null;
      updatePastePreview();
    } else if (state.currentDoc && state.questionBoxes.length > 0) {
      created = await apiFetch("/api/mistakes/from-crop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          doc_id: state.currentDoc.id,
          subject_id: subjectId,
          question_regions: state.questionBoxes,
          answer_regions: state.answerBoxes,
          chapter,
          tags,
          error_reason,
          difficulty,
          user_note,
          whiten,
          auto_analyze: autoAnalyze,
        }),
      });
      state.questionBoxes = [];
      state.answerBoxes = [];
      renderCropBoxes();
    } else {
      throw new Error("请先在 PDF 上框选题干，或在右侧粘贴/上传题目图片");
    }

    $("#form-note").value = "";
    await loadOverview();
    if (created.ai_warning) {
      showToast(`错题已入库（AI 未解析：${created.ai_warning}）`, true);
    } else {
      showToast(autoAnalyze ? "错题已入库并完成 AI 解析！" : "错题已成功入库！");
    }
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn1.disabled = btn2.disabled = false;
  }
}

$("#btn-save-mistake").addEventListener("click", () => submitIngest(false));
$("#btn-save-and-ai").addEventListener("click", () => submitIngest(true));

/* ==================== Tab 2: Mistake Bank & Paper Export ==================== */

async function loadMistakes() {
  const params = new URLSearchParams();
  if ($("#filter-subject").value) params.set("subject_id", $("#filter-subject").value);
  if ($("#filter-reason").value) params.set("error_reason", $("#filter-reason").value);
  if ($("#filter-mastery").value) params.set("mastery", $("#filter-mastery").value);
  if ($("#filter-query").value.trim()) params.set("q", $("#filter-query").value.trim());

  state.mistakes = await apiFetch(`/api/mistakes?${params.toString()}`);
  state.selectedIds.clear();
  $("#chk-select-all").checked = false;
  updateSelectedCount();

  const grid = $("#mistake-grid");
  if (!state.mistakes.length) {
    grid.innerHTML = '<div class="panel empty-hint" style="grid-column:1/-1;">没有符合条件的错题。去「错题入库」收录你的第一道错题吧！</div>';
    return;
  }

  grid.innerHTML = state.mistakes
    .map(
      (m) => `
      <div class="mistake-card" data-mid="${m.id}">
        <div class="card-top">
          <label class="checkbox-line">
            <input type="checkbox" class="chk-mistake" value="${m.id}" />
            <span class="pill" style="background:${escapeHtml(m.subject_color || "#2563eb")}">${escapeHtml(m.subject_name)}</span>
          </label>
          <div>${masteryLabel(m.mastery)}</div>
        </div>
        <div class="card-thumb" data-open-detail="${m.id}">
          ${
            m.question_img
              ? `<img src="/media/${encodeURI(m.question_img)}" loading="lazy" alt="错题 #${m.id}" />`
              : `<div class="muted">${escapeHtml((m.question_text || "无图").slice(0, 120))}</div>`
          }
        </div>
        <div class="card-foot" data-open-detail="${m.id}">
          <div style="display:flex;justify-content:space-between;gap:6px;font-size:12.5px;">
            <strong>${escapeHtml(m.chapter || "未填章节")}</strong>
            <span class="muted">下次复习: ${escapeHtml(m.due_date)}</span>
          </div>
          <div>
            ${m.error_reason ? `<span class="tag-chip" style="background:#fee2e2;color:#b91c1c;">${escapeHtml(m.error_reason)}</span>` : ""}
            ${(m.tags || []).slice(0, 3).map((t) => `<span class="tag-chip">${escapeHtml(t)}</span>`).join("")}
            ${m.ai_analysis ? '<span class="tag-chip" style="background:#ede9fe;color:#6d28d9;">已 AI 解析</span>' : ""}
          </div>
        </div>
      </div>`
    )
    .join("");
}

function updateSelectedCount() {
  $("#selected-count").textContent = String(state.selectedIds.size);
}

$("#mistake-grid").addEventListener("change", (e) => {
  if (!e.target.classList.contains("chk-mistake")) return;
  const id = Number(e.target.value);
  if (e.target.checked) state.selectedIds.add(id);
  else state.selectedIds.delete(id);
  updateSelectedCount();
});

$("#mistake-grid").addEventListener("click", (e) => {
  const trigger = e.target.closest("[data-open-detail]");
  if (trigger) openMistakeDetail(Number(trigger.dataset.openDetail));
});

$("#chk-select-all").addEventListener("change", (e) => {
  const checked = e.target.checked;
  state.selectedIds.clear();
  $$(".chk-mistake").forEach((chk) => {
    chk.checked = checked;
    if (checked) state.selectedIds.add(Number(chk.value));
  });
  updateSelectedCount();
});

["#filter-subject", "#filter-reason", "#filter-mastery"].forEach((s) =>
  $(s).addEventListener("change", loadMistakes)
);
$("#btn-filter-search").addEventListener("click", loadMistakes);
$("#filter-query").addEventListener("keydown", (e) => {
  if (e.key === "Enter") loadMistakes();
});

async function triggerPaperExport(kind) {
  const ids = Array.from(state.selectedIds);
  if (!ids.length) return showToast("请先勾选要组卷的错题", true);
  try {
    showToast("正在生成白底打印 PDF...");
    const resp = await apiFetch("/api/export/paper", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mistake_ids: ids,
        kind,
        title: $("#export-title").value.trim(),
      }),
    });
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = kind === "answers" ? "PDFWork_错题解析卷.pdf" : "PDFWork_错题重做卷.pdf";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
    showToast("PDF 已生成并开始下载");
  } catch (err) {
    showToast(err.message, true);
  }
}

$("#btn-export-questions").addEventListener("click", () => triggerPaperExport("questions"));
$("#btn-export-answers").addEventListener("click", () => triggerPaperExport("answers"));

/* ==================== Detail Modal & AI Chat ==================== */

async function openMistakeDetail(id) {
  try {
    const item = await apiFetch(`/api/mistakes/${id}`);
    state.currentMistake = item;
    $("#detail-subject-badge").textContent = item.subject_name;
    $("#detail-subject-badge").style.background = item.subject_color || "#2563eb";
    $("#detail-title").textContent = `错题 #${item.id}${item.chapter ? ` · ${item.chapter}` : ""}`;
    $("#detail-source-info").textContent = item.doc_title
      ? `来源：${item.doc_title}（第 ${(item.source_pages || []).join(",")} 页）`
      : "来源：粘贴截图 / 拍照";

    $("#detail-q-img").src = item.question_img ? `/media/${encodeURI(item.question_img)}` : "";
    if (item.answer_img) {
      $("#detail-a-img").src = `/media/${encodeURI(item.answer_img)}`;
      $("#detail-a-img-frame").classList.remove("hidden");
      $("#detail-no-a-hint").classList.add("hidden");
    } else {
      $("#detail-a-img-frame").classList.add("hidden");
      $("#detail-no-a-hint").classList.remove("hidden");
    }

    $("#detail-subject").value = String(item.subject_id);
    $("#detail-chapter").value = item.chapter || "";
    $("#detail-reason").value = item.error_reason || "";
    $("#detail-tags").value = (item.tags || []).join(", ");
    $("#detail-note").value = item.user_note || "";

    $("#detail-ai-status").textContent = "";
    renderMarkdownWithMath($("#detail-ai-md"), item.ai_analysis);
    renderChatMessages(item.messages || []);
    $("#detail-modal").classList.remove("hidden");
  } catch (err) {
    showToast(err.message, true);
  }
}

function renderChatMessages(msgs) {
  const box = $("#detail-chat-log");
  if (!msgs.length) {
    box.innerHTML = '<div class="muted">还没有追问记录。在下方输入你的疑问即可继续问 AI。</div>';
    return;
  }
  box.innerHTML = "";
  msgs.forEach((m) => {
    const div = document.createElement("div");
    div.className = `chat-bubble ${m.role}`;
    const body = document.createElement("div");
    body.className = "markdown-body";
    renderMarkdownWithMath(body, m.content);
    div.appendChild(body);
    if (m.model_used) {
      const tag = document.createElement("div");
      tag.className = "chat-model-tag";
      tag.textContent = `模型：${m.model_used}`;
      div.appendChild(tag);
    }
    box.appendChild(div);
  });
  box.scrollTop = box.scrollHeight;
}

$("#btn-detail-close").addEventListener("click", () => $("#detail-modal").classList.add("hidden"));
$("#detail-modal").addEventListener("click", (e) => {
  if (e.target === $("#detail-modal")) $("#detail-modal").classList.add("hidden");
});

$("#btn-detail-save-meta").addEventListener("click", async () => {
  if (!state.currentMistake) return;
  const tags = $("#detail-tags").value.replace(/，/g, ",").split(",").map((s) => s.trim()).filter(Boolean);
  try {
    const updated = await apiFetch(`/api/mistakes/${state.currentMistake.id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        subject_id: Number($("#detail-subject").value),
        chapter: $("#detail-chapter").value.trim(),
        error_reason: $("#detail-reason").value,
        tags,
        user_note: $("#detail-note").value.trim(),
      }),
    });
    state.currentMistake = { ...state.currentMistake, ...updated };
    await Promise.all([loadOverview(), loadMistakes()]);
    showToast("修改已保存");
  } catch (err) {
    showToast(err.message, true);
  }
});

$("#input-detail-answer-img").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file || !state.currentMistake) return;
  const fd = new FormData();
  fd.append("answer_file", file);
  fd.append("whiten", "true");
  try {
    const updated = await apiFetch(`/api/mistakes/${state.currentMistake.id}/attach-answer-image`, {
      method: "POST",
      body: fd,
    });
    state.currentMistake = { ...state.currentMistake, ...updated };
    $("#detail-a-img").src = `/media/${encodeURI(updated.answer_img)}?t=${Date.now()}`;
    $("#detail-a-img-frame").classList.remove("hidden");
    $("#detail-no-a-hint").classList.add("hidden");
    showToast("已绑定原书答案图");
  } catch (err) {
    showToast(err.message, true);
  } finally {
    e.target.value = "";
  }
});

$("#btn-detail-delete").addEventListener("click", async () => {
  if (!state.currentMistake) return;
  if (!confirm("确定永久删除这道错题及对应切图？")) return;
  await apiFetch(`/api/mistakes/${state.currentMistake.id}`, { method: "DELETE" });
  $("#detail-modal").classList.add("hidden");
  await Promise.all([loadOverview(), loadMistakes()]);
  showToast("已删除错题");
});

$("#btn-detail-ai-analyze").addEventListener("click", async () => {
  if (!state.currentMistake) return;
  const btn = $("#btn-detail-ai-analyze");
  btn.disabled = true;
  $("#detail-ai-status").textContent = "正在调用 AI 分析题目，请稍候...";
  try {
    const res = await apiFetch(`/api/mistakes/${state.currentMistake.id}/ai-analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ include_answer_img: true }),
    });
    state.currentMistake = { ...state.currentMistake, ...res.mistake };
    renderMarkdownWithMath($("#detail-ai-md"), res.mistake.ai_analysis);
    $("#detail-chapter").value = res.mistake.chapter || "";
    $("#detail-tags").value = (res.mistake.tags || []).join(", ");
    $("#detail-ai-status").textContent = `解析完成 · 模型：${res.model_used} (${res.used_vision ? "看图模式" : "文本模式"})`;
    await loadMistakes();
  } catch (err) {
    $("#detail-ai-status").textContent = "";
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
  }
});

$("#detail-chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.currentMistake) return;
  const input = $("#detail-chat-input");
  const q = input.value.trim();
  if (!q) return;

  input.disabled = true;
  try {
    const res = await apiFetch(`/api/mistakes/${state.currentMistake.id}/ai-chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: q,
        attach_image: $("#chk-chat-attach-img").checked,
      }),
    });
    input.value = "";
    state.currentMistake.messages = [
      ...(state.currentMistake.messages || []),
      res.user_message,
      res.assistant_message,
    ];
    renderChatMessages(state.currentMistake.messages);
  } catch (err) {
    showToast(err.message, true);
  } finally {
    input.disabled = false;
    input.focus();
  }
});

$("#btn-clear-chat").addEventListener("click", async () => {
  if (!state.currentMistake) return;
  await apiFetch(`/api/mistakes/${state.currentMistake.id}/ai-chat`, { method: "DELETE" });
  state.currentMistake.messages = [];
  renderChatMessages([]);
});

/* ==================== Tab 3: Spaced Repetition Review ==================== */

async function loadReviewQueue() {
  const sid = $("#review-subject").value;
  const url = sid ? `/api/review/due?subject_id=${sid}` : "/api/review/due";
  state.reviewQueue = await apiFetch(url);
  renderCurrentReviewCard();
}

function renderCurrentReviewCard() {
  $("#review-remaining").textContent = String(state.reviewQueue.length);
  if (!state.reviewQueue.length) {
    $("#review-card").classList.add("hidden");
    $("#review-empty").classList.remove("hidden");
    return;
  }
  $("#review-empty").classList.add("hidden");
  $("#review-card").classList.remove("hidden");
  $("#review-reveal-bar").classList.remove("hidden");
  $("#review-answer-area").classList.add("hidden");

  const item = state.reviewQueue[0];
  $("#review-meta").innerHTML = `
    <span class="pill" style="background:${escapeHtml(item.subject_color || "#2563eb")}">${escapeHtml(item.subject_name)}</span>
    <strong>${escapeHtml(item.chapter || "未填章节")}</strong>
    ${item.error_reason ? `<span class="tag-chip">${escapeHtml(item.error_reason)}</span>` : ""}
    ${masteryLabel(item.mastery)}
    <span class="muted">已复习 ${item.repetitions} 次 · 间隔 ${item.interval_days} 天</span>
  `;

  if (item.question_img) {
    $("#review-q-img").src = `/media/${encodeURI(item.question_img)}`;
    $("#review-q-img").classList.remove("hidden");
    $("#review-q-text").classList.add("hidden");
  } else {
    $("#review-q-img").classList.add("hidden");
    $("#review-q-text").textContent = item.question_text || "";
    $("#review-q-text").classList.remove("hidden");
  }

  if (item.answer_img) {
    $("#review-a-img").src = `/media/${encodeURI(item.answer_img)}`;
    $("#review-a-img-wrap").classList.remove("hidden");
  } else {
    $("#review-a-img-wrap").classList.add("hidden");
  }

  if (item.ai_analysis) {
    renderMarkdownWithMath($("#review-ai-md"), item.ai_analysis);
    $("#review-ai-wrap").classList.remove("hidden");
  } else {
    $("#review-ai-wrap").classList.add("hidden");
  }

  if (item.user_note) {
    $("#review-note-text").textContent = item.user_note;
    $("#review-note-wrap").classList.remove("hidden");
  } else {
    $("#review-note-wrap").classList.add("hidden");
  }
}

$("#btn-show-answer").addEventListener("click", () => {
  $("#review-reveal-bar").classList.add("hidden");
  $("#review-answer-area").classList.remove("hidden");
});

$$(".rating-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (!state.reviewQueue.length) return;
    const item = state.reviewQueue[0];
    const rating = btn.dataset.rating;
    try {
      const updated = await apiFetch(`/api/review/${item.id}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rating }),
      });
      state.reviewQueue.shift();
      renderCurrentReviewCard();
      await loadOverview();
      showToast(`已排期：下次复习 ${updated.due_date}（间隔 ${updated.interval_days} 天）`);
    } catch (err) {
      showToast(err.message, true);
    }
  });
});

$("#review-subject").addEventListener("change", loadReviewQueue);
$("#btn-refresh-review").addEventListener("click", loadReviewQueue);

/* ==================== Tab 4: Multi-Vendor AI Config & Settings ==================== */

async function loadAIConfig() {
  state.aiConfig = await apiFetch("/api/ai/config");
  const presets = state.aiConfig.presets || [];
  const psel = $("#preset-select");
  psel.innerHTML = presets
    .map((p) => `<option value="${escapeHtml(p.preset_id)}">${escapeHtml(p.name)} — ${escapeHtml(p.model)}</option>`)
    .join("");
  renderProviders();
}

function renderSlotSelectors() {
  const providers = state.aiConfig.providers || [];
  const visionProviders = providers.filter((p) => p.supports_vision);
  fillSelectOptions($("#slot-vision"), visionProviders.length ? visionProviders : providers, {
    emptyLabel: "未指定（自动回退）",
  });
  fillSelectOptions($("#slot-text"), providers, { emptyLabel: "未指定（自动回退视觉槽位）" });
  $("#slot-vision").value = state.aiConfig.vision_provider_id || "";
  $("#slot-text").value = state.aiConfig.text_provider_id || "";
}

function renderProviders() {
  renderSlotSelectors();
  const list = $("#provider-list");
  const providers = state.aiConfig.providers || [];
  if (!providers.length) {
    list.innerHTML = '<div class="empty-hint">尚未添加任何 AI 模型配置。请从上方下拉框选择一个常用厂商模板（或本地 Ollama）并填入 API Key。</div>';
    return;
  }

  list.innerHTML = providers
    .map(
      (p, idx) => `
      <div class="provider-card" data-pidx="${idx}">
        <div class="provider-card-head">
          <strong>${escapeHtml(p.name)}</strong>
          <div class="tool-group">
            <button class="btn btn-secondary btn-sm" data-test-provider="${escapeHtml(p.id)}">测试连接</button>
            <button class="btn btn-danger btn-sm" data-del-provider="${idx}">移除</button>
          </div>
        </div>
        <div class="provider-grid">
          <label><span>显示名称</span><input type="text" data-field="name" value="${escapeHtml(p.name)}" /></label>
          <label><span>模型名称 (Model)</span><input type="text" data-field="model" value="${escapeHtml(p.model)}" /></label>
          <label><span>接口地址 (Base URL)</span><input type="text" data-field="base_url" value="${escapeHtml(p.base_url)}" /></label>
          <label><span>API Key（留空/保留星号则不覆盖已存密钥）</span><input type="password" data-field="api_key" placeholder="${p.has_api_key ? escapeHtml(p.api_key) : "填入 API Key（本地 Ollama 可留空）"}" /></label>
          <label>
            <span>协议类型</span>
            <select data-field="protocol">
              <option value="openai" ${p.protocol === "openai" ? "selected" : ""}>OpenAI 兼容（DeepSeek/Qwen/GLM/Kimi/Gemini/Ollama）</option>
              <option value="anthropic" ${p.protocol === "anthropic" ? "selected" : ""}>Anthropic Claude 原生协议</option>
            </select>
          </label>
          <label class="checkbox-line" style="align-self:end;padding-bottom:6px;">
            <input type="checkbox" data-field="supports_vision" ${p.supports_vision ? "checked" : ""} />
            <span>支持多模态看图（公式 / 电路图）</span>
          </label>
        </div>
      </div>`
    )
    .join("");
}

function syncProvidersFromDOM() {
  $$("#provider-list .provider-card").forEach((card) => {
    const idx = Number(card.dataset.pidx);
    const p = state.aiConfig.providers[idx];
    if (!p) return;
    p.name = card.querySelector('[data-field="name"]').value.trim();
    p.model = card.querySelector('[data-field="model"]').value.trim();
    p.base_url = card.querySelector('[data-field="base_url"]').value.trim();
    const keyVal = card.querySelector('[data-field="api_key"]').value.trim();
    if (keyVal) p.api_key = keyVal;
    p.protocol = card.querySelector('[data-field="protocol"]').value;
    p.supports_vision = card.querySelector('[data-field="supports_vision"]').checked;
  });
  state.aiConfig.vision_provider_id = $("#slot-vision").value;
  state.aiConfig.text_provider_id = $("#slot-text").value;
}

$("#btn-add-preset").addEventListener("click", () => {
  syncProvidersFromDOM();
  const pid = $("#preset-select").value;
  const preset = (state.aiConfig.presets || []).find((x) => x.preset_id === pid);
  if (!preset) return;
  const newId = `${preset.preset_id}_${Date.now().toString(36).slice(-4)}`;
  state.aiConfig.providers.push({
    id: newId,
    name: preset.name,
    protocol: preset.protocol,
    base_url: preset.base_url,
    api_key: "",
    has_api_key: false,
    model: preset.model,
    supports_vision: preset.supports_vision,
    timeout: 120,
  });
  if (preset.supports_vision && !state.aiConfig.vision_provider_id) {
    state.aiConfig.vision_provider_id = newId;
  }
  if (!preset.supports_vision && !state.aiConfig.text_provider_id) {
    state.aiConfig.text_provider_id = newId;
  }
  renderProviders();
});

$("#btn-add-custom").addEventListener("click", () => {
  syncProvidersFromDOM();
  const newId = `custom_${Date.now().toString(36).slice(-4)}`;
  state.aiConfig.providers.push({
    id: newId,
    name: "自定义 OpenAI 兼容模型",
    protocol: "openai",
    base_url: "https://api.example.com/v1",
    api_key: "",
    has_api_key: false,
    model: "",
    supports_vision: true,
    timeout: 120,
  });
  renderProviders();
});

$("#provider-list").addEventListener("click", async (e) => {
  const del = e.target.closest("[data-del-provider]");
  if (del) {
    syncProvidersFromDOM();
    state.aiConfig.providers.splice(Number(del.dataset.delProvider), 1);
    renderProviders();
    return;
  }
  const test = e.target.closest("[data-test-provider]");
  if (test) {
    const pid = test.dataset.testProvider;
    test.disabled = true;
    test.textContent = "测试中...";
    try {
      // Auto-save before testing so newly typed key takes effect immediately
      await saveAIConfig(true);
      const res = await apiFetch("/api/ai/test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ provider_id: pid }),
      });
      showToast(`连接成功！延迟 ${res.elapsed_ms}ms · 回复：${res.reply}`);
    } catch (err) {
      showToast(`连接失败：${err.message}`, true);
    } finally {
      test.disabled = false;
      test.textContent = "测试连接";
    }
  }
});

async function saveAIConfig(silent = false) {
  syncProvidersFromDOM();
  state.aiConfig = await apiFetch("/api/ai/config", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      providers: state.aiConfig.providers,
      vision_provider_id: state.aiConfig.vision_provider_id,
      text_provider_id: state.aiConfig.text_provider_id,
    }),
  });
  renderProviders();
  if (!silent) showToast("AI 模型配置已保存");
}

$("#btn-save-ai-config").addEventListener("click", () => saveAIConfig(false));

$("#btn-add-subject").addEventListener("click", async () => {
  const name = $("#new-subject-name").value.trim();
  if (!name) return;
  try {
    await apiFetch("/api/subjects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, color: $("#new-subject-color").value }),
    });
    $("#new-subject-name").value = "";
    await loadOverview();
    showToast(`已添加科目「${name}」`);
  } catch (err) {
    showToast(err.message, true);
  }
});

$("#subject-manage-list").addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-del-subject]");
  if (!btn) return;
  try {
    await apiFetch(`/api/subjects/${btn.dataset.delSubject}`, { method: "DELETE" });
    await loadOverview();
    showToast("已删除科目");
  } catch (err) {
    showToast(err.message, true);
  }
});

$("#btn-save-reasons").addEventListener("click", async () => {
  const reasons = $("#textarea-error-reasons").value.split("\n").map((s) => s.trim()).filter(Boolean);
  try {
    await apiFetch("/api/settings/error-reasons", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reasons }),
    });
    await loadOverview();
    showToast("错因列表已保存");
  } catch (err) {
    showToast(err.message, true);
  }
});

// Boot
checkAuthAndBoot();
