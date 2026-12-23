const health = document.querySelector("#health");
const form = document.querySelector("#query-form");
const input = document.querySelector("#query-input");
const submitButton = document.querySelector("#submit-button");
const errorPanel = document.querySelector("#error-panel");
const answerMeta = document.querySelector("#answer-meta");
const answerText = document.querySelector("#answer-text");
const claimCount = document.querySelector("#claim-count");
const claims = document.querySelector("#claims");
const citationCount = document.querySelector("#citation-count");
const citations = document.querySelector("#citations");
const traceStatus = document.querySelector("#trace-status");
const traceMetrics = document.querySelector("#trace-metrics");
const candidateCount = document.querySelector("#candidate-count");
const traceHits = document.querySelector("#trace-hits");
const knowledgeBaseSelect = document.querySelector("#knowledge-base-select");
const knowledgeRefresh = document.querySelector("#knowledge-refresh");
const knowledgeName = document.querySelector("#knowledge-name");
const knowledgeDescription = document.querySelector("#knowledge-description");
const knowledgeCreateForm = document.querySelector("#knowledge-create-form");
const knowledgeCreateButton = document.querySelector("#knowledge-create-button");
const knowledgeManagementStatus = document.querySelector(
  "#knowledge-management-status",
);
const knowledgeDeleteButton = document.querySelector("#knowledge-delete-button");
const knowledgeDirectory = document.querySelector("#knowledge-directory");
const knowledgeImportButton = document.querySelector(
  "#knowledge-import-button",
);
const knowledgeImportTarget = document.querySelector("#knowledge-import-target");
const knowledgeImportStatus = document.querySelector(
  "#knowledge-import-status",
);
const knowledgeImportProgress = document.querySelector(
  "#knowledge-import-progress",
);
const knowledgeImportProgressTitle = document.querySelector(
  "#knowledge-import-progress-title",
);
const knowledgeImportJobStatus = document.querySelector(
  "#knowledge-import-job-status",
);
const knowledgeImportProgressTrack = document.querySelector(
  "#knowledge-import-progress-track",
);
const knowledgeImportProgressBar = document.querySelector(
  "#knowledge-import-progress-bar",
);
const knowledgeImportProgressText = document.querySelector(
  "#knowledge-import-progress-text",
);
const knowledgeImportJobError = document.querySelector(
  "#knowledge-import-job-error",
);
const knowledgeImportFailures = document.querySelector(
  "#knowledge-import-failures",
);
const knowledgeImportRetry = document.querySelector("#knowledge-import-retry");
const knowledgeDocumentStatus = document.querySelector(
  "#knowledge-document-status",
);
const knowledgeSummary = document.querySelector("#knowledge-summary");
const knowledgePreview = document.querySelector("#knowledge-preview");
const knowledgePagination = document.querySelector("#knowledge-pagination");
const documentsPrev = document.querySelector("#documents-prev");
const documentsNext = document.querySelector("#documents-next");
const documentsPageInfo = document.querySelector("#documents-page-info");
const answerProgress = document.querySelector("#answer-progress");
const answerProgressStatus = document.querySelector("#answer-progress-status");
const answerProgressStages = document.querySelector("#answer-progress-stages");
const documentDialog = document.querySelector("#document-dialog");
const documentDialogTitle = document.querySelector("#document-dialog-title");
const documentDialogMeta = document.querySelector("#document-dialog-meta");
const documentDialogClose = document.querySelector("#document-dialog-close");
const documentDialogStatus = document.querySelector("#document-dialog-status");
const documentReindexButton = document.querySelector(
  "#document-reindex-button",
);
const documentDeleteButton = document.querySelector(
  "#document-delete-button",
);
const documentContent = document.querySelector("#document-content");
const documentLocateInfo = document.querySelector("#document-locate-info");
const documentChunkCount = document.querySelector("#document-chunk-count");
const documentChunks = document.querySelector("#document-chunks");
const documentChunksMore = document.querySelector("#document-chunks-more");
const documentChunksInfo = document.querySelector("#document-chunks-info");
const documentChunksLoadMore = document.querySelector(
  "#document-chunks-load-more",
);
const confirmDialog = document.querySelector("#confirm-dialog");
const confirmDialogTitle = document.querySelector("#confirm-dialog-title");
const confirmDialogMessage = document.querySelector(
  "#confirm-dialog-message",
);
const confirmDialogConfirm = document.querySelector(
  "#confirm-dialog-confirm",
);
const confirmDialogCancel = document.querySelector("#confirm-dialog-cancel");

const ANSWER_EMPTY_TEXT = "提交问题后，这里显示带证据引用的回答。";
const DEFAULT_TOP_K = 5;
const DOCUMENTS_PAGE_SIZE = 10;
const CHUNK_PAGE_SIZE = 10;
const IMPORT_POLL_INTERVAL_MS = 700;
const IMPORT_MAX_CONSECUTIVE_POLL_ERRORS = 3;
const SUPPORTED_KNOWLEDGE_BASE_SUFFIXES = [
  ".md",
  ".markdown",
  ".txt",
  ".pdf",
  ".docx",
];
const KNOWLEDGE_BASE_NAME_PATTERN = /^[A-Za-z0-9][A-Za-z0-9_-]{1,61}[A-Za-z0-9]$/;
const IMPORT_TERMINAL_STATUSES = new Set([
  "completed",
  "partial",
  "failed",
  "interrupted",
]);
const IMPORT_RETRYABLE_STATUSES = new Set([
  "failed",
  "partial",
  "interrupted",
]);
const IMPORT_FAILURE_STATUSES = new Set([
  "failed",
  "error",
  "interrupted",
  "cancelled",
]);
// Backend file rows use "ok" for successful imports; these statuses are never
// failures even when they carry a message.
const IMPORT_NON_FAILURE_STATUSES = new Set([
  "ok",
  "succeeded",
  "success",
  "skipped",
  "pending",
  "queued",
  "running",
  "processing",
  "created",
]);
const STAGE_ORDER = [
  "queue",
  "retrieve",
  "embedding",
  "vector",
  "bm25",
  "merge",
  "rerank",
  "context",
  "gate",
  "generate",
  "validate",
  "persist",
];
const STAGE_LABELS = {
  queue: "排队",
  retrieve: "检索",
  embedding: "向量化",
  vector: "向量召回",
  bm25: "BM25",
  merge: "合并",
  rerank: "重排",
  context: "上下文",
  gate: "证据门控",
  generate: "生成",
  validate: "校验",
  persist: "保存",
};
const STAGE_STATUS_LABELS = {
  started: "进行中",
  completed: "完成",
  skipped: "跳过",
  failed: "失败",
};
const JOB_STATUS_LABELS = {
  queued: "排队中",
  running: "导入中",
  completed: "已完成",
  partial: "部分完成",
  failed: "失败",
  interrupted: "已中断",
};
const FILE_STATUS_LABELS = {
  succeeded: "成功",
  skipped: "跳过",
  failed: "失败",
  error: "错误",
  interrupted: "已中断",
  cancelled: "已取消",
  pending: "等待中",
  queued: "排队中",
  running: "处理中",
};

let currentCollection = "default";
let defaultCollection = "default";
let knowledgeBaseSummaries = [];

const previewState = {
  collection: null,
  mode: "documents",
  page: 1,
  pages: 1,
  total: 0,
  documents: [],
};
let previewGeneration = 0;
let previewController = null;
let previewLoading = false;

let answerGeneration = 0;
let activeAnswerController = null;
let answerCollection = null;
let answerProgressState = createEmptyProgressState();

let creatingKnowledgeBase = false;
let deletingKnowledgeBase = false;

const pendingDocumentDeletes = new Set();
const pendingDocumentReindexes = new Set();

const documentDialogState = {
  collection: null,
  documentId: null,
  sourceHint: "",
  document: null,
  content: "",
  chunks: [],
  visibleChunks: CHUNK_PAGE_SIZE,
  generation: 0,
  controller: null,
  loading: false,
  reindexing: false,
  deleting: false,
  highlight: null,
  locatedChunkId: null,
  locateSequence: 0,
};

const importState = {
  running: false,
  retrying: false,
  collection: null,
  job: null,
  jobId: null,
  mode: "job",
  pollGeneration: 0,
  pollController: null,
  ignoredCount: 0,
  legacyFiles: [],
};

let confirmDialogResolver = null;

/* ------------------------------------------------------------------ */
/* Generic helpers                                                     */
/* ------------------------------------------------------------------ */

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const error = new Error(
      await readErrorDetail(response, `HTTP ${response.status}`),
    );
    error.status = response.status;
    throw error;
  }
  return response.json();
}

async function readErrorDetail(response, fallback) {
  try {
    const payload = await response.json();
    return describeDetail(payload?.detail, fallback);
  } catch (_) {
    return fallback;
  }
}

function describeDetail(detail, fallback) {
  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail)) {
    const parts = detail
      .map((item) => {
        if (typeof item === "string") {
          return item;
        }
        if (item && typeof item === "object") {
          return item.msg || item.detail || item.message || safeJson(item);
        }
        return "";
      })
      .filter(Boolean);
    if (parts.length) {
      return parts.join("；");
    }
  }
  if (detail && typeof detail === "object") {
    return detail.message || detail.detail || safeJson(detail);
  }
  return fallback;
}

function safeJson(value) {
  try {
    return JSON.stringify(value);
  } catch (_) {
    return String(value);
  }
}

function element(tag, className = "", text = "") {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text) {
    node.textContent = text;
  }
  return node;
}

function replaceChildren(container, items, renderer) {
  container.replaceChildren(...items.map(renderer));
}

function createButton(label, className, onClick, ariaLabel = "") {
  const button = element("button", className, label);
  button.type = "button";
  if (ariaLabel) {
    button.setAttribute("aria-label", ariaLabel);
  }
  if (onClick) {
    button.addEventListener("click", onClick);
  }
  return button;
}

function setText(node, text) {
  if (node) {
    node.textContent = text || "";
  }
}

function toNonNegativeInt(value, fallback = 0) {
  const number = Number(value);
  return Number.isFinite(number) && number >= 0 ? Math.floor(number) : fallback;
}

function formatTracesPreserved(value) {
  // The API reports a boolean flag; older shapes may have returned a count.
  if (typeof value === "boolean") {
    return value ? "历史 Trace 保留" : "历史 Trace 未保留";
  }
  const count = Number(value);
  if (Number.isFinite(count) && count >= 0) {
    return `保留 ${count} 条历史 Trace`;
  }
  return "历史 Trace 保留";
}

function isAbortError(error) {
  return Boolean(
    error && (error.name === "AbortError" || error.code === 20),
  );
}

function createAbortError() {
  try {
    return new DOMException("Aborted", "AbortError");
  } catch (_) {
    const error = new Error("Aborted");
    error.name = "AbortError";
    return error;
  }
}

function wait(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(createAbortError());
      return;
    }
    const timer = setTimeout(() => {
      cleanup();
      resolve();
    }, ms);
    function cleanup() {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
    }
    function onAbort() {
      cleanup();
      reject(createAbortError());
    }
    signal?.addEventListener("abort", onAbort, {once: true});
  });
}

function isDialogOpen(dialog) {
  return Boolean(dialog && (dialog.open || dialog.hasAttribute("open")));
}

function openDialogElement(dialog) {
  if (!dialog) {
    return;
  }
  if (typeof dialog.showModal === "function") {
    if (!isDialogOpen(dialog)) {
      try {
        dialog.showModal();
      } catch (_) {
        dialog.setAttribute("open", "");
      }
    }
    return;
  }
  dialog.setAttribute("open", "");
}

function closeDialogElement(dialog) {
  if (!dialog) {
    return;
  }
  if (typeof dialog.close === "function") {
    try {
      if (dialog.open) {
        dialog.close();
      }
    } catch (_) {
      // Fall through to removing the open attribute.
    }
  }
  if (isDialogOpen(dialog)) {
    dialog.removeAttribute("open");
  }
}

function selectedCollection() {
  return (knowledgeBaseSelect.value || "").trim();
}

function findSummary(collection) {
  return (
    knowledgeBaseSummaries.find(
      (summary) => summary && summary.collection === collection,
    ) || null
  );
}

function showError(message) {
  errorPanel.hidden = !message;
  errorPanel.textContent = message || "";
}

function setLoading(loading) {
  submitButton.disabled = loading;
  submitButton.textContent = loading ? "处理中" : research.active() ? "开始研究" : "检索并回答";
}

/* ------------------------------------------------------------------ */
/* Health                                                              */
/* ------------------------------------------------------------------ */

async function loadHealth() {
  try {
    const response = await fetch("/api/v1/health");
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const payload = await response.json();
    health.textContent = `${payload.app} · ${payload.environment}`;
    health.className = "health ok";
  } catch (error) {
    health.textContent = "服务不可用";
    health.className = "health failed";
  }
}

/* ------------------------------------------------------------------ */
/* Answer progress                                                     */
/* ------------------------------------------------------------------ */

function createEmptyProgressState() {
  return {stages: new Map(), order: [], statusText: "正在连接回答服务…"};
}

function beginAnswerProgress() {
  answerProgressState = createEmptyProgressState();
  if (answerProgress) {
    answerProgress.hidden = false;
  }
  renderAnswerProgress();
}

function clearAnswerProgress() {
  answerProgressState = {stages: new Map(), order: [], statusText: ""};
  if (answerProgress) {
    answerProgress.hidden = true;
  }
  if (answerProgressStatus) {
    answerProgressStatus.textContent = "";
  }
  if (answerProgressStages) {
    answerProgressStages.replaceChildren();
  }
}

function setAnswerProgressStatus(text) {
  answerProgressState.statusText = text || "";
  if (answerProgressStatus) {
    answerProgressStatus.textContent = text || "";
  }
}

function updateAnswerProgress(event) {
  if (
    !event ||
    typeof event !== "object" ||
    (event.type !== undefined && event.type !== "stage") ||
    typeof event.stage !== "string" ||
    !event.stage
  ) {
    return;
  }
  if (!answerProgressState.stages.has(event.stage)) {
    answerProgressState.order.push(event.stage);
  }
  answerProgressState.stages.set(event.stage, event);
  const label = STAGE_LABELS[event.stage] || event.stage;
  const status = String(event.status || "");
  if (status === "started") {
    answerProgressState.statusText = `正在进行：${label}`;
  } else if (status === "completed") {
    answerProgressState.statusText = `${label}完成`;
  } else if (status === "skipped") {
    answerProgressState.statusText = `${label}已跳过`;
  } else if (status === "failed") {
    answerProgressState.statusText = `${label}失败`;
  } else {
    answerProgressState.statusText = `阶段：${label}`;
  }
  renderAnswerProgress();
}

function renderAnswerProgress() {
  if (!answerProgress) {
    return;
  }
  answerProgress.hidden = false;
  if (answerProgressStatus) {
    answerProgressStatus.textContent =
      answerProgressState.statusText || "正在连接回答服务…";
  }
  if (!answerProgressStages) {
    return;
  }
  const ordered = [...answerProgressState.order].sort((left, right) => {
    return stageRank(left) - stageRank(right);
  });
  answerProgressStages.replaceChildren(
    ...ordered.map((stage) =>
      renderStageChip(stage, answerProgressState.stages.get(stage)),
    ),
  );
}

function stageRank(stage) {
  const index = STAGE_ORDER.indexOf(stage);
  if (index !== -1) {
    return index;
  }
  return STAGE_ORDER.length + answerProgressState.order.indexOf(stage);
}

function renderStageChip(stage, event) {
  const status = String(event?.status || "started");
  const label = STAGE_LABELS[stage] || stage;
  const statusLabel = STAGE_STATUS_LABELS[status] || status;
  const item = element("li", `stage-chip ${status}`);
  item.dataset.stage = stage;
  item.dataset.status = status;
  item.append(
    element("span", "stage-chip-label", label),
    element("span", "stage-chip-state", statusLabel),
  );
  const elapsed = Number(event?.elapsed_ms);
  if (Number.isFinite(elapsed) && elapsed >= 0) {
    item.append(element("span", "stage-chip-elapsed", `${Math.round(elapsed)} ms`));
  }
  item.setAttribute("aria-label", `${label}：${statusLabel}`);
  return item;
}

/* ------------------------------------------------------------------ */
/* Q&A: SSE with validated answer, JSON fallback, trace               */
/* ------------------------------------------------------------------ */

function isCurrentAnswer(generation) {
  return generation === answerGeneration;
}

function isValidatedAnswer(payload) {
  return Boolean(
    payload &&
      typeof payload === "object" &&
      typeof payload.answer_id === "string" &&
      payload.answer_id &&
      typeof payload.answer === "string" &&
      typeof payload.trace_id === "string" &&
      payload.trace_id &&
      Array.isArray(payload.claims) &&
      Array.isArray(payload.citations),
  );
}

function invalidateAnswerRequests() {
  answerGeneration += 1;
  if (activeAnswerController) {
    const controller = activeAnswerController;
    activeAnswerController = null;
    controller.abort();
  }
  setLoading(false);
}

function resetAnswerResult() {
  answerMeta.textContent = "";
  answerText.textContent = ANSWER_EMPTY_TEXT;
  answerText.classList.add("empty-state");
  claims.replaceChildren();
  citations.replaceChildren();
  claimCount.textContent = "0";
  citationCount.textContent = "0";
  traceStatus.textContent = "等待请求";
  traceMetrics.replaceChildren();
  traceHits.replaceChildren();
  candidateCount.textContent = "0";
  answerCollection = null;
  clearAnswerProgress();
}

function cancelAnswerForCollectionChange() {
  research.reset();
  invalidateAnswerRequests();
  resetAnswerResult();
  showError("");
}

function dispatchSseBlock(rawBlock, consumeEvent) {
  let eventName = "message";
  const dataLines = [];
  for (const rawLine of String(rawBlock).split("\n")) {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    if (!line || line.startsWith(":")) {
      continue;
    }
    const colonIndex = line.indexOf(":");
    const field = colonIndex === -1 ? line : line.slice(0, colonIndex);
    let value = colonIndex === -1 ? "" : line.slice(colonIndex + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      eventName = value.trim() || "message";
    } else if (field === "data") {
      dataLines.push(value);
    }
    // `id`, `retry`, and unknown fields are ignored.
  }
  if (!dataLines.length && eventName === "message") {
    return;
  }
  consumeEvent(eventName, dataLines.join("\n"));
}

async function requestFallbackAnswer(payload, {generation, signal}) {
  if (!isCurrentAnswer(generation)) {
    throw createAbortError();
  }
  setAnswerProgressStatus("流式接口不可用，正在同步生成回答…");
  let response;
  try {
    response = await fetch("/api/v1/answer", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (error) {
    if (isAbortError(error) || !isCurrentAnswer(generation)) {
      throw createAbortError();
    }
    throw new Error(`无法连接回答服务：${error.message}`);
  }
  if (!response.ok) {
    throw new Error(await readErrorDetail(response, `HTTP ${response.status}`));
  }
  let data;
  try {
    data = await response.json();
  } catch (_) {
    throw new Error("回答服务返回了无法解析的响应");
  }
  if (!isValidatedAnswer(data)) {
    throw new Error("回答服务返回了无效的答案负载");
  }
  if (!isCurrentAnswer(generation)) {
    throw createAbortError();
  }
  answerCollection = payload.collection;
  renderAnswer(data);
  return data;
}

async function requestStreamingAnswer(payload, {generation, signal}) {
  const headers = {
    "Content-Type": "application/json",
    Accept: "text/event-stream",
  };
  let validatedAnswer = null;
  let receivedError = null;
  let cancelled = false;
  let skipFallback = false;
  let fallbackInProgress = false;

  async function useFallback(message) {
    fallbackInProgress = true;
    if (message) {
      setAnswerProgressStatus(message);
    }
    return requestFallbackAnswer(payload, {generation, signal});
  }

  try {
    let response;
    try {
      response = await fetch("/api/v1/answer/stream", {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
        signal,
      });
    } catch (error) {
      if (isAbortError(error) || !isCurrentAnswer(generation)) {
        throw error;
      }
      return await useFallback("流式连接失败，正在改用同步回答…");
    }

    if (!response.ok) {
      if ([404, 405, 501].includes(response.status)) {
        return await useFallback("流式接口不可用，正在改用同步回答…");
      }
      if (response.status >= 500) {
        return await useFallback("流式接口异常，正在改用同步回答…");
      }
      skipFallback = true;
      throw new Error(
        await readErrorDetail(response, `HTTP ${response.status}`),
      );
    }

    const contentType = (
      response.headers.get("content-type") || ""
    ).toLowerCase();
    if (!contentType.includes("text/event-stream")) {
      let jsonPayload = null;
      try {
        jsonPayload = await response.json();
      } catch (_) {
        jsonPayload = null;
      }
      if (isValidatedAnswer(jsonPayload)) {
        if (!isCurrentAnswer(generation)) {
          throw createAbortError();
        }
        answerCollection = payload.collection;
        renderAnswer(jsonPayload);
        return jsonPayload;
      }
      return await useFallback("流式响应格式异常，正在改用同步回答…");
    }

    const reader = response.body?.getReader?.();
    if (!reader) {
      return await useFallback("流式响应不可读，正在改用同步回答…");
    }

    const decoder = new TextDecoder();
    let buffer = "";
    let streamValidationFailed = false;
    let doneReceived = false;

    const consumeEvent = (eventName, dataText) => {
      if (!isCurrentAnswer(generation)) {
        return;
      }
      let data = null;
      if (dataText) {
        try {
          data = JSON.parse(dataText);
        } catch (_) {
          data = null;
        }
      }
      if (eventName === "progress") {
        if (data && typeof data === "object") {
          updateAnswerProgress(data);
        }
        return;
      }
      if (eventName === "answer") {
        // Only a complete, validated AnswerResponse may ever be rendered.
        if (isValidatedAnswer(data)) {
          if (!validatedAnswer) {
            validatedAnswer = data;
            answerCollection = payload.collection;
            renderAnswer(data);
            setAnswerProgressStatus("回答已通过校验，正在完成…");
          }
        } else if (!validatedAnswer) {
          // Remember that the stream violated the contract, then fall back
          // to the validated JSON endpoint instead of rendering raw text.
          streamValidationFailed = true;
        }
        return;
      }
      if (eventName === "error") {
        receivedError = new Error(
          describeDetail(data?.detail, "回答生成失败"),
        );
        setAnswerProgressStatus("回答生成失败");
        return;
      }
      if (eventName === "done") {
        doneReceived = true;
        cancelled = Boolean(data?.cancelled);
        return;
      }
      // Unknown event names are ignored; partial text is never rendered.
    };

    const processBuffer = (flush = false) => {
      let separatorMatch = /\r?\n\r?\n/.exec(buffer);
      while (separatorMatch !== null) {
        const rawBlock = buffer.slice(0, separatorMatch.index);
        buffer = buffer.slice(
          separatorMatch.index + separatorMatch[0].length,
        );
        dispatchSseBlock(rawBlock, consumeEvent);
        separatorMatch = /\r?\n\r?\n/.exec(buffer);
      }
      if (flush && buffer.trim()) {
        dispatchSseBlock(buffer, consumeEvent);
        buffer = "";
      }
    };

    while (true) {
      const {done, value} = await reader.read();
      if (value) {
        buffer += decoder.decode(value, {stream: true});
      }
      if (done) {
        buffer += decoder.decode();
      }
      processBuffer(false);
      if (doneReceived) {
        // The done event ends the stream; do not wait for the server to close
        // the connection (the answer/error events precede done).
        try {
          await reader.cancel();
        } catch (_) {
          // The stream may already be closed.
        }
        break;
      }
      if (done) {
        processBuffer(true);
        break;
      }
    }

    if (validatedAnswer) {
      return validatedAnswer;
    }
    if (receivedError) {
      skipFallback = true;
      throw receivedError;
    }
    if (cancelled) {
      skipFallback = true;
      const cancelError = new Error("请求已取消");
      cancelError.cancelled = true;
      throw cancelError;
    }
    if (streamValidationFailed) {
      return await useFallback("流式回答未通过校验，正在改用同步回答…");
    }
    return await useFallback("未收到最终回答，正在改用同步回答…");
  } catch (error) {
    if (isAbortError(error) || !isCurrentAnswer(generation)) {
      throw error;
    }
    if (fallbackInProgress) {
      throw error;
    }
    if (!validatedAnswer && !receivedError && !skipFallback) {
      return await useFallback("流式连接中断，正在改用同步回答…");
    }
    if (receivedError && !validatedAnswer) {
      throw receivedError;
    }
    if (!validatedAnswer) {
      throw error;
    }
    // A validated answer was already rendered; ignore trailing stream errors.
    return validatedAnswer;
  } finally {
    if (isCurrentAnswer(generation)) {
      clearAnswerProgress();
    }
  }
}

async function loadTraceForAnswer(traceId, generation) {
  if (!traceId) {
    return;
  }
  traceStatus.textContent = "加载 Trace…";
  for (let attempt = 0; attempt < 2; attempt += 1) {
    if (!isCurrentAnswer(generation)) {
      return;
    }
    try {
      const trace = await requestJson(
        `/api/v1/traces/${encodeURIComponent(traceId)}`,
      );
      if (!isCurrentAnswer(generation)) {
        return;
      }
      renderTrace(trace);
      return;
    } catch (error) {
      if (!isCurrentAnswer(generation)) {
        return;
      }
      if (error.status === 404 && attempt === 0) {
        await wait(400);
        continue;
      }
      traceStatus.textContent = "Trace 加载失败";
      showError(`Trace 加载失败：${error.message}`);
      return;
    }
  }
}

async function submitQuery(event) {
  event.preventDefault();
  const query = input.value.trim();
  if (!query) {
    return;
  }

  if (research.active()) return research.submit(query, currentCollection);
  invalidateAnswerRequests();
  const generation = answerGeneration;
  const collection = currentCollection;
  const controller = new AbortController();
  activeAnswerController = controller;

  resetAnswerResult();
  setLoading(true);
  showError("");
  beginAnswerProgress();

  try {
    const answer = await requestStreamingAnswer(
      {query, collection, top_k: DEFAULT_TOP_K},
      {generation, signal: controller.signal},
    );
    if (!isCurrentAnswer(generation)) {
      return;
    }
    if (!isValidatedAnswer(answer)) {
      throw new Error("回答未通过校验");
    }
    await loadTraceForAnswer(answer.trace_id, generation);
  } catch (error) {
    if (!isCurrentAnswer(generation) || isAbortError(error)) {
      return;
    }
    if (error && error.cancelled) {
      showError("回答请求已取消，可重新提交问题。");
      traceStatus.textContent = "已取消";
    } else {
      showError(`回答失败：${error.message}`);
      traceStatus.textContent = "请求失败";
    }
  } finally {
    if (isCurrentAnswer(generation)) {
      clearAnswerProgress();
      setLoading(false);
      if (activeAnswerController === controller) {
        activeAnswerController = null;
      }
    }
  }
}

/* ------------------------------------------------------------------ */
/* Answer rendering                                                    */
/* ------------------------------------------------------------------ */

function renderAnswer(payload) {
  const claimsList = Array.isArray(payload.claims) ? payload.claims : [];
  const citationsList = Array.isArray(payload.citations)
    ? payload.citations
    : [];
  const latency = Number(payload.latency_ms);
  const latencyText = Number.isFinite(latency)
    ? `${Math.round(latency)} ms`
    : "延迟未知";
  const tokenTotal = Number(payload.token_usage?.total_tokens ?? 0);
  answerMeta.textContent =
    `${payload.model || "未知模型"} · ${latencyText} · ` +
    `${Number.isFinite(tokenTotal) ? tokenTotal : 0} tokens`;
  answerText.textContent = payload.answer;
  answerText.classList.remove("empty-state");

  replaceChildren(claims, claimsList, renderClaim);
  replaceChildren(citations, citationsList, renderCitation);
  claimCount.textContent = String(claimsList.length);
  citationCount.textContent = String(citationsList.length);
}

function renderClaim(claim) {
  const item = element("div", "claim-item");
  const supportStatus = claim.support_status || "unsupported";
  const status = element(
    "span",
    `status ${supportStatus}`,
    supportStatus === "supported" ? "已支持" : "未支持",
  );
  const body = element("div");
  body.append(element("p", "claim-text", String(claim.text ?? "")));

  const evidenceLinks = Array.isArray(claim.evidence) ? claim.evidence : [];
  if (evidenceLinks.length) {
    const evidence = element(
      "p",
      "citation-meta",
      `证据：${evidenceLinks.map((link) => link.citation_id).join("、")}`,
    );
    body.append(evidence);
  }

  item.append(status, body);
  return item;
}

function renderCitation(citation) {
  const item = element("div", "citation-item");
  const headingPath = Array.isArray(citation.heading_path)
    ? citation.heading_path.join(" > ")
    : "";
  item.append(
    element(
      "p",
      "trace-title",
      `[${citation.citation_id || ""}] ${citation.source || ""}`,
    ),
    element("p", "citation-meta", headingPath || "未命名章节"),
    element("blockquote", "citation-quote", String(citation.quote ?? "")),
  );

  if (citation.chunk_id) {
    const actions = element("div", "citation-actions");
    const statusNode = element("span", "citation-locate-status muted");
    statusNode.setAttribute("role", "status");
    statusNode.setAttribute("aria-live", "polite");
    const locateButton = createButton(
      "定位原文",
      "secondary-button small-button citation-locate",
      () =>
        locateCitation(
          citation,
          answerCollection || currentCollection,
          locateButton,
          statusNode,
        ),
      `定位引用 ${citation.citation_id || ""} 的原文`,
    );
    locateButton.dataset.chunkId = String(citation.chunk_id);
    actions.append(locateButton, statusNode);
    item.append(actions);
  }
  return item;
}

function renderTrace(trace) {
  const candidateHits = Array.isArray(trace.candidate_hits)
    ? trace.candidate_hits
    : [];
  const selectedHits = Array.isArray(trace.selected_hits)
    ? trace.selected_hits
    : [];
  const traceCitations = Array.isArray(trace.citations) ? trace.citations : [];
  const traceClaims = Array.isArray(trace.claims) ? trace.claims : [];
  const traceErrors = Array.isArray(trace.errors) ? trace.errors : [];

  traceStatus.textContent = trace.trace_id || "Trace";
  setMetrics([
    ["重排候选", candidateHits.length],
    ["选中", selectedHits.length],
    ["引用", traceCitations.length],
    ["Claim", traceClaims.length],
    ["Token", trace.token_usage?.total_tokens ?? 0],
    ["成本", `¥${(trace.token_usage?.estimated_cost ?? 0).toFixed(5)}`],
    ["延迟", `${Math.round(trace.latency_ms ?? 0)} ms`],
    ["错误", traceErrors.length],
  ]);

  candidateCount.textContent = String(candidateHits.length);
  replaceChildren(traceHits, candidateHits, renderTraceHit);
}

function renderTraceHit(hit) {
  const item = element("li", "trace-item");
  const source = hit.metadata?.source || "unknown";
  const headingPath = Array.isArray(hit.chunk?.heading_path)
    ? hit.chunk.heading_path.join(" > ")
    : "";
  const score = Number(hit.score);
  item.append(
    element(
      "div",
      "trace-rank",
      `#${hit.rank} · ${Number.isFinite(score) ? score.toFixed(3) : "—"}`,
    ),
    element("div", "trace-title", String(source)),
    element("div", "citation-meta", headingPath || "未命名章节"),
  );
  return item;
}

function setMetrics(rows) {
  traceMetrics.replaceChildren();
  for (const [label, value] of rows) {
    traceMetrics.append(
      element("dt", "", label),
      element("dd", "", String(value)),
    );
  }
}

/* ------------------------------------------------------------------ */
/* Knowledge base list, create, switch, delete                         */
/* ------------------------------------------------------------------ */

function setManagementStatus(message, tone = "") {
  if (!knowledgeManagementStatus) {
    return;
  }
  knowledgeManagementStatus.textContent = message || "";
  knowledgeManagementStatus.className = tone
    ? `knowledge-status ${tone}`
    : "knowledge-status";
}

function setDocumentStatus(message, tone = "") {
  if (!knowledgeDocumentStatus) {
    return;
  }
  knowledgeDocumentStatus.textContent = message || "";
  knowledgeDocumentStatus.className = tone ? `muted ${tone}` : "muted";
}

function updateKnowledgeImportTarget() {
  setText(knowledgeImportTarget, selectedCollection() || "未选择");
}

function updateKnowledgeSummaryFromCache(collection) {
  const summary = findSummary(collection);
  if (summary) {
    knowledgeSummary.textContent =
      `${summary.document_count} 个文档 · ${summary.chunk_count} 个片段`;
  } else {
    knowledgeSummary.textContent = "加载中";
  }
}

function updateKnowledgeBaseOptions(selected, {applyValue = true} = {}) {
  knowledgeBaseSelect.replaceChildren(
    ...knowledgeBaseSummaries.map((summary) => {
      const option = document.createElement("option");
      option.value = summary.collection;
      option.textContent = `${summary.collection} (${summary.document_count})`;
      if (applyValue && summary.collection === selected) {
        option.selected = true;
      }
      return option;
    }),
  );
  if (applyValue) {
    knowledgeBaseSelect.value = selected;
  }
}

function chooseCollection(preferred, summaries, fallbackDefault) {
  const names = new Set(summaries.map((summary) => summary.collection));
  if (preferred && names.has(preferred)) {
    return preferred;
  }
  if (fallbackDefault && names.has(fallbackDefault)) {
    return fallbackDefault;
  }
  return summaries[0]?.collection || fallbackDefault || "default";
}

function syncBusyStates() {
  const importBusy = importState.running || importState.retrying;
  const hasSelection = Boolean(selectedCollection());
  knowledgeImportButton.disabled = importBusy || !hasSelection;
  knowledgeImportButton.textContent = importBusy
    ? "导入中…"
    : "选择目录并导入";
  knowledgeCreateButton.disabled = creatingKnowledgeBase || deletingKnowledgeBase;
  knowledgeCreateButton.textContent = creatingKnowledgeBase
    ? "创建中…"
    : "新建知识库";
  const defaultSelected = currentCollection === "default";
  knowledgeDeleteButton.disabled =
    deletingKnowledgeBase ||
    creatingKnowledgeBase ||
    !hasSelection ||
    defaultSelected ||
    (importBusy && importState.collection === currentCollection);
  knowledgeDeleteButton.textContent = deletingKnowledgeBase
    ? "删除中…"
    : "删除当前库";
  knowledgeDeleteButton.title = defaultSelected
    ? "默认知识库不可删除；请新建知识库后再删除"
    : "删除当前知识库（需确认）";
  knowledgeRefresh.disabled = previewLoading;
  knowledgeRefresh.textContent = previewLoading ? "刷新中" : "刷新";
  knowledgeImportRetry.disabled = importBusy;
}

async function loadKnowledgeBases(
  preferredCollection = currentCollection,
  options = {},
) {
  const {reloadPreview = true, page = 1} = options;
  try {
    const payload = await requestJson("/api/v1/knowledge-bases");
    let summaries = Array.isArray(payload.knowledge_bases)
      ? payload.knowledge_bases
      : [];
    defaultCollection = payload.default_collection || "default";
    if (!summaries.length) {
      summaries = [
        {
          collection: defaultCollection,
          document_count: 0,
          chunk_count: 0,
        },
      ];
    }
    knowledgeBaseSummaries = summaries;
    const previousCollection = currentCollection;
    const collection = chooseCollection(
      preferredCollection,
      summaries,
      defaultCollection,
    );
    // Keep the previous select value until the preview for the new selection
    // has rendered; this avoids exposing a "selected" KB with stale loading
    // state to keyboard users and browser automation.
    updateKnowledgeBaseOptions(collection, {applyValue: false});
    currentCollection = collection;
    updateKnowledgeImportTarget();

    if (previousCollection !== collection) {
      cancelAnswerForCollectionChange();
      closeDocumentDialog();
      setDocumentStatus("");
      renderImportState();
    }
    if (reloadPreview) {
      await loadKnowledgePreview(collection, {page});
    } else {
      updateKnowledgeSummaryFromCache(collection);
    }
    knowledgeBaseSelect.value = collection;
    updateKnowledgeImportTarget();
    syncBusyStates();
  } catch (error) {
    knowledgeSummary.textContent = "加载失败";
    showError(`知识库列表加载失败：${error.message}`);
    updateKnowledgeImportTarget();
    syncBusyStates();
  }
}

async function refreshKnowledgeBaseOptionsOnly() {
  try {
    const payload = await requestJson("/api/v1/knowledge-bases");
    const summaries = Array.isArray(payload.knowledge_bases)
      ? payload.knowledge_bases
      : [];
    if (!summaries.length) {
      return;
    }
    if (!summaries.some((summary) => summary.collection === currentCollection)) {
      return;
    }
    knowledgeBaseSummaries = summaries;
    defaultCollection = payload.default_collection || defaultCollection;
    updateKnowledgeBaseOptions(currentCollection);
    updateKnowledgeSummaryFromCache(currentCollection);
    updateKnowledgeImportTarget();
  } catch (_) {
    // Updating cached counts is best-effort; keep the current list on failure.
  }
}

async function switchCollection(collection) {
  if (!collection || collection === currentCollection) {
    return;
  }
  currentCollection = collection;
  setManagementStatus("");
  setDocumentStatus("");
  showError("");
  cancelAnswerForCollectionChange();
  closeDocumentDialog();
  updateKnowledgeImportTarget();
  renderImportState();
  updateKnowledgeSummaryFromCache(collection);
  await loadKnowledgePreview(collection, {page: 1});
}

async function createKnowledgeBase(event) {
  event.preventDefault();
  if (creatingKnowledgeBase) {
    return;
  }
  const name = knowledgeName.value.trim();
  const description = knowledgeDescription.value.trim();
  if (!KNOWLEDGE_BASE_NAME_PATTERN.test(name)) {
    const message =
      "知识库名称需为 3-63 个 ASCII 字母、数字、下划线或连字符，且首尾为字母或数字。";
    setManagementStatus(message, "error");
    showError(message);
    knowledgeName.focus();
    return;
  }

  creatingKnowledgeBase = true;
  syncBusyStates();
  showError("");
  setManagementStatus(`正在创建知识库「${name}」…`);
  try {
    const body = {collection: name};
    if (description) {
      body.description = description;
    }
    const result = await requestJson("/api/v1/knowledge-bases", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(body),
    });
    const created = result?.collection || name;
    knowledgeName.value = "";
    knowledgeDescription.value = "";
    setManagementStatus(`已创建知识库「${created}」，已切换为当前知识库。`, "success");
    await loadKnowledgeBases(created, {page: 1});
  } catch (error) {
    const message =
      error.status === 409
        ? `知识库「${name}」已存在，请直接切换或使用其他名称。`
        : `创建知识库失败：${error.message}`;
    setManagementStatus(message, "error");
    showError(message);
  } finally {
    creatingKnowledgeBase = false;
    syncBusyStates();
  }
}

async function deleteCurrentKnowledgeBase() {
  if (deletingKnowledgeBase) {
    return;
  }
  const collection = selectedCollection() || currentCollection;
  if (!collection) {
    showError("请先选择要删除的知识库。");
    return;
  }
  if (collection === "default") {
    const message = "默认知识库不可删除；请新建知识库后再删除。";
    setManagementStatus(message, "error");
    showError(message);
    return;
  }
  const summary = findSummary(collection);
  const countsText = summary
    ? `将移除 ${summary.document_count} 个文档、${summary.chunk_count} 个片段`
    : "将移除该知识库中的文档与片段";
  const confirmed = await askForConfirmation({
    title: `删除知识库「${collection}」`,
    message:
      `确定删除知识库「${collection}」吗？${countsText}；` +
      "历史 Trace 会保留，此操作不可撤销。是否确认删除？",
    confirmLabel: "确认删除知识库",
  });
  if (!confirmed) {
    return;
  }

  deletingKnowledgeBase = true;
  syncBusyStates();
  showError("");
  setManagementStatus(`正在删除知识库「${collection}」…`);
  try {
    const result = await requestJson(
      `/api/v1/knowledge-bases/${encodeURIComponent(collection)}?confirm=true`,
      {method: "DELETE"},
    );
    const removedDocuments = toNonNegativeInt(result?.documents_removed, 0);
    const removedChunks = toNonNegativeInt(result?.chunks_removed, 0);
    const removedVectors = toNonNegativeInt(result?.vectors_removed, 0);
    const tracesText = formatTracesPreserved(result?.traces_preserved);
    const finalStatus =
      `已删除知识库「${collection}」：移除 ${removedDocuments} 个文档、` +
      `${removedChunks} 个片段、${removedVectors} 个向量；${tracesText}。`;
    setManagementStatus(finalStatus, "success");
    if (currentCollection === collection) {
      cancelAnswerForCollectionChange();
      closeDocumentDialog();
      await loadKnowledgeBases(defaultCollection, {page: 1});
    } else {
      // The user switched to another knowledge base while the request was
      // in flight; only refresh the list counts and keep their selection.
      await refreshKnowledgeBaseOptionsOnly();
      setDocumentStatus("");
    }
  } catch (error) {
    const message = `删除知识库失败：${error.message}`;
    setManagementStatus(message, "error");
    showError(message);
  } finally {
    deletingKnowledgeBase = false;
    syncBusyStates();
  }
}

/* ------------------------------------------------------------------ */
/* Knowledge preview / paginated document list                         */
/* ------------------------------------------------------------------ */

function isCurrentPreview(generation) {
  return generation === previewGeneration;
}

function invalidatePreviewRequests() {
  previewGeneration += 1;
  if (previewController) {
    const controller = previewController;
    previewController = null;
    controller.abort();
  }
}

function hidePagination() {
  if (knowledgePagination) {
    knowledgePagination.hidden = true;
  }
}

function updatePaginationControls(page, pages, total) {
  documentsPageInfo.textContent =
    `第 ${page} / ${pages} 页 · 共 ${total} 个文档`;
  documentsPrev.disabled = page <= 1;
  documentsNext.disabled = page >= pages;
  documentsPrev.setAttribute("aria-label", `上一页（当前第 ${page} 页）`);
  documentsNext.setAttribute("aria-label", `下一页（当前第 ${page} 页）`);
}

function isLegacyPreviewPayload(payload) {
  if (!payload || typeof payload !== "object") {
    return true;
  }
  if (
    payload.page !== undefined ||
    payload.pages !== undefined ||
    payload.total !== undefined
  ) {
    return false;
  }
  const documents = Array.isArray(payload.documents) ? payload.documents : [];
  if (
    documents.some(
      (documentItem) =>
        documentItem &&
        (documentItem.version !== undefined ||
          documentItem.is_active !== undefined ||
          documentItem.logical_path !== undefined ||
          documentItem.sha256 !== undefined),
    )
  ) {
    return false;
  }
  return (
    payload.document_count !== undefined ||
    payload.documents_truncated !== undefined ||
    Array.isArray(payload.documents)
  );
}

function renderKnowledgePreview(payload, context = {}) {
  const collection =
    payload?.collection ||
    context.collection ||
    previewState.collection ||
    currentCollection;
  const legacy = isLegacyPreviewPayload(payload);
  const documents = Array.isArray(payload?.documents) ? payload.documents : [];
  const total = legacy
    ? toNonNegativeInt(payload?.document_count, documents.length)
    : toNonNegativeInt(payload?.total, documents.length);
  const pages = legacy
    ? 1
    : Math.max(
        1,
        toNonNegativeInt(
          payload?.pages,
          Math.ceil(total / DOCUMENTS_PAGE_SIZE) || 1,
        ),
      );
  const page = legacy
    ? 1
    : Math.max(1, toNonNegativeInt(payload?.page, previewState.page || 1));
  const truncated = toNonNegativeInt(payload?.documents_truncated, 0);

  previewState.collection = collection;
  previewState.mode = legacy ? "legacy" : "documents";
  previewState.documents = documents;
  previewState.page = page;
  previewState.pages = pages;
  previewState.total = total;

  const summary = findSummary(collection);
  let chunkCount = null;
  if (legacy) {
    chunkCount = toNonNegativeInt(payload?.chunk_count, 0);
  } else if (summary && toNonNegativeInt(summary.document_count, -1) === total) {
    chunkCount = toNonNegativeInt(summary.chunk_count, 0);
  }
  knowledgeSummary.textContent =
    chunkCount === null
      ? `${total} 个文档`
      : `${total} 个文档 · ${chunkCount} 个片段`;

  if (!documents.length) {
    const emptyText = legacy
      ? "当前知识库没有已索引的文档。"
      : "当前知识库没有生效中的文档。可先新建知识库并导入本地目录。";
    knowledgePreview.replaceChildren(
      element("p", "muted knowledge-empty", emptyText),
    );
    if (legacy) {
      hidePagination();
    } else {
      updatePaginationControls(page, pages, total);
      knowledgePagination.hidden = false;
    }
    return;
  }

  if (legacy) {
    const nodes = documents.map((documentPreview, index) =>
      renderKnowledgeDocument(documentPreview, index),
    );
    if (truncated > 0) {
      nodes.push(
        element(
          "p",
          "muted knowledge-empty",
          `另有 ${truncated} 个文档未展开。`,
        ),
      );
    }
    knowledgePreview.replaceChildren(...nodes);
    hidePagination();
    return;
  }

  knowledgePreview.replaceChildren(
    ...documents.map((documentItem) => renderDocumentRow(documentItem)),
  );
  updatePaginationControls(page, pages, total);
  knowledgePagination.hidden = false;
}

async function loadKnowledgePreview(collection, {page} = {}) {
  const requestedPage = Math.max(1, toNonNegativeInt(page, 1) || 1);
  invalidatePreviewRequests();
  const generation = previewGeneration;
  const controller = new AbortController();
  previewController = controller;
  previewState.collection = collection;
  previewState.page = requestedPage;
  previewLoading = true;
  syncBusyStates();
  knowledgeSummary.textContent = "加载中";
  knowledgePreview.replaceChildren(
    element("p", "muted knowledge-empty", "正在读取当前知识库…"),
  );
  hidePagination();
  setDocumentStatus("");

  try {
    let mode = "documents";
    let payload = null;
    try {
      payload = await requestJson(
        `/api/v1/knowledge-bases/${encodeURIComponent(collection)}/documents` +
          `?page=${requestedPage}&page_size=${DOCUMENTS_PAGE_SIZE}` +
          "&include_inactive=false",
        {signal: controller.signal},
      );
    } catch (error) {
      if (isAbortError(error) || !isCurrentPreview(generation)) {
        return;
      }
      if ([404, 405, 501].includes(error.status)) {
        mode = "legacy";
        payload = await requestJson(
          `/api/v1/knowledge-bases/${encodeURIComponent(collection)}/preview`,
          {signal: controller.signal},
        );
      } else {
        throw error;
      }
    }
    if (!isCurrentPreview(generation) || collection !== currentCollection) {
      return;
    }
    if (mode === "documents") {
      const documents = Array.isArray(payload?.documents)
        ? payload.documents
        : [];
      const total = toNonNegativeInt(payload?.total, documents.length);
      const pages = Math.max(
        1,
        toNonNegativeInt(
          payload?.pages,
          Math.ceil(total / DOCUMENTS_PAGE_SIZE) || 1,
        ),
      );
      const actualPage = Math.max(
        1,
        toNonNegativeInt(payload?.page, requestedPage) || requestedPage,
      );
      if (!documents.length && actualPage > 1 && actualPage > pages) {
        // The current page no longer exists (for example after a deletion).
        return await loadKnowledgePreview(collection, {page: pages});
      }
      if (!documents.length && actualPage === 1) {
        // A legacy Chroma-only collection has no SQLite mapping yet, so the
        // new list endpoint can legitimately return an empty page. Probe the
        // old preview shape before declaring the knowledge base empty.
        let legacyPayload = null;
        try {
          legacyPayload = await requestJson(
            `/api/v1/knowledge-bases/${encodeURIComponent(collection)}/preview`,
            {signal: controller.signal},
          );
        } catch (legacyError) {
          if (isAbortError(legacyError) || !isCurrentPreview(generation)) {
            return;
          }
          legacyPayload = null;
        }
        if (!isCurrentPreview(generation) || collection !== currentCollection) {
          return;
        }
        if (
          legacyPayload &&
          Array.isArray(legacyPayload.documents) &&
          legacyPayload.documents.length
        ) {
          renderKnowledgePreview(legacyPayload, {collection});
          return;
        }
      }
    }
    renderKnowledgePreview(payload, {collection});
  } catch (error) {
    if (isAbortError(error) || !isCurrentPreview(generation)) {
      return;
    }
    if (collection !== currentCollection) {
      return;
    }
    knowledgeSummary.textContent = "加载失败";
    knowledgePreview.replaceChildren(
      element(
        "p",
        "muted knowledge-empty",
        "知识库文档加载失败，请点击刷新重试。",
      ),
    );
    hidePagination();
    setDocumentStatus(`加载失败：${error.message}`, "error");
    showError(`知识库预览失败：${error.message}`);
  } finally {
    if (isCurrentPreview(generation)) {
      previewLoading = false;
      if (previewController === controller) {
        previewController = null;
      }
      syncBusyStates();
    }
  }
}

function formatDateTime(value) {
  if (!value) {
    return "";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return String(value);
  }
  try {
    return date.toLocaleString("zh-CN", {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch (_) {
    return date.toISOString();
  }
}

function renderDocumentRow(documentItem) {
  const collection = previewState.collection || currentCollection;
  const documentId = String(documentItem?.document_id || "");
  const source = String(
    documentItem?.source ||
      documentItem?.logical_path ||
      documentId ||
      "未命名文档",
  );
  const active = documentItem?.is_active !== false;
  const row = element("article", "document-row");
  row.dataset.documentId = documentId;
  if (!active) {
    row.classList.add("inactive");
  }

  const main = element("div", "document-row-main");
  const head = element("div", "document-row-head");
  const openButton = createButton(
    source,
    "link-button document-open",
    () =>
      openDocument(documentId, {
        collection,
        sourceHint: source,
      }),
    `查看文档 ${source} 的全文与 Chunks`,
  );
  openButton.title = "查看文档全文与 Chunks";
  openButton.dataset.documentId = documentId;
  head.append(
    openButton,
    element("span", `badge ${active ? "active" : "inactive"}`, active ? "生效中" : "未生效"),
  );
  main.append(head);

  if (documentItem?.title && documentItem.title !== source) {
    main.append(element("p", "document-title", String(documentItem.title)));
  }
  if (documentItem?.logical_path && documentItem.logical_path !== source) {
    main.append(
      element("p", "document-path", `路径：${documentItem.logical_path}`),
    );
  }

  const metaParts = [];
  if (documentItem?.version !== undefined && documentItem?.version !== null) {
    metaParts.push(`v${documentItem.version}`);
  }
  if (documentItem?.chunk_count !== undefined) {
    metaParts.push(`${documentItem.chunk_count} 个片段`);
  }
  if (documentItem?.mime_type) {
    metaParts.push(String(documentItem.mime_type));
  }
  if (documentItem?.updated_at) {
    metaParts.push(`更新于 ${formatDateTime(documentItem.updated_at)}`);
  }
  if (metaParts.length) {
    main.append(element("p", "document-meta", metaParts.join(" · ")));
  }

  const actions = element("div", "document-row-actions");
  const reindexButton = createButton("重索引", "secondary-button small-button", () =>
    reindexDocument(documentId, {
      collection,
      sourceHint: source,
      triggerButton: reindexButton,
    }),
  );
  const deleteButton = createButton("删除", "danger-button small-button", () =>
    deleteDocument(documentId, {
      collection,
      sourceHint: source,
      triggerButton: deleteButton,
    }),
  );
  actions.append(
    createButton("查看", "secondary-button small-button", () =>
      openDocument(documentId, {collection, sourceHint: source}),
    ),
    reindexButton,
    deleteButton,
  );

  row.append(main, actions);
  return row;
}

function renderKnowledgeDocument(documentPreview, index) {
  const item = element("details", "knowledge-document");
  item.open = index === 0;
  const summary = element("summary", "knowledge-document-summary");
  const chunks = Array.isArray(documentPreview?.chunks)
    ? documentPreview.chunks
    : [];
  summary.append(
    element(
      "span",
      "knowledge-document-source",
      String(
        documentPreview?.source ||
          documentPreview?.document_id ||
          "未知文档",
      ),
    ),
    element(
      "span",
      "count",
      String(
        documentPreview?.chunk_count !== undefined
          ? documentPreview.chunk_count
          : chunks.length,
      ),
    ),
  );
  item.append(summary);

  if (documentPreview?.title) {
    item.append(
      element("p", "knowledge-document-title", String(documentPreview.title)),
    );
  }
  if (!chunks.length) {
    item.append(
      element("p", "muted knowledge-empty", "该文档没有预览片段。"),
    );
  }
  for (const chunk of chunks) {
    const chunkPanel = element("div", "knowledge-chunk");
    const chunkMeta = element("p", "citation-meta");
    const headingPath =
      Array.isArray(chunk?.heading_path) && chunk.heading_path.length
        ? chunk.heading_path.join(" > ")
        : "未命名章节";
    chunkMeta.append(
      element(
        "span",
        "knowledge-chunk-id",
        `chunk_id: ${chunk?.chunk_id || "（缺失）"}`,
      ),
      document.createTextNode(" · "),
      document.createTextNode(headingPath),
    );
    chunkPanel.append(
      chunkMeta,
      element("blockquote", "citation-quote", String(chunk?.text ?? "")),
    );
    item.append(chunkPanel);
  }
  return item;
}

/* ------------------------------------------------------------------ */
/* Document dialog: detail, chunks, locate, reindex, delete            */
/* ------------------------------------------------------------------ */

function setDocumentDialogStatus(message, tone = "") {
  if (!documentDialogStatus) {
    return;
  }
  documentDialogStatus.textContent = message || "";
  documentDialogStatus.className = tone
    ? `muted document-dialog-status ${tone}`
    : "muted document-dialog-status";
}

function isDocumentDialogFor(collection, documentId) {
  return (
    isDialogOpen(documentDialog) &&
    documentDialogState.collection === collection &&
    documentDialogState.documentId === documentId
  );
}

function syncDocumentDialogButtons() {
  const busy =
    documentDialogState.loading ||
    documentDialogState.reindexing ||
    documentDialogState.deleting;
  const hasDocument = Boolean(documentDialogState.documentId);
  documentReindexButton.disabled = busy || !hasDocument;
  documentDeleteButton.disabled = busy || !hasDocument;
  documentChunksLoadMore.disabled = busy;
  documentReindexButton.textContent = documentDialogState.reindexing
    ? "重索引中…"
    : "重索引";
  documentDeleteButton.textContent = documentDialogState.deleting
    ? "删除中…"
    : "删除文档";
}

function resetDocumentDialogState() {
  documentDialogState.collection = null;
  documentDialogState.documentId = null;
  documentDialogState.sourceHint = "";
  documentDialogState.document = null;
  documentDialogState.content = "";
  documentDialogState.chunks = [];
  documentDialogState.visibleChunks = CHUNK_PAGE_SIZE;
  documentDialogState.loading = false;
  documentDialogState.reindexing = false;
  documentDialogState.deleting = false;
  documentDialogState.highlight = null;
  documentDialogState.locatedChunkId = null;
  documentDialogTitle.textContent = "文档详情";
  documentDialogMeta.textContent = "";
  setDocumentDialogStatus("");
  documentLocateInfo.textContent = "";
  documentContent.replaceChildren();
  documentChunkCount.textContent = "0";
  documentChunks.replaceChildren();
  documentChunksMore.hidden = true;
  documentChunksInfo.textContent = "";
  syncDocumentDialogButtons();
}

function cleanupDocumentDialogAfterClose() {
  documentDialogState.generation += 1;
  if (documentDialogState.controller) {
    const controller = documentDialogState.controller;
    documentDialogState.controller = null;
    controller.abort();
  }
  documentDialogState.locateSequence += 1;
  resetDocumentDialogState();
}

function closeDocumentDialog() {
  closeDialogElement(documentDialog);
  cleanupDocumentDialogAfterClose();
}

function findPreviewDocument(documentId) {
  const documents = Array.isArray(previewState.documents)
    ? previewState.documents
    : [];
  return documents.find((item) => item && item.document_id === documentId) || null;
}

function formatLocation(location, chunk) {
  const parts = [];
  if (location && typeof location === "object") {
    const kind = String(location.kind || "").toLowerCase();
    if (
      (kind === "pdf_page" || kind === "page") &&
      location.page !== undefined &&
      location.page !== null
    ) {
      parts.push(`PDF 第 ${location.page} 页`);
    } else if (
      (kind === "docx_paragraph" || kind === "paragraph") &&
      location.paragraph !== undefined &&
      location.paragraph !== null
    ) {
      parts.push(`DOCX 段落 ${location.paragraph}`);
    } else if (
      Array.isArray(location.pages) &&
      location.pages.length
    ) {
      parts.push(`PDF 第 ${location.pages.join("、")} 页`);
    } else if (
      Array.isArray(location.paragraphs) &&
      location.paragraphs.length
    ) {
      parts.push(`DOCX 段落 ${location.paragraphs.join("、")}`);
    } else if (kind && kind !== "text" && kind !== "plain_text") {
      parts.push(kind);
    }
    if (
      location.start_char !== undefined &&
      location.start_char !== null &&
      location.end_char !== undefined &&
      location.end_char !== null
    ) {
      parts.push(`字符 ${location.start_char}–${location.end_char}`);
    }
  }
  if (chunk && Array.isArray(chunk.heading_path) && chunk.heading_path.length) {
    parts.push(chunk.heading_path.join(" > "));
  } else if (
    !parts.length &&
    chunk &&
    chunk.start_char !== undefined &&
    chunk.end_char !== undefined
  ) {
    parts.push(`字符 ${chunk.start_char}–${chunk.end_char}`);
  }
  return parts.join(" · ");
}

function resolveHighlightRange(content, location, chunk) {
  const text = String(content ?? "");
  if (!text) {
    return null;
  }
  const candidates = [];
  const pushCandidate = (start, end) => {
    if (start === undefined || start === null || end === undefined || end === null) {
      return;
    }
    const numericStart = Number(start);
    const numericEnd = Number(end);
    if (
      Number.isInteger(numericStart) &&
      Number.isInteger(numericEnd) &&
      numericStart >= 0 &&
      numericEnd > numericStart &&
      numericEnd <= text.length
    ) {
      candidates.push([numericStart, numericEnd]);
    }
  };
  if (location && typeof location === "object") {
    pushCandidate(location.start_char, location.end_char);
  }
  if (chunk && typeof chunk === "object") {
    pushCandidate(chunk.start_char, chunk.end_char);
    for (const searchText of [chunk.text, chunk.quote]) {
      if (typeof searchText === "string" && searchText) {
        const index = text.indexOf(searchText);
        if (index >= 0) {
          candidates.push([index, index + searchText.length]);
          break;
        }
      }
    }
  }
  return candidates.length ? candidates[0] : null;
}

function scrollHighlightIntoView() {
  const run = () => {
    const mark = documentContent.querySelector(".chunk-highlight");
    if (mark && typeof mark.scrollIntoView === "function") {
      try {
        mark.scrollIntoView({block: "center", inline: "nearest"});
      } catch (_) {
        mark.scrollIntoView();
      }
    }
  };
  if (typeof requestAnimationFrame === "function") {
    requestAnimationFrame(run);
  } else {
    run();
  }
}

function renderDocumentContent() {
  const content = documentDialogState.content;
  if (!content) {
    const emptyText = documentDialogState.loading
      ? "正在加载原文内容…"
      : "该文档没有可展示的原文内容（或详情接口暂不可用）。";
    documentContent.replaceChildren(
      element("p", "muted knowledge-empty", emptyText),
    );
    documentLocateInfo.textContent = "";
    return;
  }
  const highlight = documentDialogState.highlight;
  if (!highlight) {
    documentContent.textContent = content;
    documentLocateInfo.textContent = "";
    return;
  }
  const before = content.slice(0, highlight.start);
  const middle = content.slice(highlight.start, highlight.end);
  const after = content.slice(highlight.end);
  const mark = element("mark", "chunk-highlight", middle);
  mark.id = "document-located-chunk";
  documentContent.replaceChildren(
    document.createTextNode(before),
    mark,
    document.createTextNode(after),
  );
  documentLocateInfo.textContent = highlight.label || "已定位并高亮片段";
  scrollHighlightIntoView();
}

function renderDocumentChunk(chunk, index) {
  const item = element("article", "document-chunk");
  if (
    documentDialogState.highlight &&
    documentDialogState.highlight.chunkId &&
    documentDialogState.highlight.chunkId === chunk?.chunk_id
  ) {
    item.classList.add("is-located");
  }
  if (documentDialogState.locatedChunkId && documentDialogState.locatedChunkId === chunk?.chunk_id) {
    item.classList.add("is-located");
  }
  const head = element("div", "document-chunk-head");
  const ordinal = Number(chunk?.ordinal);
  head.append(
    element(
      "span",
      "chunk-ordinal",
      `#${Number.isFinite(ordinal) ? ordinal : index}`,
    ),
    element("code", "chunk-id", String(chunk?.chunk_id || "（缺失 chunk_id）")),
  );
  const headingPath =
    Array.isArray(chunk?.heading_path) && chunk.heading_path.length
      ? chunk.heading_path.join(" > ")
      : "";
  if (headingPath) {
    head.append(element("span", "chunk-heading muted", headingPath));
  }
  if (chunk?.start_char !== undefined && chunk?.end_char !== undefined) {
    head.append(
      element(
        "span",
        "chunk-offsets muted",
        `字符 ${chunk.start_char}–${chunk.end_char}`,
      ),
    );
  }
  const locateButton = createButton(
    "定位原文",
    "secondary-button small-button chunk-locate-button",
    () => locateDocumentChunk(chunk, locateButton),
    `定位 Chunk ${chunk?.chunk_id || ""} 到原文`,
  );
  locateButton.dataset.chunkId = String(chunk?.chunk_id || "");
  locateButton.disabled = documentDialogState.loading;
  head.append(locateButton);
  item.append(
    head,
    element("blockquote", "citation-quote", String(chunk?.text ?? "")),
  );
  return item;
}

function renderDocumentChunks() {
  const chunks = documentDialogState.chunks;
  documentChunkCount.textContent = String(chunks.length);
  const visible = chunks.slice(0, documentDialogState.visibleChunks);
  if (!chunks.length) {
    documentChunks.replaceChildren(
      element(
        "p",
        "muted knowledge-empty",
        documentDialogState.loading
          ? "正在加载 Chunks…"
          : "该文档没有可展示的 Chunks。",
      ),
    );
    documentChunksMore.hidden = true;
    return;
  }
  documentChunks.replaceChildren(
    ...visible.map((chunk, index) => renderDocumentChunk(chunk, index)),
  );
  const remaining = chunks.length - visible.length;
  documentChunksMore.hidden = remaining <= 0;
  if (remaining > 0) {
    documentChunksLoadMore.textContent = `加载更多 Chunks（剩余 ${remaining} 个）`;
    documentChunksInfo.textContent = `已显示 ${visible.length} / ${chunks.length}`;
  } else {
    documentChunksLoadMore.textContent = "加载更多 Chunks";
    documentChunksInfo.textContent = `已显示全部 ${chunks.length} 个 Chunks`;
  }
}

function renderDocumentDialog() {
  const doc = documentDialogState.document || {};
  const source = String(
    doc.source ||
      doc.logical_path ||
      documentDialogState.sourceHint ||
      "文档详情",
  );
  documentDialogTitle.textContent = source;
  const metaParts = [];
  if (documentDialogState.documentId) {
    metaParts.push(`ID：${documentDialogState.documentId}`);
  }
  if (doc.version !== undefined && doc.version !== null) {
    metaParts.push(`v${doc.version}`);
  }
  if (doc.chunk_count !== undefined) {
    metaParts.push(`${doc.chunk_count} 个片段`);
  }
  if (doc.mime_type) {
    metaParts.push(String(doc.mime_type));
  }
  if (doc.is_active !== undefined) {
    metaParts.push(doc.is_active ? "生效中" : "未生效");
  }
  if (doc.sha256) {
    metaParts.push(`sha256 ${String(doc.sha256).slice(0, 12)}…`);
  }
  const metaText = metaParts.join(" · ");
  documentDialogMeta.textContent =
    doc.title && doc.title !== source
      ? `${doc.title} · ${metaText}`
      : metaText;

  renderDocumentContent();
  renderDocumentChunks();
  syncDocumentDialogButtons();
}

async function loadDocumentIntoDialog(
  documentId,
  {collection = currentCollection, sourceHint = "", locatePayload = null} = {},
) {
  const targetCollection = collection || currentCollection;
  documentDialogState.generation += 1;
  const generation = documentDialogState.generation;
  if (documentDialogState.controller) {
    const previous = documentDialogState.controller;
    documentDialogState.controller = null;
    previous.abort();
  }
  const controller = new AbortController();
  documentDialogState.controller = controller;

  documentDialogState.collection = targetCollection;
  documentDialogState.documentId = documentId;
  documentDialogState.sourceHint =
    sourceHint || locatePayload?.document?.source || documentId;
  documentDialogState.document = locatePayload?.document || {
    document_id: documentId,
    source: documentDialogState.sourceHint,
  };
  documentDialogState.content =
    typeof locatePayload?.content === "string" ? locatePayload.content : "";
  documentDialogState.chunks = locatePayload?.chunk
    ? [locatePayload.chunk]
    : [];
  documentDialogState.visibleChunks = CHUNK_PAGE_SIZE;
  documentDialogState.highlight = null;
  documentDialogState.locatedChunkId = null;
  documentDialogState.loading = true;
  setDocumentDialogStatus("正在加载文档详情…");
  renderDocumentDialog();

  if (locatePayload) {
    applyLocateHighlight(locatePayload, {
      chunkFallback: locatePayload.chunk || null,
      statusMessage: "正在加载文档详情…",
      tone: "",
    });
  }

  let detail = null;
  let detailError = null;
  try {
    detail = await requestJson(
      `/api/v1/knowledge-bases/${encodeURIComponent(targetCollection)}` +
        `/documents/${encodeURIComponent(documentId)}`,
      {signal: controller.signal},
    );
  } catch (error) {
    if (isAbortError(error) || generation !== documentDialogState.generation) {
      return false;
    }
    detailError = error;
  }
  if (generation !== documentDialogState.generation) {
    return false;
  }
  documentDialogState.loading = false;

  if (detail) {
    const doc =
      detail.document && typeof detail.document === "object"
        ? detail.document
        : documentDialogState.document;
    documentDialogState.document = doc;
    if (
      typeof detail.content === "string" &&
      (!locatePayload || !documentDialogState.content)
    ) {
      documentDialogState.content = detail.content;
    }
    if (Array.isArray(detail.chunks)) {
      documentDialogState.chunks = detail.chunks;
    }
    if (!locatePayload) {
      documentDialogState.highlight = null;
    }
    renderDocumentDialog();
    if (locatePayload) {
      applyLocateHighlight(locatePayload, {
        chunkFallback: locatePayload.chunk || null,
        statusMessage: `已定位 Chunk ${locatePayload.chunk?.chunk_id || ""} 并高亮原文。`,
      });
    } else {
      setDocumentDialogStatus(
        `已加载文档：${documentDialogState.chunks.length} 个 Chunks。`,
      );
    }
    syncDocumentDialogButtons();
    return true;
  }

  const previewDocument = findPreviewDocument(documentId);
  if (locatePayload) {
    if (
      previewDocument &&
      Array.isArray(previewDocument.chunks) &&
      previewDocument.chunks.length
    ) {
      documentDialogState.chunks = previewDocument.chunks;
    }
    renderDocumentDialog();
    applyLocateHighlight(locatePayload, {
      chunkFallback: locatePayload.chunk || null,
      statusMessage:
        `已定位并高亮原文；文档详情接口不可用（${detailError?.message || "未知错误"}）。`,
      tone: "error",
    });
    syncDocumentDialogButtons();
    return true;
  }

  if (
    previewDocument &&
    Array.isArray(previewDocument.chunks) &&
    previewDocument.chunks.length
  ) {
    documentDialogState.document = previewDocument;
    documentDialogState.content = "";
    documentDialogState.chunks = previewDocument.chunks;
    documentDialogState.visibleChunks = CHUNK_PAGE_SIZE;
    documentDialogState.highlight = null;
    renderDocumentDialog();
    setDocumentDialogStatus(
      `文档详情加载失败（${detailError?.message || "未知错误"}），已回退显示预览片段。`,
      "error",
    );
    syncDocumentDialogButtons();
    return true;
  }

  documentDialogState.document = locatePayload?.document || {
    document_id: documentId,
    source: documentDialogState.sourceHint,
  };
  documentDialogState.chunks = [];
  documentDialogState.content = "";
  documentDialogState.highlight = null;
  renderDocumentDialog();
  setDocumentDialogStatus(
    `文档详情加载失败：${detailError?.message || "未知错误"}`,
    "error",
  );
  syncDocumentDialogButtons();
  return false;
}

async function openDocument(documentId, options = {}) {
  if (!documentId) {
    showError("缺少文档 ID，无法打开文档详情。");
    return false;
  }
  if (!isDialogOpen(documentDialog)) {
    openDialogElement(documentDialog);
  }
  return loadDocumentIntoDialog(documentId, options);
}

function applyLocateHighlight(
  locatePayload,
  {chunkFallback = null, statusMessage = "", tone = ""} = {},
) {
  const payloadContent =
    typeof locatePayload?.content === "string" && locatePayload.content
      ? locatePayload.content
      : documentDialogState.content;
  const chunk = locatePayload?.chunk || chunkFallback || {};
  const location =
    locatePayload?.location && typeof locatePayload.location === "object"
      ? locatePayload.location
      : null;
  if (payloadContent) {
    documentDialogState.content = payloadContent;
  }
  const chunkId = String(chunk?.chunk_id || "");
  const range = resolveHighlightRange(
    documentDialogState.content,
    location,
    chunk,
  );
  documentDialogState.locatedChunkId = chunkId || null;
  if (range) {
    const locationText = formatLocation(location, chunk);
    documentDialogState.highlight = {
      start: range[0],
      end: range[1],
      chunkId,
      label: locationText
        ? `已定位并高亮：${locationText}`
        : "已定位并高亮选中片段",
    };
  } else {
    documentDialogState.highlight = null;
  }
  const chunkIndex = documentDialogState.chunks.findIndex(
    (item) => item && item.chunk_id === chunkId,
  );
  if (chunkIndex >= 0 && chunkIndex >= documentDialogState.visibleChunks) {
    documentDialogState.visibleChunks = chunkIndex + 1;
  }
  renderDocumentContent();
  renderDocumentChunks();
  if (range) {
    setDocumentDialogStatus(
      statusMessage || `已定位 Chunk ${chunkId} 并高亮原文。`,
      tone || "success",
    );
  } else {
    setDocumentDialogStatus(
      statusMessage || "定位成功，但未能在原文中确定高亮区间。",
      tone || "error",
    );
  }
}

async function locateDocumentChunk(chunk, button) {
  const collection = documentDialogState.collection;
  const documentId = documentDialogState.documentId;
  if (!collection || !chunk?.chunk_id) {
    setDocumentDialogStatus("该 Chunk 缺少 chunk_id，无法定位。", "error");
    return;
  }
  if (button) {
    button.disabled = true;
    button.textContent = "定位中…";
  }
  const token = ++documentDialogState.locateSequence;
  setDocumentDialogStatus(`正在定位 Chunk ${chunk.chunk_id}…`);
  try {
    const locatePayload = await requestJson(
      `/api/v1/knowledge-bases/${encodeURIComponent(collection)}` +
        `/chunks/${encodeURIComponent(chunk.chunk_id)}/locate`,
    );
    if (
      token !== documentDialogState.locateSequence ||
      collection !== documentDialogState.collection ||
      (documentId && documentId !== documentDialogState.documentId) ||
      !isDialogOpen(documentDialog)
    ) {
      return;
    }
    await applyLocateHighlight(locatePayload, {
      chunkFallback: chunk,
      statusMessage: `已定位 Chunk ${chunk.chunk_id} 并高亮原文。`,
    });
  } catch (error) {
    if (
      token !== documentDialogState.locateSequence ||
      collection !== documentDialogState.collection ||
      !isDialogOpen(documentDialog)
    ) {
      return;
    }
    // Fall back to local offsets so an unavailable locate endpoint does not
    // break an already-loaded document view.
    const localRange = resolveHighlightRange(
      documentDialogState.content,
      null,
      chunk,
    );
    if (localRange) {
      documentDialogState.locatedChunkId = String(chunk.chunk_id);
      documentDialogState.highlight = {
        start: localRange[0],
        end: localRange[1],
        chunkId: String(chunk.chunk_id),
        label: "定位接口不可用，已按本地偏移高亮",
      };
      renderDocumentContent();
      renderDocumentChunks();
      setDocumentDialogStatus(
        `定位接口不可用（${error.message}），已按本地内容高亮。`,
        "error",
      );
    } else {
      setDocumentDialogStatus(`定位失败：${error.message}`, "error");
    }
  } finally {
    if (button && button.isConnected) {
      button.disabled = false;
      button.textContent = "定位原文";
    }
  }
}

async function openLocatedDocument(
  locatePayload,
  collection,
  {chunkFallback = null} = {},
) {
  const documentPayload =
    locatePayload?.document && typeof locatePayload.document === "object"
      ? locatePayload.document
      : {};
  const documentId = String(
    documentPayload.document_id || chunkFallback?.document_id || "",
  );
  const sourceHint = String(
    documentPayload.source ||
      documentPayload.logical_path ||
      documentPayload.title ||
      chunkFallback?.source ||
      "定位原文",
  );
  if (!documentId) {
    openDialogElement(documentDialog);
    documentDialogState.generation += 1;
    if (documentDialogState.controller) {
      const previous = documentDialogState.controller;
      documentDialogState.controller = null;
      previous.abort();
    }
    documentDialogState.collection = collection;
    documentDialogState.documentId = "";
    documentDialogState.sourceHint = sourceHint;
    documentDialogState.document = documentPayload;
    documentDialogState.content =
      typeof locatePayload?.content === "string" ? locatePayload.content : "";
    documentDialogState.chunks = locatePayload?.chunk
      ? [locatePayload.chunk]
      : [];
    documentDialogState.visibleChunks = CHUNK_PAGE_SIZE;
    documentDialogState.loading = false;
    documentDialogState.highlight = null;
    documentDialogState.locatedChunkId = null;
    setDocumentDialogStatus("");
    renderDocumentDialog();
    await applyLocateHighlight(locatePayload, {
      chunkFallback,
      statusMessage:
        "已定位引用并高亮原文（缺少文档 ID，无法加载全部 Chunks）。",
      tone: "error",
    });
    syncDocumentDialogButtons();
    return;
  }
  await openDocument(documentId, {collection, sourceHint, locatePayload});
}

async function locateCitation(citation, collection, button, statusNode) {
  const chunkId = citation?.chunk_id;
  if (!chunkId) {
    if (statusNode) {
      statusNode.textContent = "该引用缺少 chunk_id，无法定位原文。";
      statusNode.className = "citation-locate-status error";
    }
    return;
  }
  if (button) {
    button.disabled = true;
    button.textContent = "定位中…";
  }
  if (statusNode) {
    statusNode.textContent = "正在定位原文…";
    statusNode.className = "citation-locate-status muted";
  }
  try {
    const locatePayload = await requestJson(
      `/api/v1/knowledge-bases/${encodeURIComponent(collection)}` +
        `/chunks/${encodeURIComponent(chunkId)}/locate`,
    );
    if (statusNode) {
      statusNode.textContent = "";
      statusNode.className = "citation-locate-status muted";
    }
    await openLocatedDocument(locatePayload, collection, {
      chunkFallback: citation,
    });
  } catch (error) {
    // Keep failures local to the citation so the validated answer stays intact.
    if (statusNode) {
      statusNode.textContent = `定位失败：${error.message}`;
      statusNode.className = "citation-locate-status error";
    }
  } finally {
    if (button && button.isConnected) {
      button.disabled = false;
      button.textContent = "定位原文";
    }
  }
}

async function refreshOpenDocument(collection, documentId, sourceHint = "") {
  return loadDocumentIntoDialog(documentId, {
    collection,
    sourceHint: sourceHint || documentDialogState.sourceHint,
    locatePayload: null,
  });
}

async function reindexDocument(
  documentId,
  {
    collection = currentCollection,
    sourceHint = "",
    fromDialog = false,
    triggerButton = null,
  } = {},
) {
  if (!documentId) {
    return;
  }
  const targetCollection = collection || currentCollection;
  const key = `${targetCollection}:${documentId}`;
  if (pendingDocumentReindexes.has(key)) {
    return;
  }
  pendingDocumentReindexes.add(key);
  const label = sourceHint || documentId;
  if (triggerButton && triggerButton.isConnected) {
    triggerButton.disabled = true;
    triggerButton.textContent = "重索引中…";
  }
  if (fromDialog) {
    documentDialogState.reindexing = true;
    syncDocumentDialogButtons();
    setDocumentDialogStatus(`正在重索引「${label}」…`);
  }
  setDocumentStatus(`正在重索引「${label}」…`);
  showError("");
  try {
    const result = await requestJson(
      `/api/v1/knowledge-bases/${encodeURIComponent(targetCollection)}` +
        `/documents/${encodeURIComponent(documentId)}/reindex`,
      {method: "POST"},
    );
    const chunkCount = Number(result?.chunks);
    const rawStatus = String(result?.status || "");
    const statusLabel =
      rawStatus === "ok"
        ? "成功"
        : rawStatus === "skipped"
          ? "已跳过"
          : rawStatus || "成功";
    const statusParts = [statusLabel];
    if (result?.version !== undefined && result?.version !== null) {
      statusParts.push(`v${result.version}`);
    }
    if (Number.isFinite(chunkCount)) {
      statusParts.push(`${chunkCount} 个片段`);
    }
    const statusText = statusParts.join("，");
    if (fromDialog && isDocumentDialogFor(targetCollection, documentId)) {
      const refreshed = await refreshOpenDocument(
        targetCollection,
        documentId,
        label,
      );
      if (refreshed) {
        setDocumentDialogStatus(`重索引完成（${statusText}）。`, "success");
      }
    }
    if (targetCollection === currentCollection) {
      await refreshKnowledgeBaseOptionsOnly();
      await loadKnowledgePreview(targetCollection, {page: previewState.page});
      setDocumentStatus(
        `文档「${label}」重索引完成（${statusText}）。`,
        "success",
      );
    }
  } catch (error) {
    if (fromDialog && isDocumentDialogFor(targetCollection, documentId)) {
      setDocumentDialogStatus(`重索引失败：${error.message}`, "error");
    }
    if (targetCollection === currentCollection) {
      setDocumentStatus(`重索引失败：${error.message}`, "error");
    }
    showError(`文档重索引失败：${error.message}`);
  } finally {
    pendingDocumentReindexes.delete(key);
    if (triggerButton && triggerButton.isConnected) {
      triggerButton.disabled = false;
      triggerButton.textContent = "重索引";
    }
    if (fromDialog) {
      documentDialogState.reindexing = false;
      syncDocumentDialogButtons();
    }
  }
}

async function deleteDocument(
  documentId,
  {
    collection = currentCollection,
    sourceHint = "",
    fromDialog = false,
    triggerButton = null,
  } = {},
) {
  if (!documentId) {
    return;
  }
  const targetCollection = collection || currentCollection;
  const key = `${targetCollection}:${documentId}`;
  if (pendingDocumentDeletes.has(key)) {
    return;
  }
  const label = sourceHint || documentId;
  const confirmed = await askForConfirmation({
    title: "删除文档",
    message:
      `确定从知识库「${targetCollection}」删除文档「${label}」吗？` +
      "默认仅解除当前库关联并保留历史 Trace；共享片段清理由后端检查。" +
      "此操作不可撤销。",
    confirmLabel: "确认删除文档",
  });
  if (!confirmed) {
    return;
  }

  pendingDocumentDeletes.add(key);
  if (triggerButton && triggerButton.isConnected) {
    triggerButton.disabled = true;
    triggerButton.textContent = "删除中…";
  }
  if (fromDialog) {
    documentDialogState.deleting = true;
    syncDocumentDialogButtons();
    setDocumentDialogStatus("正在删除文档…");
  }
  setDocumentStatus(`正在删除文档「${label}」…`);
  showError("");
  try {
    const result = await requestJson(
      `/api/v1/knowledge-bases/${encodeURIComponent(targetCollection)}` +
        `/documents/${encodeURIComponent(documentId)}?confirm=true`,
      {method: "DELETE"},
    );
    const versionsRemoved = toNonNegativeInt(result?.versions_removed, 0);
    const chunksUnbound = toNonNegativeInt(result?.chunks_unbound, 0);
    const vectorsRemoved = toNonNegativeInt(result?.vectors_removed, 0);
    const tracesText = formatTracesPreserved(result?.traces_preserved);
    const message =
      `已删除文档「${label}」：移除 ${versionsRemoved} 个版本、` +
      `解除 ${chunksUnbound} 个片段、移除 ${vectorsRemoved} 个向量；` +
      `${tracesText}。`;
    const dialogShowsDocument =
      isDocumentDialogFor(targetCollection, documentId) ||
      (fromDialog && documentDialogState.documentId === documentId);
    if (dialogShowsDocument) {
      closeDocumentDialog();
    }
    if (targetCollection === currentCollection) {
      await refreshKnowledgeBaseOptionsOnly();
      await loadKnowledgePreview(targetCollection, {page: previewState.page});
      setDocumentStatus(message, "success");
    }
  } catch (error) {
    if (targetCollection === currentCollection) {
      setDocumentStatus(`删除文档失败：${error.message}`, "error");
    }
    if (fromDialog && isDocumentDialogFor(targetCollection, documentId)) {
      setDocumentDialogStatus(`删除文档失败：${error.message}`, "error");
    }
    showError(`删除文档失败：${error.message}`);
  } finally {
    pendingDocumentDeletes.delete(key);
    if (triggerButton && triggerButton.isConnected) {
      triggerButton.disabled = false;
      triggerButton.textContent = "删除";
    }
    if (fromDialog) {
      documentDialogState.deleting = false;
      syncDocumentDialogButtons();
    }
  }
}

/* ------------------------------------------------------------------ */
/* Directory import: import-jobs polling, retry, legacy ingest fallback */
/* ------------------------------------------------------------------ */

function setImportStatus(message) {
  if (knowledgeImportStatus) {
    knowledgeImportStatus.textContent = message || "";
  }
}

function formatImportSummary(job) {
  if (!job) {
    return "";
  }
  const status = String(job.status || "").toLowerCase();
  const label = JOB_STATUS_LABELS[status] || status || "未知";
  const total = toNonNegativeInt(job.total_files, 0);
  const processed = toNonNegativeInt(job.processed_files, 0);
  const ignored = importState.ignoredCount
    ? `；忽略 ${importState.ignoredCount} 个不支持的文件`
    : "";
  return (
    `导入${label}：成功 ${toNonNegativeInt(job.succeeded, 0)}、` +
    `跳过 ${toNonNegativeInt(job.skipped, 0)}、` +
    `失败 ${toNonNegativeInt(job.failed, 0)}（${processed}/${total}）${ignored}`
  );
}

function normalizeJob(job, collection, defaultTotal = 0) {
  const normalized = {...(job || {})};
  normalized.collection =
    normalized.collection || collection || currentCollection;
  normalized.job_id = normalized.job_id || null;
  normalized.status = String(normalized.status || "queued");
  normalized.total_files = toNonNegativeInt(
    normalized.total_files,
    defaultTotal,
  );
  normalized.processed_files = toNonNegativeInt(
    normalized.processed_files,
    0,
  );
  normalized.succeeded = toNonNegativeInt(normalized.succeeded, 0);
  normalized.skipped = toNonNegativeInt(normalized.skipped, 0);
  normalized.failed = toNonNegativeInt(normalized.failed, 0);
  normalized.files = Array.isArray(normalized.files) ? normalized.files : [];
  return normalized;
}

function importFailureEntries(job) {
  const files = Array.isArray(job?.files) ? job.files : [];
  return files.filter((file) => {
    if (!file || typeof file !== "object") {
      return false;
    }
    const status = String(file.status || "").toLowerCase();
    if (IMPORT_FAILURE_STATUSES.has(status)) {
      return true;
    }
    if (IMPORT_NON_FAILURE_STATUSES.has(status) || !file.message) {
      return false;
    }
    // Unknown status with a message: treat as a failure so nothing is hidden.
    return true;
  });
}

function renderImportFailure(file) {
  const item = element("li", "import-failure");
  const name = String(file.relative_path || file.source || "未知文件");
  const rawStatus = String(file.status || "failed");
  const status = FILE_STATUS_LABELS[rawStatus.toLowerCase()] || rawStatus;
  const attempts =
    file.attempts !== undefined && file.attempts !== null
      ? ` · 尝试 ${file.attempts} 次`
      : "";
  const message = file.message ? `：${file.message}` : "";
  item.append(
    element("span", "import-failure-path", name),
    element(
      "span",
      "import-failure-status",
      `${status}${attempts}${message}`,
    ),
  );
  return item;
}

function renderImportState() {
  const job = importState.job;
  const belongsToCurrent = Boolean(
    job && importState.collection === currentCollection,
  );
  knowledgeImportProgress.hidden = true;
  knowledgeImportRetry.hidden = true;
  knowledgeImportRetry.disabled = true;
  knowledgeImportFailures.replaceChildren();
  knowledgeImportFailures.hidden = true;
  knowledgeImportJobError.hidden = true;
  knowledgeImportJobError.textContent = "";

  if (!job) {
    if (importState.running || importState.retrying) {
      if (
        importState.collection &&
        importState.collection !== currentCollection
      ) {
        setImportStatus(
          `后台正在上传并导入知识库「${importState.collection}」…` +
            "切换到该知识库可查看进度。",
        );
        return;
      }
      knowledgeImportProgress.hidden = false;
      knowledgeImportProgressTitle.textContent =
        `导入到「${importState.collection || selectedCollection() || "当前知识库"}」`;
      knowledgeImportJobStatus.textContent = importState.retrying
        ? "重试中"
        : "上传中";
      knowledgeImportProgressBar.style.width = "0%";
      knowledgeImportProgressTrack.classList.remove("has-failures");
      knowledgeImportProgressTrack.setAttribute("aria-valuenow", "0");
      knowledgeImportProgressTrack.setAttribute("aria-valuetext", "正在上传文件");
      knowledgeImportProgressText.textContent = "正在上传文件…";
    } else if (importState.collection !== currentCollection) {
      setImportStatus("");
    }
    return;
  }

  if (!belongsToCurrent) {
    if (importState.running || importState.retrying) {
      setImportStatus(
        `后台正在导入知识库「${importState.collection}」…` +
          "切换到该知识库可查看进度。",
      );
    } else {
      setImportStatus("");
    }
    return;
  }

  const status = String(job.status || "").toLowerCase();
  const terminal = IMPORT_TERMINAL_STATUSES.has(status);
  const total = toNonNegativeInt(job.total_files, 0);
  const processed = total
    ? Math.min(toNonNegativeInt(job.processed_files, 0), total)
    : toNonNegativeInt(job.processed_files, 0);
  const failedCount = toNonNegativeInt(job.failed, 0);
  const percent = total
    ? Math.min(100, Math.max(0, Math.round((processed / total) * 100)))
    : terminal
      ? 100
      : 0;

  knowledgeImportProgress.hidden = false;
  knowledgeImportProgressTitle.textContent = `导入到「${importState.collection}」`;
  knowledgeImportJobStatus.textContent =
    JOB_STATUS_LABELS[status] || status || "排队中";
  knowledgeImportProgressBar.style.width = `${percent}%`;
  knowledgeImportProgressTrack.setAttribute("aria-valuenow", String(percent));
  knowledgeImportProgressTrack.setAttribute(
    "aria-valuetext",
    `已处理 ${processed}/${total} 个文件`,
  );
  knowledgeImportProgressTrack.classList.toggle("has-failures", failedCount > 0);

  const progressParts = [
    `已处理 ${processed}/${total}`,
    `成功 ${toNonNegativeInt(job.succeeded, 0)}`,
    `跳过 ${toNonNegativeInt(job.skipped, 0)}`,
    `失败 ${failedCount}`,
  ];
  if (importState.ignoredCount) {
    progressParts.push(`忽略 ${importState.ignoredCount} 个不支持文件`);
  }
  knowledgeImportProgressText.textContent = progressParts.join(" · ");

  if (job.error) {
    knowledgeImportJobError.hidden = false;
    knowledgeImportJobError.textContent = `任务错误：${job.error}`;
  }

  const failures = importFailureEntries(job);
  if (failures.length) {
    knowledgeImportFailures.replaceChildren(
      ...failures.map((file) => renderImportFailure(file)),
    );
    knowledgeImportFailures.hidden = false;
  }

  const retryable =
    IMPORT_RETRYABLE_STATUSES.has(status) &&
    !importState.running &&
    !importState.retrying;
  knowledgeImportRetry.hidden = !retryable;
  knowledgeImportRetry.disabled = !retryable;
  knowledgeImportRetry.textContent = importState.retrying
    ? "重试中…"
    : "重试失败文件";

  if (terminal) {
    setImportStatus(formatImportSummary(job));
  } else {
    setImportStatus(`导入中：${processed}/${total} 个文件…`);
  }
}

function finishImportWithError(message, collection) {
  importState.running = false;
  importState.retrying = false;
  importState.job = null;
  importState.jobId = null;
  importState.mode = "job";
  importState.pollController = null;
  importState.collection = collection || importState.collection;
  syncBusyStates();
  renderImportState();
  setImportStatus(`导入失败：${message}`);
  if (importState.collection === currentCollection) {
    setDocumentStatus(`导入失败：${message}`, "error");
  }
  showError(`导入失败：${message}`);
}

async function finishImportJob(collection, generation) {
  const job = importState.job;
  importState.running = false;
  importState.retrying = false;
  importState.pollController = null;
  const summary = formatImportSummary(job);
  setImportStatus(summary);
  renderImportState();
  syncBusyStates();

  const failedCount = toNonNegativeInt(job.failed, 0);
  const jobStatus = String(job.status || "").toLowerCase();
  if (failedCount > 0 || IMPORT_RETRYABLE_STATUSES.has(jobStatus)) {
    const names = importFailureEntries(job)
      .slice(0, 3)
      .map((file) => file.relative_path || "未知文件")
      .join("、");
    const failureText =
      failedCount > 0
        ? `失败 ${failedCount} 个文件`
        : `任务${JOB_STATUS_LABELS[jobStatus] || jobStatus || "未完成"}`;
    showError(
      `导入未完全成功：${failureText}` +
        (names ? `（${names}${failedCount > 3 ? " 等" : ""}）` : "") +
        "；可在导入进度中查看并重试。",
    );
  } else {
    showError("");
  }

  await refreshKnowledgeBaseOptionsOnly();
  if (generation !== importState.pollGeneration) {
    return;
  }
  if (collection === currentCollection) {
    await loadKnowledgePreview(collection, {page: 1});
  }
}

async function pollImportJob(jobId, collection, generation, signal) {
  let consecutiveErrors = 0;
  while (generation === importState.pollGeneration) {
    try {
      await wait(IMPORT_POLL_INTERVAL_MS, signal);
    } catch (error) {
      // The poll wait only rejects when its AbortSignal is aborted.
      if (isAbortError(error) || generation !== importState.pollGeneration) {
        return;
      }
      return;
    }
    if (generation !== importState.pollGeneration) {
      return;
    }
    let job;
    try {
      job = await requestJson(
        `/api/v1/import-jobs/${encodeURIComponent(jobId)}`,
        {signal},
      );
      consecutiveErrors = 0;
    } catch (error) {
      if (isAbortError(error) || generation !== importState.pollGeneration) {
        return;
      }
      if (error.status === 404) {
        finishImportWithError(`导入任务不存在（${jobId}）`, collection);
        return;
      }
      consecutiveErrors += 1;
      if (consecutiveErrors >= IMPORT_MAX_CONSECUTIVE_POLL_ERRORS) {
        finishImportWithError(
          `无法获取导入任务状态：${error.message}`,
          collection,
        );
        return;
      }
      setImportStatus(
        `获取导入进度失败，正在重试（${consecutiveErrors}/` +
          `${IMPORT_MAX_CONSECUTIVE_POLL_ERRORS}）…`,
      );
      continue;
    }
    if (generation !== importState.pollGeneration) {
      return;
    }
    importState.job = normalizeJob(
      job,
      collection,
      importState.job?.total_files ?? 0,
    );
    renderImportState();
    if (IMPORT_TERMINAL_STATUSES.has(String(importState.job.status).toLowerCase())) {
      await finishImportJob(collection, generation);
      return;
    }
  }
}

async function runLegacyIngest(
  files,
  collection,
  {ignoredCount = 0, generation, signal} = {},
) {
  const filesList = Array.from(files || []);
  importState.running = true;
  importState.retrying = false;
  importState.mode = "legacy";
  importState.collection = collection;
  importState.ignoredCount = ignoredCount;
  importState.jobId = null;
  const synthetic = {
    job_id: null,
    collection,
    status: "running",
    total_files: filesList.length,
    processed_files: 0,
    succeeded: 0,
    skipped: 0,
    failed: 0,
    files: [],
    error: null,
  };
  importState.job = synthetic;
  syncBusyStates();
  setImportStatus(
    `目录导入任务接口不可用，回退为单文件导入（${filesList.length} 个文件）…`,
  );
  renderImportState();

  const failures = [];
  let documents = 0;
  let chunks = 0;
  let skipped = 0;
  let processed = 0;

  function refreshSynthetic() {
    synthetic.processed_files = processed;
    synthetic.succeeded = documents;
    synthetic.skipped = skipped;
    synthetic.failed = failures.length;
    synthetic.files = failures.slice();
    importState.job = synthetic;
    renderImportState();
  }

  for (const file of filesList) {
    if (generation !== importState.pollGeneration) {
      return;
    }
    setImportStatus(
      `正在导入 ${processed + 1}/${filesList.length}：${file.name}`,
    );
    refreshSynthetic();
    const relativePath = uploadRelativePath(file);
    const formData = new FormData();
    formData.append("file", file, relativePath);
    formData.append("collection", collection);
    try {
      const result = await requestJson("/api/v1/ingest", {
        method: "POST",
        body: formData,
        signal,
      });
      documents += toNonNegativeInt(result?.documents, 0);
      chunks += toNonNegativeInt(result?.chunks, 0);
      skipped += toNonNegativeInt(result?.skipped, 0);
    } catch (error) {
      if (isAbortError(error) || generation !== importState.pollGeneration) {
        return;
      }
      failures.push({
        relative_path: relativePath,
        status: "failed",
        message: error.message,
        attempts: 1,
      });
    }
    processed += 1;
    if (generation !== importState.pollGeneration) {
      return;
    }
    refreshSynthetic();
  }

  if (generation !== importState.pollGeneration) {
    return;
  }
  synthetic.processed_files = filesList.length;
  synthetic.total_files = filesList.length;
  synthetic.succeeded = documents;
  synthetic.skipped = skipped;
  synthetic.failed = failures.length;
  synthetic.files = failures.slice();
  synthetic.status = failures.length
    ? failures.length === filesList.length
      ? "failed"
      : "partial"
    : "completed";
  importState.job = synthetic;
  importState.running = false;
  importState.pollController = null;
  syncBusyStates();
  renderImportState();
  setImportStatus(formatImportSummary(synthetic));

  if (failures.length) {
    const names = failures
      .slice(0, 3)
      .map((item) => item.relative_path)
      .join("、");
    showError(
      `部分文件导入失败（${failures.length} 个：${names}` +
        `${failures.length > 3 ? " 等" : ""}）。可重试。`,
    );
  } else {
    showError("");
  }

  await refreshKnowledgeBaseOptionsOnly();
  if (generation !== importState.pollGeneration) {
    return;
  }
  if (collection === currentCollection) {
    await loadKnowledgePreview(collection, {page: 1});
  }
}

async function importLocalDirectory(files) {
  if (importState.running || importState.retrying) {
    return;
  }
  const selectedFiles = Array.from(files || []);
  const importedFiles = selectedFiles.filter((file) =>
    SUPPORTED_KNOWLEDGE_BASE_SUFFIXES.some((suffix) =>
      String(file.name || "").toLowerCase().endsWith(suffix),
    ),
  );
  const ignoredCount = selectedFiles.length - importedFiles.length;
  if (!importedFiles.length) {
    showError(
      "所选目录中没有可导入的文件（支持 .md、.markdown、.txt、.pdf、.docx）。",
    );
    return;
  }
  const collection = selectedCollection();
  if (!collection) {
    showError("请先选择或新建一个知识库，再导入目录。");
    return;
  }

  showError("");
  setManagementStatus("");
  setDocumentStatus("");
  importState.ignoredCount = ignoredCount;
  importState.legacyFiles = importedFiles;
  importState.collection = collection;
  importState.mode = "job";
  importState.job = null;
  importState.jobId = null;
  importState.running = true;
  importState.retrying = false;
  importState.pollGeneration += 1;
  const generation = importState.pollGeneration;
  if (importState.pollController) {
    importState.pollController.abort();
  }
  const controller = new AbortController();
  importState.pollController = controller;
  syncBusyStates();
  setImportStatus(
    `正在上传 ${importedFiles.length} 个文件到「${collection}」…`,
  );
  renderImportState();

  const formData = new FormData();
  for (const file of importedFiles) {
    formData.append("files", file, uploadRelativePath(file));
  }

  let job = null;
  try {
    const response = await fetch(
      `/api/v1/knowledge-bases/${encodeURIComponent(collection)}/import-jobs`,
      {
        method: "POST",
        body: formData,
        signal: controller.signal,
      },
    );
    if (response.status === 404 || response.status === 405) {
      await runLegacyIngest(importedFiles, collection, {
        ignoredCount,
        generation,
        signal: controller.signal,
      });
      return;
    }
    if (!response.ok) {
      throw new Error(
        await readErrorDetail(response, `HTTP ${response.status}`),
      );
    }
    job = await response.json();
    if (!job || typeof job !== "object" || !job.job_id) {
      throw new Error("导入任务创建响应缺少 job_id");
    }
  } catch (error) {
    if (isAbortError(error)) {
      if (generation === importState.pollGeneration) {
        importState.running = false;
        importState.pollController = null;
        syncBusyStates();
        renderImportState();
      }
      return;
    }
    if (generation !== importState.pollGeneration) {
      return;
    }
    finishImportWithError(error.message, collection);
    return;
  }
  if (generation !== importState.pollGeneration) {
    return;
  }

  importState.mode = "job";
  importState.job = normalizeJob(job, collection, importedFiles.length);
  importState.jobId = importState.job.job_id || job.job_id;
  renderImportState();
  setImportStatus(
    `导入任务已提交（${importState.jobId}），正在后台处理 ` +
      `${importedFiles.length} 个文件…`,
  );
  await pollImportJob(
    importState.jobId,
    collection,
    generation,
    controller.signal,
  );
}

async function retryImportJob() {
  if (importState.running || importState.retrying) {
    return;
  }
  const job = importState.job;
  if (!job) {
    return;
  }
  const collection = importState.collection || selectedCollection();
  if (!collection) {
    showError("没有可重试的导入任务。");
    return;
  }
  showError("");

  if (importState.mode === "legacy" || !importState.jobId) {
    const files = importState.legacyFiles || [];
    if (!files.length) {
      showError("没有可供重试的文件，请重新选择目录。");
      return;
    }
    importState.retrying = true;
    importState.running = true;
    importState.pollGeneration += 1;
    const generation = importState.pollGeneration;
    if (importState.pollController) {
      importState.pollController.abort();
    }
    const controller = new AbortController();
    importState.pollController = controller;
    importState.job = null;
    importState.jobId = null;
    importState.mode = "legacy";
    syncBusyStates();
    renderImportState();
    setImportStatus(`正在重试导入 ${files.length} 个文件…`);
    await runLegacyIngest(files, collection, {
      ignoredCount: importState.ignoredCount,
      generation,
      signal: controller.signal,
    });
    return;
  }

  const jobId = importState.jobId;
  importState.retrying = true;
  syncBusyStates();
  renderImportState();
  setImportStatus(`正在重试导入任务 ${jobId}…`);

  try {
    const response = await fetch(
      `/api/v1/import-jobs/${encodeURIComponent(jobId)}/retry`,
      {method: "POST"},
    );
    if (!response.ok) {
      throw new Error(
        await readErrorDetail(response, `HTTP ${response.status}`),
      );
    }
    const retried = await response.json();
    if (!retried || typeof retried !== "object" || !retried.job_id) {
      throw new Error("重试响应缺少 job_id");
    }
    const nextJobId = retried.job_id;
    importState.retrying = false;
    importState.running = true;
    importState.pollGeneration += 1;
    const generation = importState.pollGeneration;
    if (importState.pollController) {
      importState.pollController.abort();
    }
    const controller = new AbortController();
    importState.pollController = controller;
    importState.mode = "job";
    importState.job = normalizeJob(
      retried,
      collection,
      toNonNegativeInt(importState.job?.total_files, 0),
    );
    importState.jobId = nextJobId;
    syncBusyStates();
    renderImportState();
    setImportStatus(
      `已提交重试任务（${nextJobId}），正在后台处理…`,
    );
    await pollImportJob(
      nextJobId,
      collection,
      generation,
      controller.signal,
    );
  } catch (error) {
    importState.retrying = false;
    importState.running = false;
    syncBusyStates();
    renderImportState();
    setImportStatus(`重试失败：${error.message}`);
    showError(`重试导入失败：${error.message}`);
  }
}

function uploadRelativePath(file) {
  const relative = (file.webkitRelativePath || file.name).replaceAll("\\", "/");
  const parts = relative.split("/").filter(Boolean);
  if (parts.length > 1) {
    parts.shift();
  }
  return parts.join("/") || file.name;
}

/* ------------------------------------------------------------------ */
/* Confirmation dialog                                                 */
/* ------------------------------------------------------------------ */

function askForConfirmation({
  title = "确认操作",
  message = "",
  confirmLabel = "确认",
} = {}) {
  if (!confirmDialog) {
    const fallback = `${title}\n\n${message}`;
    return Promise.resolve(
      typeof window.confirm === "function" ? window.confirm(fallback) : false,
    );
  }
  if (confirmDialogResolver) {
    return Promise.resolve(false);
  }
  confirmDialogTitle.textContent = title;
  confirmDialogMessage.textContent = message;
  confirmDialogConfirm.textContent = confirmLabel;
  return new Promise((resolve) => {
    confirmDialogResolver = resolve;
    openDialogElement(confirmDialog);
    if (typeof confirmDialogCancel.focus === "function") {
      try {
        confirmDialogCancel.focus();
      } catch (_) {
        // Focus is best-effort; the dialog is already open.
      }
    }
  });
}

function resolveConfirmation(result) {
  const resolve = confirmDialogResolver;
  confirmDialogResolver = null;
  closeDialogElement(confirmDialog);
  if (resolve) {
    resolve(result);
  }
}

/* ------------------------------------------------------------------ */
/* Event wiring                                                        */
/* ------------------------------------------------------------------ */

form.addEventListener("submit", submitQuery);

knowledgeBaseSelect.addEventListener("change", () => {
  const collection = knowledgeBaseSelect.value;
  if (!collection || collection === currentCollection) {
    return;
  }
  switchCollection(collection);
});

knowledgeRefresh.addEventListener("click", async () => {
  if (previewLoading) {
    return;
  }
  await loadKnowledgeBases(currentCollection, {page: 1});
});

knowledgeCreateForm.addEventListener("submit", createKnowledgeBase);

knowledgeDeleteButton.addEventListener("click", deleteCurrentKnowledgeBase);

knowledgeImportButton.addEventListener("click", () => {
  if (knowledgeImportButton.disabled) {
    return;
  }
  knowledgeDirectory.value = "";
  knowledgeDirectory.click();
});

knowledgeDirectory.addEventListener("change", async () => {
  const files = Array.from(knowledgeDirectory.files || []);
  knowledgeDirectory.value = "";
  if (files.length) {
    await importLocalDirectory(files);
  }
});

knowledgeImportRetry.addEventListener("click", retryImportJob);

documentsPrev.addEventListener("click", () => {
  if (previewLoading || previewState.page <= 1) {
    return;
  }
  loadKnowledgePreview(currentCollection, {page: previewState.page - 1});
});

documentsNext.addEventListener("click", () => {
  if (previewLoading || previewState.page >= previewState.pages) {
    return;
  }
  loadKnowledgePreview(currentCollection, {page: previewState.page + 1});
});

documentDialogClose.addEventListener("click", closeDocumentDialog);

documentDialog.addEventListener("close", () => {
  // A queued close event from a previous instance can fire after the dialog
  // has already been reopened for another document; keep the new state.
  if (isDialogOpen(documentDialog)) {
    return;
  }
  cleanupDocumentDialogAfterClose();
});

documentReindexButton.addEventListener("click", () => {
  if (!documentDialogState.documentId || !documentDialogState.collection) {
    return;
  }
  reindexDocument(documentDialogState.documentId, {
    collection: documentDialogState.collection,
    sourceHint:
      documentDialogState.document?.source ||
      documentDialogState.sourceHint,
    fromDialog: true,
  });
});

documentDeleteButton.addEventListener("click", () => {
  if (!documentDialogState.documentId || !documentDialogState.collection) {
    return;
  }
  deleteDocument(documentDialogState.documentId, {
    collection: documentDialogState.collection,
    sourceHint:
      documentDialogState.document?.source ||
      documentDialogState.sourceHint,
    fromDialog: true,
  });
});

documentChunksLoadMore.addEventListener("click", () => {
  if (documentDialogState.loading) {
    return;
  }
  documentDialogState.visibleChunks += CHUNK_PAGE_SIZE;
  renderDocumentChunks();
  syncDocumentDialogButtons();
});

confirmDialogConfirm.addEventListener("click", () => {
  resolveConfirmation(true);
});

confirmDialogCancel.addEventListener("click", () => {
  resolveConfirmation(false);
});

confirmDialog.addEventListener("cancel", (event) => {
  event.preventDefault();
  resolveConfirmation(false);
});

confirmDialog.addEventListener("close", () => {
  // `close` is queued by the browser and may arrive after the dialog was
  // reopened for the next confirmation; only resolve a real close.
  if (isDialogOpen(confirmDialog)) {
    return;
  }
  if (confirmDialogResolver) {
    const resolve = confirmDialogResolver;
    confirmDialogResolver = null;
    resolve(false);
  }
});

/* ------------------------------------------------------------------ */
/* Initialisation                                                      */
/* ------------------------------------------------------------------ */

syncBusyStates();
updateKnowledgeImportTarget();
renderImportState();
loadHealth();
research.bind();
loadKnowledgeBases(research.previousCollection() || currentCollection).then(research.restore);
