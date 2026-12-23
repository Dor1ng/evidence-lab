"""Static-asset and accessibility contracts for the EvidenceLab web UI.

These tests intentionally do not need a browser: they assert that the HTML
controls, JavaScript entry points and CSS hooks required by the knowledge
management UI are present. Real interaction is validated separately.
"""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.support import base_settings as make_settings

pytestmark = pytest.mark.integration

EXISTING_IDS = [
    "health",
    "query-form",
    "query-input",
    "submit-button",
    "error-panel",
    "knowledge-base-select",
    "knowledge-refresh",
    "knowledge-summary",
    "knowledge-name",
    "knowledge-directory",
    "knowledge-import-button",
    "knowledge-import-status",
    "knowledge-preview",
    "answer-meta",
    "answer-text",
    "claim-count",
    "claims",
    "citation-count",
    "citations",
    "trace-status",
    "trace-metrics",
    "candidate-count",
    "trace-hits",
]

NEW_IDS = [
    "knowledge-create-form",
    "knowledge-description",
    "knowledge-create-button",
    "knowledge-management-status",
    "knowledge-delete-button",
    "knowledge-import-target",
    "knowledge-import-progress",
    "knowledge-import-progress-title",
    "knowledge-import-progress-track",
    "knowledge-import-progress-bar",
    "knowledge-import-progress-text",
    "knowledge-import-job-status",
    "knowledge-import-job-error",
    "knowledge-import-failures",
    "knowledge-import-retry",
    "knowledge-document-status",
    "knowledge-pagination",
    "documents-prev",
    "documents-next",
    "documents-page-info",
    "answer-progress",
    "answer-progress-status",
    "answer-progress-stages",
    "document-dialog",
    "document-dialog-title",
    "document-dialog-meta",
    "document-dialog-close",
    "document-dialog-status",
    "document-reindex-button",
    "document-delete-button",
    "document-content",
    "document-locate-info",
    "document-chunk-count",
    "document-chunks",
    "document-chunks-more",
    "document-chunks-info",
    "document-chunks-load-more",
    "confirm-dialog",
    "confirm-dialog-title",
    "confirm-dialog-message",
    "confirm-dialog-confirm",
    "confirm-dialog-cancel",
]

REQUIRED_JS_FUNCTIONS = [
    # Preserved functions that existing tests rely on.
    "renderTrace",
    "loadKnowledgeBases",
    "renderKnowledgePreview",
    "importLocalDirectory",
    # Knowledge base management.
    "loadKnowledgePreview",
    "createKnowledgeBase",
    "deleteCurrentKnowledgeBase",
    "switchCollection",
    "updateKnowledgeBaseOptions",
    "refreshKnowledgeBaseOptionsOnly",
    "askForConfirmation",
    "resolveConfirmation",
    "isDialogOpen",
    # Document management, preview and locate.
    "renderDocumentRow",
    "renderKnowledgeDocument",
    "openDocument",
    "loadDocumentIntoDialog",
    "renderDocumentContent",
    "renderDocumentChunks",
    "locateDocumentChunk",
    "locateCitation",
    "openLocatedDocument",
    "applyLocateHighlight",
    "resolveHighlightRange",
    "formatLocation",
    "reindexDocument",
    "deleteDocument",
    "closeDocumentDialog",
    # Directory import jobs and fallback.
    "renderImportState",
    "renderImportFailure",
    "importFailureEntries",
    "retryImportJob",
    "runLegacyIngest",
    "pollImportJob",
    "finishImportJob",
    "uploadRelativePath",
    "formatTracesPreserved",
    # Q&A SSE, validated rendering, fallback and trace.
    "requestStreamingAnswer",
    "requestFallbackAnswer",
    "dispatchSseBlock",
    "isValidatedAnswer",
    "loadTraceForAnswer",
    "renderAnswer",
    "renderClaim",
    "renderCitation",
    "updateAnswerProgress",
    "clearAnswerProgress",
    "resetAnswerResult",
]

ENDPOINT_FRAGMENTS = [
    "/api/v1/health",
    "/api/v1/knowledge-bases",
    "/documents",
    "/preview",
    "/reindex",
    "/locate",
    "/import-jobs",
    "/retry",
    "/api/v1/answer/stream",
    "/api/v1/answer",
    "/api/v1/ingest",
    "/api/v1/traces/",
]

SSE_TOKENS = [
    "text/event-stream",
    'eventName === "progress"',
    'eventName === "answer"',
    'eventName === "error"',
    'eventName === "done"',
]

CSS_SELECTORS = [
    ".result-grid",
    ".knowledge-preview",
    ".knowledge-panel",
    ".knowledge-create",
    ".document-row",
    ".document-row-actions",
    ".pagination",
    ".import-progress",
    ".progress-track",
    ".progress-bar",
    ".import-failures",
    ".answer-progress",
    ".stage-chip",
    ".citation-actions",
    ".modal",
    ".document-content",
    ".document-chunk",
    ".chunk-highlight",
    ".chunk-id",
    ".load-more-row",
    ".danger-button",
    ".badge",
]


@pytest.fixture(scope="module")
def assets(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    tmp_path = tmp_path_factory.mktemp("web-ui")
    app = create_app(make_settings(tmp_path))

    with TestClient(app) as client:
        page = client.get("/")
        script = client.get("/static/app.js")
        styles = client.get("/static/styles.css")

    assert page.status_code == 200
    assert script.status_code == 200
    assert styles.status_code == 200
    return {
        "html": page.text,
        "js": script.text,
        "css": styles.text,
    }


def test_html_preserves_existing_and_adds_new_controls(
    assets: dict[str, str],
) -> None:
    html = assets["html"]
    assert "EvidenceLab" in html
    ids = re.findall(r'\bid="([^"]+)"', html)
    assert len(ids) == len(set(ids)), "duplicate element ids in index.html"
    missing_existing = [item for item in EXISTING_IDS if item not in ids]
    missing_new = [item for item in NEW_IDS if item not in ids]
    assert not missing_existing, f"missing existing ids: {missing_existing}"
    assert not missing_new, f"missing new ids: {missing_new}"


def test_html_has_accessible_labels_and_dialogs(assets: dict[str, str]) -> None:
    html = assets["html"]
    for label_target in (
        "query-input",
        "knowledge-name",
        "knowledge-description",
        "knowledge-directory",
    ):
        assert f'for="{label_target}"' in html, f"missing label for {label_target}"
    assert 'aria-label="切换当前知识库"' in html
    assert 'role="progressbar"' in html
    assert 'aria-valuemin="0"' in html
    assert 'aria-valuemax="100"' in html
    assert 'aria-labelledby="document-dialog-title"' in html
    assert 'aria-labelledby="confirm-dialog-title"' in html
    assert 'aria-describedby="confirm-dialog-message"' in html
    assert '<dialog' in html
    assert html.count("<dialog") == 2
    # Prediction/answer controls remain keyboard-reachable form controls.
    assert 'id="query-form"' in html
    assert 'id="knowledge-create-form"' in html
    assert 'type="submit"' in html


def test_html_exposes_knowledge_management_controls(
    assets: dict[str, str],
) -> None:
    html = assets["html"]
    # Create / switch / delete knowledge bases.
    assert 'id="knowledge-create-button"' in html
    assert 'id="knowledge-delete-button"' in html
    assert "webkitdirectory" in html
    assert "multiple" in html
    # Import progress, failure list and retry.
    assert 'id="knowledge-import-progress-bar"' in html
    assert 'id="knowledge-import-failures"' in html
    assert 'id="knowledge-import-retry"' in html
    # Pagination and document actions.
    assert 'id="documents-prev"' in html
    assert 'id="documents-next"' in html
    assert 'id="documents-page-info"' in html
    assert 'id="document-reindex-button"' in html
    assert 'id="document-delete-button"' in html
    assert 'id="document-chunks-load-more"' in html
    # Confirmation dialog for destructive actions.
    assert 'id="confirm-dialog-confirm"' in html
    assert 'id="confirm-dialog-cancel"' in html
    # SSE progress area.
    assert 'id="answer-progress"' in html
    assert 'id="answer-progress-stages"' in html


def test_javascript_functions_exist(assets: dict[str, str]) -> None:
    script = assets["js"]
    for function_name in REQUIRED_JS_FUNCTIONS:
        pattern = rf"(?:async\s+)?function\s+{re.escape(function_name)}\s*\("
        assert re.search(pattern, script), f"missing JS function: {function_name}"


def test_javascript_uses_expected_endpoints(assets: dict[str, str]) -> None:
    script = assets["js"]
    for fragment in ENDPOINT_FRAGMENTS:
        assert fragment in script, f"missing endpoint fragment: {fragment}"
    # Import jobs multipart field name and polling cadence.
    assert 'formData.append("files"' in script
    assert re.search(r"IMPORT_POLL_INTERVAL_MS\s*=\s*700\b", script)
    # Paginated listing parameters.
    assert "page_size=" in script
    assert "include_inactive=false" in script
    # Explicit delete confirmations for knowledge bases and documents.
    assert script.count("?confirm=true") >= 2
    # Single-file ingest fallback must remain wired.
    assert 'formData.append("file"' in script
    assert '"/api/v1/ingest"' in script


def test_javascript_streams_sse_and_validates_answers(
    assets: dict[str, str],
) -> None:
    script = assets["js"]
    for token in SSE_TOKENS:
        assert token in script, f"missing SSE handling token: {token}"
    # Only the validated answer payload may reach renderAnswer; a JSON
    # fallback endpoint is present and partial/delta text is never rendered.
    assert "isValidatedAnswer" in script
    assert "answer/stream" in script
    assert "requestFallbackAnswer" in script
    assert "innerHTML" not in script
    assert "insertAdjacentHTML" not in script
    assert "outerHTML" not in script
    assert "document.write" not in script
    # Graph/progress stage labels and cancellation handling are present.
    assert "cancelled" in script
    assert "stage-chip" in script


def test_javascript_handles_import_progress_and_retry(
    assets: dict[str, str],
) -> None:
    script = assets["js"]
    for token in (
        "processed_files",
        "total_files",
        "succeeded",
        "skipped",
        "failed",
        "relative_path",
        "job_id",
        "retry",
        "import-jobs",
        "interrupted",
        "partial",
    ):
        assert token in script, f"missing import job token: {token}"
    # Progress bar, failures and retry button are wired.
    assert "knowledgeImportProgressBar" in script
    assert "knowledgeImportFailures" in script
    assert "knowledgeImportRetry" in script
    assert "renderImportState" in script
    assert "retryImportJob" in script


def test_javascript_handles_documents_and_locate(
    assets: dict[str, str],
) -> None:
    script = assets["js"]
    for token in (
        "document_id",
        "logical_path",
        "chunk_count",
        "is_active",
        "mime_type",
        "chunk_id",
        "heading_path",
        "start_char",
        "end_char",
        "versions_removed",
        "chunks_unbound",
        "vectors_removed",
        "traces_preserved",
        "location",
    ):
        assert token in script, f"missing document token: {token}"
    # Real chunk ids are rendered and locate highlights original content.
    assert "chunk-id" in script
    assert "chunk-highlight" in script
    assert "document-located-chunk" in script
    assert "documents_removed" in script
    assert "chunks_removed" in script
    assert "vectors_removed" in script


def test_javascript_clears_answer_on_collection_switch(
    assets: dict[str, str],
) -> None:
    script = assets["js"]
    assert "AbortController" in script
    assert "answerGeneration" in script
    assert "cancelAnswerForCollectionChange" in script
    assert "resetAnswerResult" in script
    assert "previewGeneration" in script
    # Late responses are dropped with generation checks.
    assert "isCurrentAnswer" in script
    assert "isCurrentPreview" in script


def test_javascript_matches_backend_contract_edge_cases(
    assets: dict[str, str],
) -> None:
    script = assets["js"]
    # The API reports `traces_preserved` as a boolean flag.
    assert "traces_preserved" in script
    assert "formatTracesPreserved" in script
    assert "历史 Trace 保留" in script
    # Import job file rows use "ok" for successful files, so only real
    # failures may be surfaced as failed files.
    assert "IMPORT_NON_FAILURE_STATUSES" in script
    assert '"ok"' in script
    assert '"pending"' in script
    assert '"running"' in script
    # The default knowledge base cannot be deleted by the API.
    assert "默认知识库不可删除" in script
    assert "defaultSelected" in script
    # A successful-but-empty documents page may still be a legacy Chroma-only
    # collection; the UI probes /preview before declaring it empty.
    assert "legacyPayload" in script
    # Native dialog close events are asynchronous; stale close events must not
    # reset a reopened confirmation or document dialog.
    assert "isDialogOpen(confirmDialog)" in script
    assert "isDialogOpen(documentDialog)" in script
    # Row-level actions disable their trigger button while busy.
    assert "triggerButton" in script
    assert '重索引中…' in script
    assert '删除中…' in script


def test_styles_cover_new_knowledge_management_components(
    assets: dict[str, str],
) -> None:
    css = assets["css"]
    for selector in CSS_SELECTORS:
        assert selector in css, f"missing CSS selector: {selector}"
    # Hidden panels must stay hidden even when they declare a display mode.
    assert "[hidden]" in css
    assert "display: none !important" in css
    assert "@media (max-width: 900px)" in css
    assert "@media (max-width: 560px)" in css
    assert "@media (prefers-reduced-motion: reduce)" in css
