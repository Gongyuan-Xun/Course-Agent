# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse


PROJECT_DIR = Path(__file__).resolve().parent
BASE_DIR = PROJECT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

load_dotenv(BASE_DIR / ".env")

from course_ppt_agent import COURSE_APP_NAME, COURSE_MARKDOWN_DIR, CourseMaterialManager, CoursePPTRAGSystem, format_runtime_error
from core.chat_interface import ChatInterface


DEMO_PARENT_STORE_PATH = BASE_DIR / "course_demo_parent_store"
DEMO_UPLOAD_DIR = BASE_DIR / "course_demo_uploads"
DEMO_PORT = int(os.environ.get("COURSE_DEMO_PORT", "8001"))
SUMMARY_MODE_MAP = {
    "course_outline": "课程梳理",
    "exam_review": "考试复习",
}

for directory in [DEMO_PARENT_STORE_PATH, DEMO_UPLOAD_DIR]:
    directory.mkdir(parents=True, exist_ok=True)


def build_demo_system():
    temp_db_dir = tempfile.mkdtemp(prefix="course_demo_qdrant_")
    rag_system = CoursePPTRAGSystem(
        parent_store_path=str(DEMO_PARENT_STORE_PATH),
        db_path=temp_db_dir,
    )
    rag_system.initialize()
    material_manager = CourseMaterialManager(rag_system, markdown_dir=COURSE_MARKDOWN_DIR)
    material_manager.repair_existing_markdown_documents()
    chat_interface = ChatInterface(rag_system)
    return rag_system, material_manager, chat_interface


rag_system, material_manager, chat_interface = build_demo_system()
app = FastAPI(title=f"{COURSE_APP_NAME} Demo Service")


def get_demo_documents() -> list[str]:
    return material_manager.get_available_documents()


def normalize_selected_documents(document_names: list[str] | None) -> list[str]:
    available = set(get_demo_documents())
    return [name for name in (document_names or []) if name in available]


def extract_final_answer(messages: list[dict]) -> str:
    for message in reversed(messages):
        if message.get("role") == "assistant" and "metadata" not in message:
            return str(message.get("content", "")).strip()
    if messages:
        return str(messages[-1].get("content", "")).strip()
    return ""


def run_rag_chat(message: str, document_names: list[str] | None) -> str:
    selected_docs = normalize_selected_documents(document_names)
    rag_system.reset_thread()
    if selected_docs:
        rag_system.set_active_documents(selected_docs)
    else:
        rag_system.clear_active_documents()

    final_messages = []
    for chunk in chat_interface.chat(message, []):
        if isinstance(chunk, list):
            final_messages = chunk
        else:
            final_messages = [{"role": "assistant", "content": str(chunk)}]

    return extract_final_answer(final_messages) or "No answer generated."


def save_upload_file(upload: UploadFile) -> str:
    target_path = DEMO_UPLOAD_DIR / upload.filename
    with open(target_path, "wb") as file_handle:
        shutil.copyfileobj(upload.file, file_handle)
    return str(target_path)


DEMO_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>CoursePPT-Agent Demo</title>
  <style>
    :root {
      --bg: #f5f0e7;
      --panel: #fffaf3;
      --ink: #1f1a14;
      --muted: #6f6357;
      --line: #dcccb8;
      --accent: #9b5230;
      --accent-soft: #ead9c8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(circle at top right, rgba(217, 137, 91, 0.16), transparent 20%),
        linear-gradient(180deg, #fbf7f1 0%, var(--bg) 100%);
    }
    .wrap {
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 20px 40px;
    }
    .hero {
      background: linear-gradient(135deg, rgba(155,82,48,0.95), rgba(217,137,91,0.9));
      color: #fff9f2;
      border-radius: 24px;
      padding: 24px;
      box-shadow: 0 18px 40px rgba(89, 44, 25, 0.18);
      margin-bottom: 18px;
    }
    .hero h1 {
      margin: 0 0 8px;
      font-size: 32px;
    }
    .hero p {
      margin: 0;
      line-height: 1.6;
      opacity: 0.92;
    }
    .grid {
      display: grid;
      grid-template-columns: 320px 1fr;
      gap: 18px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 18px;
      padding: 18px;
      box-shadow: 0 10px 30px rgba(97, 77, 53, 0.08);
    }
    .stack {
      display: grid;
      gap: 14px;
    }
    h2 {
      margin: 0 0 10px;
      font-size: 18px;
    }
    button, select, textarea, input {
      font: inherit;
    }
    button {
      border: 0;
      border-radius: 12px;
      padding: 10px 14px;
      background: var(--accent);
      color: white;
      cursor: pointer;
    }
    button.alt {
      background: var(--accent-soft);
      color: var(--ink);
    }
    button:disabled {
      opacity: 0.6;
      cursor: wait;
    }
    .row {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
    }
    .hint {
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }
    .status, .doc-list, .output, .chat-log {
      border: 1px solid var(--line);
      border-radius: 14px;
      background: white;
      padding: 12px;
      white-space: pre-wrap;
      overflow: auto;
    }
    .status { min-height: 56px; }
    .doc-list { min-height: 180px; }
    .output { min-height: 320px; }
    .chat-log { min-height: 360px; }
    .chat-item {
      padding: 10px 12px;
      border-radius: 12px;
      margin-bottom: 10px;
      white-space: pre-wrap;
      line-height: 1.55;
    }
    .chat-user { background: #f8eadb; }
    .chat-assistant { background: #fff7ef; }
    select[multiple] {
      width: 100%;
      min-height: 180px;
      border-radius: 12px;
      border: 1px solid var(--line);
      padding: 8px;
      background: white;
    }
    textarea {
      width: 100%;
      min-height: 110px;
      border-radius: 12px;
      border: 1px solid var(--line);
      padding: 10px;
      resize: vertical;
      background: white;
    }
    @media (max-width: 960px) {
      .grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>CoursePPT-Agent Demo</h1>
      <p>Upload PPTX, PDF, or Markdown files, build a searchable course library, generate summaries, and ask grounded questions with source-aware answers.</p>
    </section>

    <div class="grid">
      <section class="panel stack">
        <div>
          <h2>Model Status</h2>
          <div id="modelStatus" class="status">Loading status...</div>
        </div>
        <div class="row">
          <button id="checkModelBtn">Check Model</button>
          <button id="refreshBtn" class="alt">Refresh Library</button>
          <button id="clearLibraryBtn" class="alt">Clear Library</button>
        </div>
        <div>
          <h2>Import Documents</h2>
          <input id="fileInput" type="file" multiple />
          <div class="row" style="margin-top: 10px;">
            <button id="uploadBtn">Upload and Index</button>
          </div>
          <div class="hint">Supported formats: PPTX, PDF, Markdown.</div>
        </div>
        <div>
          <h2>Current Library</h2>
          <div id="docList" class="doc-list">No documents yet.</div>
        </div>
      </section>

      <section class="panel stack">
        <div>
          <h2>Course Summary</h2>
          <div class="row">
            <select id="modeSelect">
              <option value="course_outline">Course Outline</option>
              <option value="exam_review">Exam Review</option>
            </select>
            <button id="summaryBtn">Generate Summary</button>
          </div>
          <div class="hint">Hold Ctrl or Shift to select multiple documents.</div>
          <select id="docSelect" multiple></select>
          <div id="summaryOutput" class="output">Summary output will appear here.</div>
        </div>

        <div>
          <h2>Course Chat</h2>
          <textarea id="chatInput" placeholder="Example: What are the main concepts covered in this lecture?"></textarea>
          <div class="row">
            <button id="chatBtn">Send Question</button>
            <button id="clearChatBtn" class="alt">Clear Chat</button>
          </div>
          <div id="chatLog" class="chat-log"></div>
        </div>
      </section>
    </div>
  </div>

  <script>
    const modelStatus = document.getElementById("modelStatus");
    const docList = document.getElementById("docList");
    const docSelect = document.getElementById("docSelect");
    const summaryOutput = document.getElementById("summaryOutput");
    const chatLog = document.getElementById("chatLog");
    const modeSelect = document.getElementById("modeSelect");
    const chatInput = document.getElementById("chatInput");
    const fileInput = document.getElementById("fileInput");

    function setBusy(button, busy, busyText) {
      if (!button) return;
      if (!button.dataset.originalText) {
        button.dataset.originalText = button.textContent;
      }
      button.disabled = busy;
      button.textContent = busy ? busyText : button.dataset.originalText;
    }

    function selectedDocs() {
      return Array.from(docSelect.selectedOptions).map(option => option.value);
    }

    function renderDocs(docs) {
      docList.textContent = docs.length ? docs.join("\\n") : "No documents yet.";
      docSelect.innerHTML = "";
      docs.forEach(name => {
        const option = document.createElement("option");
        option.value = name;
        option.textContent = name;
        docSelect.appendChild(option);
      });
    }

    function appendChat(role, text) {
      const item = document.createElement("div");
      item.className = "chat-item " + (role === "user" ? "chat-user" : "chat-assistant");
      item.textContent = text;
      chatLog.appendChild(item);
      chatLog.scrollTop = chatLog.scrollHeight;
    }

    async function loadStatus() {
      const response = await fetch("/api/status");
      const data = await response.json();
      modelStatus.textContent = "Model: " + data.model + "\\nDocuments: " + data.documents.length;
      renderDocs(data.documents);
    }

    async function checkModel() {
      const button = document.getElementById("checkModelBtn");
      setBusy(button, true, "Checking...");
      try {
        const response = await fetch("/api/model-check", { method: "POST" });
        const data = await response.json();
        modelStatus.textContent = data.message;
      } finally {
        setBusy(button, false);
      }
    }

    async function uploadFiles() {
      const button = document.getElementById("uploadBtn");
      if (!fileInput.files.length) {
        alert("Please choose at least one file.");
        return;
      }
      setBusy(button, true, "Uploading...");
      const formData = new FormData();
      for (const file of fileInput.files) {
        formData.append("files", file);
      }
      try {
        const response = await fetch("/api/upload", { method: "POST", body: formData });
        const data = await response.json();
        modelStatus.textContent = data.message;
        renderDocs(data.documents);
        fileInput.value = "";
      } finally {
        setBusy(button, false);
      }
    }

    async function clearLibrary() {
      const button = document.getElementById("clearLibraryBtn");
      setBusy(button, true, "Clearing...");
      try {
        const response = await fetch("/api/clear-library", { method: "POST" });
        const data = await response.json();
        modelStatus.textContent = data.message;
        renderDocs(data.documents);
        summaryOutput.textContent = "Summary output will appear here.";
        chatLog.innerHTML = "";
      } finally {
        setBusy(button, false);
      }
    }

    async function generateSummary() {
      const button = document.getElementById("summaryBtn");
      const docs = selectedDocs();
      if (!docs.length) {
        alert("Please select at least one document.");
        return;
      }
      setBusy(button, true, "Generating...");
      summaryOutput.textContent = "Generating summary...";
      try {
        const response = await fetch("/api/summary", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ documents: docs, mode: modeSelect.value })
        });
        const data = await response.json();
        summaryOutput.textContent = data.summary;
      } finally {
        setBusy(button, false);
      }
    }

    async function sendChat() {
      const button = document.getElementById("chatBtn");
      const message = chatInput.value.trim();
      if (!message) {
        return;
      }
      appendChat("user", message);
      chatInput.value = "";
      setBusy(button, true, "Answering...");
      try {
        const response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: message, documents: selectedDocs() })
        });
        const data = await response.json();
        appendChat("assistant", data.answer);
      } finally {
        setBusy(button, false);
      }
    }

    document.getElementById("checkModelBtn").addEventListener("click", checkModel);
    document.getElementById("refreshBtn").addEventListener("click", loadStatus);
    document.getElementById("clearLibraryBtn").addEventListener("click", clearLibrary);
    document.getElementById("uploadBtn").addEventListener("click", uploadFiles);
    document.getElementById("summaryBtn").addEventListener("click", generateSummary);
    document.getElementById("chatBtn").addEventListener("click", sendChat);
    document.getElementById("clearChatBtn").addEventListener("click", () => { chatLog.innerHTML = ""; });
    loadStatus();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(DEMO_HTML)


@app.get("/api/status")
def status():
    return {
        "model": rag_system.llm_model,
        "documents": get_demo_documents(),
    }


@app.post("/api/model-check")
def model_check():
    try:
        response = rag_system.llm.invoke([{"role": "user", "content": "Please reply with exactly: model connection ok."}])
        return {
            "message": (
                f"Model: {rag_system.llm_model}\n"
                f"Reply: {str(response.content).strip()}"
            )
        }
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"message": format_runtime_error(exc, rag_system.llm_model)},
        )


@app.post("/api/upload")
def upload(files: list[UploadFile] = File(...)):
    saved_paths = []
    try:
        for upload_file in files:
            saved_paths.append(save_upload_file(upload_file))
        added, skipped = material_manager.add_documents(saved_paths, progress_callback=None)
        return {
            "message": f"Added {added} document(s), skipped {skipped}.",
            "documents": get_demo_documents(),
        }
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"message": format_runtime_error(exc, rag_system.llm_model)},
        )


@app.post("/api/clear-library")
def clear_library():
    try:
        material_manager.clear_all()
        rag_system.reset_thread()
        rag_system.clear_active_documents()
        return {
            "message": "Library cleared.",
            "documents": get_demo_documents(),
        }
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"message": format_runtime_error(exc, rag_system.llm_model)},
        )


@app.post("/api/summary")
async def summary(payload: dict):
    documents = normalize_selected_documents(payload.get("documents") or [])
    mode_key = payload.get("mode") or "course_outline"
    summary_mode = SUMMARY_MODE_MAP.get(mode_key, SUMMARY_MODE_MAP["course_outline"])

    if not documents:
        return {"summary": "Please select at least one document."}

    try:
        result = material_manager.summarize_documents(
            documents,
            summary_mode=summary_mode,
            progress_callback=None,
        )
        return {"summary": result}
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"summary": format_runtime_error(exc, rag_system.llm_model)},
        )


@app.post("/api/chat")
async def chat(payload: dict):
    message = str(payload.get("message") or "").strip()
    documents = normalize_selected_documents(payload.get("documents") or [])
    if not message:
        return {"answer": "Please enter a question."}

    try:
        answer = run_rag_chat(message, documents)
        return {"answer": answer}
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"answer": format_runtime_error(exc, rag_system.llm_model)},
        )
