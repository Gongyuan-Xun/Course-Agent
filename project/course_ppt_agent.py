# -*- coding: utf-8 -*-
import json
import os
import re
import shutil
import uuid
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List
from contextlib import redirect_stdout

import io

import gradio as gr
import numpy as np
import pymupdf
import httpx
import config
from core.chat_interface import ChatInterface
from core.observability import Observability
from db.parent_store_manager import ParentStoreManager
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langchain_qdrant import FastEmbedSparse, QdrantVectorStore, RetrievalMode
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from rag_agent.graph import create_agent_graph
from utils import clear_directory_contents


BASE_DIR = os.path.dirname(os.path.dirname(__file__))
COURSE_APP_NAME = "CoursePPT-Agent"
COURSE_COLLECTION_NAME = "course_material_child_chunks"
COURSE_MARKDOWN_DIR = os.path.join(BASE_DIR, "course_markdown_docs")
COURSE_PARENT_STORE_PATH = os.path.join(BASE_DIR, "course_parent_store")
COURSE_OLLAMA_MODEL = os.environ.get("COURSE_OLLAMA_MODEL", "qwen3-vl:4b-instruct")
HF_CACHE_BASE_DIR = os.path.join(
    os.path.expanduser("~"),
    ".cache",
    "huggingface",
    "hub",
)
SOURCE_META_SUFFIX = ".source.json"
SUMMARY_CHUNK_SIZE = 6000
SUMMARY_CHUNK_OVERLAP = 600
PPTX_SYMBOL_CHAR_MAP = {
    "\ue004": "",
    "\uf061": "α",
    "\uf064": "δ",
    "\uf065": "ε",
    "\uf06c": "λ",
    "\uf070": "π",
    "\uf071": "θ",
    "\uf075": "v",
    "\uf0a2": "′",
    "\uf0b0": "°",
    "\uf0b2": "″",
    "\uf0b9": "≠",
}
FORMULA_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9α-ωΑ-Ω°′″=+\-*/^_().,:;<>≤≥≠~%`|]+$")
PUA_CHAR_PATTERN = re.compile(r"[\ue000-\uf8ff]")
SUMMARY_MODES = {
    "课程梳理": "生成结构化课程梳理，帮助学生从整体到细节理解本次课的核心内容。",
    "考试复习": "优先提炼高频考点、定义、公式、机制、流程和容易混淆的细节，适合考前复习。",
}
PPTX_XML_NAMESPACES = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
}
SECTION_SUMMARY_PROMPT = """你正在帮助学生复习一份课程讲义。
请仅根据给定片段的原文内容，对这一部分做知识提炼。

重点关注：
- 核心概念、主题和结论
- 定义、公式、定律、术语
- 关键步骤、机制、推导逻辑或案例
- 容易混淆、容易遗漏、适合考试出的细节

输出要求：
- 使用简洁的中文
- 用 markdown 项目符号输出
- 信息密度高，但不要编造原文没有的信息
- 不要出现“本节讲了”“这一部分主要介绍了”这类空话
"""
FINAL_SUMMARY_PROMPT = """你是 CoursePPT-Agent，一名面向学生复习的课程助教。
你只能使用提供给你的分段总结，不能添加外部知识。

请用中文输出一份适合复习的 markdown 总结，并在内容存在时尽量按照下面结构组织：
# 课程总结
## 整体脉络
## 核心知识点
## 重要定义与公式
## 关键过程 / 机制 / 例子
## 易错点与易混点
## 复习清单
## 可能的考试题

规则：
- 保持准确、简洁、适合复习
- 合并重复信息，不要机械重复
- 如果某一类内容没有足够依据，就省略该小节
- “可能的考试题”要基于材料内容本身来设计，题目要具体
"""

OLLAMA_CONNECTION_HINT = """无法连接到本地 Ollama 服务，所以总结还没有真正生成出来。

请先确认下面几点：
- `ollama` 已安装，并且命令行可以执行 `ollama list`
- Ollama 服务已经启动
- 配置里的模型 `{model_name}` 已经拉取完成

常见启动方式：
```powershell
ollama serve
ollama list
```

如果你是用自定义地址启动的 Ollama，还需要确认当前 Python 进程能访问到对应的 `OLLAMA_HOST`。

原始报错：
```text
{error_message}
```"""


def apply_fastembed_int64_patch():
    try:
        from fastembed.common.onnx_model import OnnxModel
        from fastembed.sparse.bm25 import Bm25
    except Exception:
        return

    if getattr(OnnxModel, "_course_ppt_int64_patch_applied", False):
        return

    original_preprocess = OnnxModel._preprocess_onnx_input

    def patched_preprocess(self, onnx_input, **kwargs):
        processed_input = original_preprocess(self, onnx_input, **kwargs)
        patched_input = {}
        for key, value in processed_input.items():
            if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.integer):
                patched_input[key] = value.astype(np.int64, copy=False)
            else:
                patched_input[key] = value
        return patched_input

    OnnxModel._preprocess_onnx_input = patched_preprocess
    OnnxModel._course_ppt_int64_patch_applied = True

    original_bm25_query_embed = Bm25.query_embed

    def patched_bm25_query_embed(self, query, **kwargs):
        for sparse_embedding in original_bm25_query_embed(self, query, **kwargs):
            if isinstance(sparse_embedding.indices, np.ndarray) and sparse_embedding.indices.dtype != np.int64:
                sparse_embedding.indices = sparse_embedding.indices.astype(np.int64, copy=False)
            yield sparse_embedding

    Bm25.query_embed = patched_bm25_query_embed


class TorchSentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        model_path = self._resolve_local_model_path(model_name)
        self.client = SentenceTransformer(
            model_path,
            backend="torch",
            local_files_only=True,
        )

    @staticmethod
    def _resolve_local_model_path(model_name: str) -> str:
        model_cache_dir = os.path.join(
            HF_CACHE_BASE_DIR,
            "models--" + model_name.replace("/", "--"),
            "snapshots",
        )
        if not os.path.isdir(model_cache_dir):
            return model_name

        snapshot_dirs = [
            os.path.join(model_cache_dir, entry)
            for entry in os.listdir(model_cache_dir)
            if os.path.isdir(os.path.join(model_cache_dir, entry))
        ]
        if not snapshot_dirs:
            return model_name
        snapshot_dirs.sort()
        return snapshot_dirs[-1]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        cleaned_texts = [text.replace("\n", " ") for text in texts]
        embeddings = self.client.encode(
            cleaned_texts,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def safe_pdf_to_markdown(pdf_path: Path, output_path: Path) -> Path:
    doc = pymupdf.open(str(pdf_path))
    markdown_lines = [f"# {pdf_path.stem}", ""]

    for page_index, page in enumerate(doc, start=1):
        markdown_lines.extend([f"## Page {page_index}", ""])
        page_text = page.get_text("text")
        cleaned_lines = [line.strip() for line in page_text.splitlines() if line.strip()]

        if not cleaned_lines:
            markdown_lines.extend(["- No extractable text found on this page.", ""])
            continue

        for line in cleaned_lines:
            markdown_lines.append(line)
        markdown_lines.append("")

    output_path.write_text("\n".join(markdown_lines), encoding="utf-8")
    return output_path


def format_runtime_error(exc: Exception, model_name: str) -> str:
    error_message = str(exc).strip() or repr(exc)
    if isinstance(exc, httpx.ConnectError) or "WinError 10061" in error_message:
        return OLLAMA_CONNECTION_HINT.format(
            model_name=model_name,
            error_message=error_message,
        )

    return (
        "生成过程中遇到了错误。\n\n"
        "```text\n"
        f"{error_message}\n"
        "```"
    )


class CourseToolFactory:
    def __init__(self, collection, parent_store_manager):
        self.collection = collection
        self.parent_store_manager = parent_store_manager
        self.active_documents = None
        self.vector_score_threshold = None

    def set_active_documents(self, document_names):
        selected_names = sorted({name for name in (document_names or []) if name})
        self.active_documents = selected_names or None

    def clear_active_documents(self):
        self.active_documents = None

    def _build_document_filter(self):
        if not self.active_documents:
            return None

        return qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="metadata.source",
                    match=qmodels.MatchAny(any=self.active_documents),
                )
            ]
        )

    @staticmethod
    def _dedupe_preserve_order(items):
        return list(dict.fromkeys(item for item in items if item))

    @staticmethod
    def _extract_locations_from_text(text: str) -> list[str]:
        if not text:
            return []
        return CourseToolFactory._dedupe_preserve_order(
            re.findall(r"(?:^|\n)##\s*(Slide\s+\d+|Page\s+\d+)", text, flags=re.IGNORECASE)
        )

    def _extract_locations_from_metadata(self, metadata: dict | None) -> list[str]:
        if not metadata:
            return []

        raw_values = []
        for key in ("H2", "H3"):
            value = metadata.get(key)
            if isinstance(value, str):
                raw_values.append(value)

        locations = []
        for raw_value in raw_values:
            locations.extend(re.findall(r"(Slide\s+\d+|Page\s+\d+)", raw_value, flags=re.IGNORECASE))
        return self._dedupe_preserve_order(locations)

    def _find_relevant_locations(self, content: str, matched_terms: list[str], metadata: dict | None = None) -> list[str]:
        locations = self._extract_locations_from_text(content)
        if not locations:
            return self._extract_locations_from_metadata(metadata)

        header_matches = list(re.finditer(r"(?:^|\n)##\s*(Slide\s+\d+|Page\s+\d+)", content, flags=re.IGNORECASE))
        if not header_matches:
            return locations

        matched_locations = []
        lowered_content = content.lower()
        for term in matched_terms:
            position = lowered_content.find(term.lower())
            if position < 0:
                continue

            current_location = None
            for header_match in header_matches:
                if header_match.start() <= position:
                    current_location = header_match.group(1)
                else:
                    break

            if current_location:
                matched_locations.append(current_location)

        return self._dedupe_preserve_order(matched_locations) or locations

    @staticmethod
    def _format_locations(locations: list[str]) -> str:
        cleaned_locations = CourseToolFactory._dedupe_preserve_order(locations)
        if not cleaned_locations:
            return ""
        return ", ".join(cleaned_locations[:10])

    @staticmethod
    def _tokenize_query(query: str) -> list[str]:
        normalized = re.sub(r"[^\w\u4e00-\u9fff]+", " ", (query or "").lower())
        tokens = []
        stop_chars = set("的是了和与及在对把将请问什么哪些怎么为什么多少有没有能否一下这那该个种类主要相关关于内容一下")
        for part in normalized.split():
            if len(part) >= 2:
                tokens.append(part)
            chinese_segments = re.findall(r"[\u4e00-\u9fff]{2,}", part)
            for segment in chinese_segments:
                tokens.append(segment)
                max_ngram = min(6, len(segment))
                for ngram_size in range(2, max_ngram + 1):
                    for start in range(0, len(segment) - ngram_size + 1):
                        ngram = segment[start : start + ngram_size]
                        if any(char in stop_chars for char in ngram):
                            continue
                        tokens.append(ngram)
        unique_tokens = list(dict.fromkeys(tokens))
        unique_tokens.sort(key=lambda item: (-len(item), item))
        return unique_tokens[:40]

    @staticmethod
    def _build_keyword_excerpt(content: str, matched_terms: list[str], max_chars: int = 600) -> str:
        if not content:
            return ""

        start_index = 0
        lowered_content = content.lower()
        for term in matched_terms:
            position = lowered_content.find(term.lower())
            if position >= 0:
                start_index = max(position - 120, 0)
                break

        excerpt = content[start_index : start_index + max_chars].strip()
        if start_index > 0:
            excerpt = "..." + excerpt
        if start_index + max_chars < len(content):
            excerpt = excerpt + "..."
        return excerpt

    def _keyword_search_parent_chunks(self, query: str, limit: int) -> list[dict]:
        keywords = self._tokenize_query(query)
        if not keywords:
            return []

        parents = self.parent_store_manager.load_all_contents(self.active_documents)
        scored_results = []
        for parent in parents:
            content = parent.get("content", "")
            normalized_content = content.lower()
            score = 0
            matched_terms = []
            for keyword in keywords:
                hits = normalized_content.count(keyword)
                if hits > 0:
                    score += hits * min(len(keyword), 6)
                    matched_terms.append(keyword)

            if score > 0:
                locations = self._find_relevant_locations(content, matched_terms, parent.get("metadata", {}))
                scored_results.append(
                    {
                        "parent_id": parent.get("parent_id", ""),
                        "source": parent.get("metadata", {}).get("source", ""),
                        "content": content,
                        "score": score,
                        "matched_terms": matched_terms,
                        "locations": locations,
                    }
                )

        scored_results.sort(key=lambda item: (-item["score"], item["parent_id"]))
        return scored_results[:limit]

    def _search_child_chunks(self, query: str, limit: int) -> str:
        """Search the most relevant child chunks from the course-material collection.

        Args:
            query: The retrieval query.
            limit: Maximum number of chunks to return.
        """
        try:
            results = self.collection.similarity_search(
                query,
                k=max(limit * 2, 8),
                filter=self._build_document_filter(),
                score_threshold=self.vector_score_threshold,
            )
            formatted_results = []
            seen_parent_ids = set()

            fallback_results = self._keyword_search_parent_chunks(query, limit=max(limit * 2, 8))
            for parent in fallback_results:
                if parent["parent_id"] in seen_parent_ids:
                    continue
                seen_parent_ids.add(parent["parent_id"])
                matched_terms = "、".join(parent["matched_terms"][:8])
                locations = self._format_locations(parent.get("locations", []))
                formatted_results.append(
                    f"Parent ID: {parent['parent_id']}\n"
                    f"File Name: {parent['source']}\n"
                    f"Locations: {locations or 'Unknown'}\n"
                    f"Matched Terms: {matched_terms}\n"
                    f"Content: {self._build_keyword_excerpt(parent['content'], parent['matched_terms'])}"
                )
                if len(formatted_results) >= limit:
                    break

            for doc in results:
                parent_id = doc.metadata.get("parent_id", "")
                if parent_id in seen_parent_ids:
                    continue
                seen_parent_ids.add(parent_id)
                locations = self._format_locations(
                    self._find_relevant_locations(
                        doc.page_content,
                        self._tokenize_query(query),
                        doc.metadata,
                    )
                )
                formatted_results.append(
                    f"Parent ID: {parent_id}\n"
                    f"File Name: {doc.metadata.get('source', '')}\n"
                    f"Locations: {locations or 'Unknown'}\n"
                    f"Content: {doc.page_content.strip()}"
                )
                if len(formatted_results) >= limit:
                    break

            if not formatted_results:
                return "NO_RELEVANT_CHUNKS"

            return "\n\n".join(formatted_results)
        except Exception as exc:
            return f"RETRIEVAL_ERROR: {exc}"

    def _retrieve_parent_chunks(self, parent_id: str) -> str:
        """Retrieve the full parent chunk associated with a chunk identifier.

        Args:
            parent_id: The parent chunk identifier to load.
        """
        try:
            parent = self.parent_store_manager.load_content(parent_id)
            if not parent:
                return "NO_PARENT_DOCUMENT"

            locations = self._format_locations(
                self._extract_locations_from_text(parent.get("content", ""))
                or self._extract_locations_from_metadata(parent.get("metadata", {}))
            )
            return (
                f"Parent ID: {parent.get('parent_id', 'n/a')}\n"
                f"File Name: {parent.get('metadata', {}).get('source', 'unknown')}\n"
                f"Locations: {locations or 'Unknown'}\n"
                f"Content: {parent.get('content', '').strip()}"
            )
        except Exception as exc:
            return f"PARENT_RETRIEVAL_ERROR: {exc}"

    def create_tools(self) -> List:
        search_tool = tool("search_child_chunks")(self._search_child_chunks)
        retrieve_tool = tool("retrieve_parent_chunks")(self._retrieve_parent_chunks)
        return [search_tool, retrieve_tool]


class CourseVectorDbManager:
    def __init__(self, db_path=config.QDRANT_DB_PATH):
        apply_fastembed_int64_patch()
        self.client = QdrantClient(path=db_path)
        self.dense_embeddings = TorchSentenceTransformerEmbeddings(model_name=config.DENSE_MODEL)
        self.sparse_embeddings = FastEmbedSparse(model_name=config.SPARSE_MODEL)

    def create_collection(self, collection_name):
        if not self.client.collection_exists(collection_name):
            print(f"Creating collection: {collection_name}...")
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=qmodels.VectorParams(
                    size=len(self.dense_embeddings.embed_query("test")),
                    distance=qmodels.Distance.COSINE,
                ),
                sparse_vectors_config={
                    config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams(),
                },
            )
            print(f"Collection created: {collection_name}")
        else:
            print(f"Collection already exists: {collection_name}")

    def delete_collection(self, collection_name):
        try:
            if self.client.collection_exists(collection_name):
                print(f"Removing existing Qdrant collection: {collection_name}")
                self.client.delete_collection(collection_name)
        except Exception as exc:
            print(f"Warning: could not delete collection {collection_name}: {exc}")

    def get_collection(self, collection_name):
        return QdrantVectorStore(
            client=self.client,
            collection_name=collection_name,
            embedding=self.dense_embeddings,
            sparse_embedding=self.sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            sparse_vector_name=config.SPARSE_VECTOR_NAME,
        )


class CoursePPTRAGSystem:
    def __init__(
        self,
        collection_name=COURSE_COLLECTION_NAME,
        parent_store_path=COURSE_PARENT_STORE_PATH,
        db_path=config.QDRANT_DB_PATH,
    ):
        self.collection_name = collection_name
        self.vector_db = CourseVectorDbManager(db_path=db_path)
        self.parent_store = ParentStoreManager(store_path=parent_store_path)
        self.observability = Observability()
        self.agent_graph = None
        self.tool_factory = None
        self.llm_model = COURSE_OLLAMA_MODEL
        self.llm = ChatOllama(model=self.llm_model, temperature=config.LLM_TEMPERATURE)
        self.thread_id = str(uuid.uuid4())
        self.recursion_limit = config.GRAPH_RECURSION_LIMIT

    def initialize(self):
        self.vector_db.create_collection(self.collection_name)
        collection = self.vector_db.get_collection(self.collection_name)
        self.tool_factory = CourseToolFactory(collection, self.parent_store)
        tools = self.tool_factory.create_tools()
        with redirect_stdout(io.StringIO()):
            self.agent_graph = create_agent_graph(self.llm, tools)

    def get_config(self):
        cfg = {"configurable": {"thread_id": self.thread_id}, "recursion_limit": self.recursion_limit}
        handler = self.observability.get_handler()
        if handler:
            cfg["callbacks"] = [handler]
        return cfg

    def reset_thread(self):
        try:
            self.agent_graph.checkpointer.delete_thread(self.thread_id)
        except Exception as exc:
            print(f"Warning: Could not delete thread {self.thread_id}: {exc}")
        self.thread_id = str(uuid.uuid4())

    def set_active_documents(self, document_names):
        if self.tool_factory is not None:
            self.tool_factory.set_active_documents(document_names)

    def clear_active_documents(self):
        if self.tool_factory is not None:
            self.tool_factory.clear_active_documents()


class CourseChunker:
    def __init__(self):
        self.parent_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=config.HEADERS_TO_SPLIT_ON,
            strip_headers=False,
        )
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHILD_CHUNK_SIZE,
            chunk_overlap=config.CHILD_CHUNK_OVERLAP,
        )
        self.min_parent_size = config.MIN_PARENT_SIZE
        self.max_parent_size = config.MAX_PARENT_SIZE

    def create_chunks_single(self, md_path, source_name=None):
        doc_path = Path(md_path)
        with open(doc_path, "r", encoding="utf-8") as file_handle:
            parent_chunks = self.parent_splitter.split_text(file_handle.read())

        merged_parents = self._merge_small_parents(parent_chunks)
        split_parents = self._split_large_parents(merged_parents)
        cleaned_parents = self._clean_small_chunks(split_parents)

        all_parent_chunks = []
        all_child_chunks = []
        resolved_source = source_name or doc_path.name
        for index, parent_chunk in enumerate(cleaned_parents):
            parent_id = f"{doc_path.stem}_parent_{index}"
            parent_chunk.metadata.update({"source": resolved_source, "parent_id": parent_id})
            all_parent_chunks.append((parent_id, parent_chunk))
            all_child_chunks.extend(self.child_splitter.split_documents([parent_chunk]))

        return all_parent_chunks, all_child_chunks

    def _merge_small_parents(self, chunks):
        if not chunks:
            return []

        merged = []
        current = None
        for chunk in chunks:
            if current is None:
                current = chunk
            else:
                current.page_content += "\n\n" + chunk.page_content
                for key, value in chunk.metadata.items():
                    if key in current.metadata:
                        current.metadata[key] = f"{current.metadata[key]} -> {value}"
                    else:
                        current.metadata[key] = value

            if len(current.page_content) >= self.min_parent_size:
                merged.append(current)
                current = None

        if current:
            if merged:
                merged[-1].page_content += "\n\n" + current.page_content
                for key, value in current.metadata.items():
                    if key in merged[-1].metadata:
                        merged[-1].metadata[key] = f"{merged[-1].metadata[key]} -> {value}"
                    else:
                        merged[-1].metadata[key] = value
            else:
                merged.append(current)

        return merged

    def _split_large_parents(self, chunks):
        split_chunks = []
        for chunk in chunks:
            if len(chunk.page_content) <= self.max_parent_size:
                split_chunks.append(chunk)
            else:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.max_parent_size,
                    chunk_overlap=config.CHILD_CHUNK_OVERLAP,
                )
                split_chunks.extend(splitter.split_documents([chunk]))
        return split_chunks

    def _clean_small_chunks(self, chunks):
        cleaned = []
        for index, chunk in enumerate(chunks):
            if len(chunk.page_content) < self.min_parent_size:
                if cleaned:
                    cleaned[-1].page_content += "\n\n" + chunk.page_content
                    for key, value in chunk.metadata.items():
                        if key in cleaned[-1].metadata:
                            cleaned[-1].metadata[key] = f"{cleaned[-1].metadata[key]} -> {value}"
                        else:
                            cleaned[-1].metadata[key] = value
                elif index < len(chunks) - 1:
                    chunks[index + 1].page_content = chunk.page_content + "\n\n" + chunks[index + 1].page_content
                    for key, value in chunk.metadata.items():
                        if key in chunks[index + 1].metadata:
                            chunks[index + 1].metadata[key] = f"{value} -> {chunks[index + 1].metadata[key]}"
                        else:
                            chunks[index + 1].metadata[key] = value
                else:
                    cleaned.append(chunk)
            else:
                cleaned.append(chunk)
        return cleaned


class CourseMaterialManager:
    def __init__(self, rag_system, markdown_dir=COURSE_MARKDOWN_DIR):
        self.rag_system = rag_system
        self.markdown_dir = Path(markdown_dir)
        self.markdown_dir.mkdir(parents=True, exist_ok=True)
        self.chunker = CourseChunker()
        self.summary_splitter = RecursiveCharacterTextSplitter(
            chunk_size=SUMMARY_CHUNK_SIZE,
            chunk_overlap=SUMMARY_CHUNK_OVERLAP,
        )

    def _source_meta_path(self, md_path: Path) -> Path:
        return md_path.with_suffix(SOURCE_META_SUFFIX)

    def _write_source_metadata(self, md_path: Path, source_name: str) -> None:
        meta_path = self._source_meta_path(md_path)
        meta_path.write_text(
            json.dumps({"source_name": source_name}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _read_source_name(self, md_path: Path) -> str:
        meta_path = self._source_meta_path(md_path)
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                source_name = data.get("source_name")
                if source_name:
                    return source_name
            except Exception:
                pass
        return f"{md_path.stem}.pdf"

    def _cleanup_generated_files(self, md_path: Path) -> None:
        if md_path.exists():
            md_path.unlink()
        meta_path = self._source_meta_path(md_path)
        if meta_path.exists():
            meta_path.unlink()

    def _get_markdown_path(self, document_name: str):
        if not document_name:
            return None
        for md_path in sorted(self.markdown_dir.glob("*.md")):
            if self._read_source_name(md_path) == document_name:
                return md_path
        stem_match = self.markdown_dir / f"{Path(document_name).stem}.md"
        if stem_match.exists():
            return stem_match
        return None

    def _pptx_output_path(self, source_path: Path) -> Path:
        return (self.markdown_dir / source_path.stem).with_suffix(".md")

    @staticmethod
    def _normalize_pptx_text_fragment(text: str) -> str:
        normalized = text.translate(str.maketrans(PPTX_SYMBOL_CHAR_MAP))
        normalized = PUA_CHAR_PATTERN.sub("", normalized)
        normalized = normalized.replace("＝", "=")
        normalized = normalized.replace("〔", "[").replace("〕", "]")
        normalized = normalized.replace("（", "(").replace("）", ")")
        normalized = re.sub(r"\s+", " ", normalized)
        return normalized.strip()

    @staticmethod
    def _is_formula_token(text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        if FORMULA_TOKEN_PATTERN.fullmatch(stripped):
            return True
        return any(char in stripped for char in "αβγδεζηθικλμνξοπρστυφχψωπλδθε°′″≠=<>/+-*^")

    @staticmethod
    def _looks_formula_line(text: str) -> bool:
        stripped = text.strip()
        if not stripped:
            return False
        return any(char in stripped for char in "αβγδεζηθικλμνξοπρστυφχψωπλδθε°′″≠=<>/+-*^_") or bool(
            re.search(r"\b[A-Za-z]+_[A-Za-z0-9]+\b", stripped)
        )

    @classmethod
    def _normalize_formula_expression(cls, expression: str) -> str:
        normalized = cls._normalize_pptx_text_fragment(expression)
        normalized = re.sub(r"\s*([=<>≠+\-*/])\s*", r" \1 ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        normalized = re.sub(r"\b([A-Za-z]{2,})\s+(\d+)\b", r"\1\2", normalized)
        normalized = re.sub(r"\b(cos|sin|tan)\s*2\s*([A-Za-zΑ-Ωα-ω])\b", r"\1^2 \2", normalized)
        normalized = re.sub(r"\b([InNvVEEDABkK])\s+(0|1|2|3|o|e|x|y|z)\b", r"\1_\2", normalized)
        normalized = re.sub(r"\b([A-Za-zΑ-Ωα-ω])\s+(′|″)\b", r"\1\2", normalized)
        normalized = re.sub(r"\b([0-9]+)\s+(π|α|β|γ|δ|θ|λ)\b", r"\1\2", normalized)
        normalized = re.sub(r"\bn_0\b", "n_o", normalized)
        normalized = re.sub(r"\bv_0\b", "v_o", normalized)
        normalized = re.sub(r"\b([A-Za-zΑ-Ωα-ω]_[A-Za-z0-9]+)\s+\.\s+([A-Za-zΑ-Ωα-ω]_[A-Za-z0-9]+)\b", r"\1, \2", normalized)
        normalized = re.sub(r"=\s*-\s*", "= -", normalized)
        normalized = re.sub(r"\(\s+", "(", normalized)
        normalized = re.sub(r"\s+\)", ")", normalized)
        normalized = re.sub(r"\s*/\s*", "/", normalized)
        normalized = re.sub(r"(?<=[0-9A-Za-zα-ωΑ-Ω°′″)])(?=[\u4e00-\u9fff])", " ", normalized)
        normalized = re.sub(r"(?<=[\u4e00-\u9fff])(?=[A-Za-zα-ωΑ-Ω0-9(])", " ", normalized)
        normalized = normalized.replace(" - ", "-")
        return normalized.strip()

    @classmethod
    def _collapse_formula_bullets(cls, markdown_lines: list[str]) -> list[str]:
        normalized_lines = []
        formula_buffer = []

        def flush_formula_buffer():
            nonlocal formula_buffer
            if not formula_buffer:
                return
            normalized_lines.append(f"- {cls._normalize_formula_expression(' '.join(formula_buffer))}")
            formula_buffer = []

        for raw_line in markdown_lines:
            line = raw_line.rstrip()
            if not line.startswith("- "):
                flush_formula_buffer()
                normalized_lines.append(cls._normalize_pptx_text_fragment(line) if line else "")
                continue

            content = cls._normalize_pptx_text_fragment(line[2:])
            if not content:
                continue
            if cls._is_formula_token(content):
                formula_buffer.append(content)
                continue

            flush_formula_buffer()
            normalized_lines.append(f"- {content}")

        flush_formula_buffer()
        return normalized_lines

    @classmethod
    def _merge_continuation_bullets(cls, markdown_lines: list[str]) -> list[str]:
        merged_lines = []
        for raw_line in markdown_lines:
            if not raw_line.startswith("- "):
                merged_lines.append(raw_line)
                continue

            content = raw_line[2:].strip()
            if not content:
                continue
            previous_is_formula = bool(merged_lines and merged_lines[-1].startswith("- ") and cls._looks_formula_line(merged_lines[-1][2:]))
            if (
                merged_lines
                and merged_lines[-1].startswith("- ")
                and re.fullmatch(r"[，。；：、)\]】】]?", content) is None
                and len(content) <= 2
                and re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9_′″°]+", content)
                and not merged_lines[-1].endswith(("。", "：", "；"))
            ):
                separator = " " if previous_is_formula else ""
                merged_lines[-1] = f"{merged_lines[-1]}{separator}{content}"
                continue

            if merged_lines and merged_lines[-1].startswith("- ") and content in {"。", "，", "；", "：", ")", "]"}:
                merged_lines[-1] = f"{merged_lines[-1]}{content}"
                continue

            merged_lines.append(f"- {content}")

        return merged_lines

    @classmethod
    def _normalize_markdown_content(cls, raw_markdown: str) -> str:
        if not raw_markdown.strip():
            return raw_markdown

        normalized_lines = [cls._normalize_pptx_text_fragment(line) for line in raw_markdown.splitlines()]
        normalized_lines = cls._collapse_formula_bullets(normalized_lines)
        normalized_lines = cls._merge_continuation_bullets(normalized_lines)
        normalized_text = "\n".join(normalized_lines)
        normalized_text = re.sub(r"\n{3,}", "\n\n", normalized_text)
        return normalized_text.strip() + "\n"

    def _normalize_markdown_file(self, md_path: Path) -> bool:
        original = md_path.read_text(encoding="utf-8")
        normalized = self._normalize_markdown_content(original)
        if normalized != original:
            md_path.write_text(normalized, encoding="utf-8")
            return True
        return False

    def _rebuild_index_from_markdown(self) -> None:
        self.rag_system.parent_store.clear_store()
        self.rag_system.vector_db.delete_collection(self.rag_system.collection_name)
        self.rag_system.vector_db.create_collection(self.rag_system.collection_name)
        collection = self.rag_system.vector_db.get_collection(self.rag_system.collection_name)

        for md_path in sorted(self.markdown_dir.glob("*.md")):
            source_name = self._read_source_name(md_path)
            parent_chunks, child_chunks = self.chunker.create_chunks_single(md_path, source_name=source_name)
            if not child_chunks:
                continue
            collection.add_documents(child_chunks)
            self.rag_system.parent_store.save_many(parent_chunks)

    def repair_existing_markdown_documents(self) -> bool:
        changed = False
        for md_path in sorted(self.markdown_dir.glob("*.md")):
            changed = self._normalize_markdown_file(md_path) or changed

        if changed:
            self._rebuild_index_from_markdown()
        return changed

    def rebuild_index_from_markdown(self) -> None:
        self._rebuild_index_from_markdown()

    def _extract_pptx_text(self, pptx_path: Path):
        slide_texts = []
        with zipfile.ZipFile(pptx_path) as archive:
            slide_files = sorted(
                [name for name in archive.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)],
                key=lambda name: int(re.search(r"slide(\d+)\.xml$", name).group(1)),
            )
            for slide_file in slide_files:
                root = ET.fromstring(archive.read(slide_file))
                slide_lines = []
                for node in root.findall(".//a:t", PPTX_XML_NAMESPACES):
                    if node.text:
                        text = self._normalize_pptx_text_fragment(node.text)
                        if text:
                            slide_lines.append(text)
                slide_texts.append(slide_lines)
        return slide_texts

    def _pptx_to_markdown(self, source_path: Path) -> Path:
        slide_texts = self._extract_pptx_text(source_path)
        markdown_lines = [f"# {source_path.stem}", ""]
        if not slide_texts:
            markdown_lines.extend(["No extractable slide text was found.", ""])

        for index, slide_lines in enumerate(slide_texts, start=1):
            markdown_lines.extend([f"## Slide {index}", ""])
            if not slide_lines:
                markdown_lines.extend(["- No text extracted from this slide.", ""])
                continue

            markdown_lines.extend([f"**Title:** {slide_lines[0]}", ""])
            if len(slide_lines) > 1:
                markdown_lines.extend(["### Key Points", ""])
                for line in slide_lines[1:]:
                    markdown_lines.append(f"- {line}")
            else:
                markdown_lines.append("- No additional text extracted.")
            markdown_lines.append("")

        output_path = self._pptx_output_path(source_path)
        output_path.write_text(self._normalize_markdown_content("\n".join(markdown_lines)), encoding="utf-8")
        return output_path

    def _convert_to_markdown(self, source_path: Path) -> Path:
        suffix = source_path.suffix.lower()
        md_path = self._pptx_output_path(source_path)

        if suffix == ".md":
            shutil.copy(source_path, md_path)
            return md_path
        if suffix == ".pdf":
            safe_pdf_to_markdown(source_path, md_path)
            return md_path
        if suffix == ".pptx":
            return self._pptx_to_markdown(source_path)
        if suffix == ".ppt":
            raise ValueError("Legacy .ppt files are not supported yet. Please save the file as .pptx or PDF first.")
        raise ValueError(f"Unsupported file type: {suffix}")

    def add_documents(self, document_paths, progress_callback=None):
        if not document_paths:
            return 0, 0

        document_paths = [document_paths] if isinstance(document_paths, str) else document_paths
        supported_suffixes = {".pdf", ".md", ".ppt", ".pptx"}
        document_paths = [path for path in document_paths if path and Path(path).suffix.lower() in supported_suffixes]
        if not document_paths:
            return 0, 0

        added = 0
        skipped = 0
        for index, document_path in enumerate(document_paths):
            source_path = Path(document_path)
            md_path = self._pptx_output_path(source_path)

            if progress_callback:
                progress_callback((index + 1) / len(document_paths), f"Processing {source_path.name}")

            if md_path.exists():
                skipped += 1
                continue

            try:
                self._convert_to_markdown(source_path)
                self._normalize_markdown_file(md_path)
                self._write_source_metadata(md_path, source_path.name)
                parent_chunks, child_chunks = self.chunker.create_chunks_single(md_path, source_name=source_path.name)

                if not child_chunks:
                    self._cleanup_generated_files(md_path)
                    skipped += 1
                    continue

                collection = self.rag_system.vector_db.get_collection(self.rag_system.collection_name)
                collection.add_documents(child_chunks)
                self.rag_system.parent_store.save_many(parent_chunks)
                added += 1
            except Exception as exc:
                print(f"Error processing {document_path}: {exc}")
                self._cleanup_generated_files(md_path)
                skipped += 1

        return added, skipped

    def get_available_documents(self):
        if not self.markdown_dir.exists():
            return []
        return sorted(self._read_source_name(md_path) for md_path in self.markdown_dir.glob("*.md"))

    def _summarize_markdown(self, document_label, raw_markdown, summary_mode="课程梳理", progress_callback=None):
        if not raw_markdown:
            return "没有提取到可用于总结的文本内容。"

        chunks = self.summary_splitter.split_text(raw_markdown.strip())
        if not chunks:
            chunks = [raw_markdown]

        mode_instruction = SUMMARY_MODES.get(summary_mode, SUMMARY_MODES["课程梳理"])
        section_summaries = []
        total_steps = len(chunks) + 1

        for index, chunk in enumerate(chunks, start=1):
            if progress_callback:
                progress_callback((index - 1) / total_steps, f"正在总结第 {index}/{len(chunks)} 段")

            response = self.rag_system.llm.invoke(
                [
                    SystemMessage(content=SECTION_SUMMARY_PROMPT),
                    HumanMessage(
                        content=(
                            f"Document: {document_label}\n"
                            f"Summary mode: {mode_instruction}\n"
                            f"Section {index} of {len(chunks)}:\n\n{chunk}"
                        )
                    ),
                ]
            )
            section_summaries.append(f"### 第 {index} 段\n{response.content.strip()}")

        if progress_callback:
            progress_callback((total_steps - 1) / total_steps, "正在合并分段总结")

        section_summaries_text = "\n\n".join(section_summaries)
        final_response = self.rag_system.llm.invoke(
            [
                SystemMessage(content=FINAL_SUMMARY_PROMPT),
                HumanMessage(
                    content=(
                        f"Document: {document_label}\n"
                        f"Summary mode: {mode_instruction}\n\n"
                        f"Section summaries:\n\n{section_summaries_text}"
                    )
                ),
            ]
        )

        if progress_callback:
            progress_callback(1.0, "总结已生成")

        return final_response.content.strip()

    def summarize_document(self, document_name, summary_mode="课程梳理", progress_callback=None):
        md_path = self._get_markdown_path(document_name)
        if md_path is None:
            raise FileNotFoundError(f"Document not found: {document_name}")

        raw_markdown = md_path.read_text(encoding="utf-8").strip()
        return self._summarize_markdown(
            document_name,
            raw_markdown,
            summary_mode=summary_mode,
            progress_callback=progress_callback,
        )

    def summarize_documents(self, document_names, summary_mode="课程梳理", progress_callback=None):
        if isinstance(document_names, str):
            document_names = [document_names]

        selected_names = [name for name in (document_names or []) if name]
        if not selected_names:
            return "请先选择至少一份资料。"

        combined_sections = []
        for name in selected_names:
            md_path = self._get_markdown_path(name)
            if md_path is None:
                raise FileNotFoundError(f"Document not found: {name}")

            raw_markdown = md_path.read_text(encoding="utf-8").strip()
            if raw_markdown:
                combined_sections.append(f"# 资料：{name}\n\n{raw_markdown}")

        combined_markdown = "\n\n".join(combined_sections).strip()
        document_label = "、".join(selected_names)
        return self._summarize_markdown(
            document_label,
            combined_markdown,
            summary_mode=summary_mode,
            progress_callback=progress_callback,
        )

    def build_compact_course_context(self, document_names=None, max_chars=14000):
        selected_names = [name for name in (document_names or self.get_available_documents()) if name]
        if not selected_names:
            return ""

        sections = []
        total_chars = 0
        for name in selected_names:
            md_path = self._get_markdown_path(name)
            if md_path is None:
                continue

            raw_markdown = md_path.read_text(encoding="utf-8").strip()
            if not raw_markdown:
                continue

            lines = [line.strip() for line in raw_markdown.splitlines() if line.strip()]
            condensed_lines = []
            for line in lines:
                if line.startswith("# ") or line.startswith("## Slide") or line.startswith("## Page") or line.startswith("**Title:**"):
                    condensed_lines.append(line)
                elif line.startswith("- ") and len(condensed_lines) < 160:
                    condensed_lines.append(line)

            section_text = f"# 资料：{name}\n\n" + "\n".join(condensed_lines[:220])
            if total_chars + len(section_text) > max_chars and sections:
                break

            sections.append(section_text[:max_chars - total_chars])
            total_chars += len(sections[-1])
            if total_chars >= max_chars:
                break

        return "\n\n".join(sections).strip()

    def clear_all(self):
        self.markdown_dir.mkdir(parents=True, exist_ok=True)
        clear_directory_contents(self.markdown_dir)
        self.rag_system.parent_store.clear_store()
        self.rag_system.vector_db.delete_collection(self.rag_system.collection_name)
        self.rag_system.vector_db.create_collection(self.rag_system.collection_name)


def create_course_ppt_ui():
    rag_system = CoursePPTRAGSystem()
    rag_system.initialize()

    material_manager = CourseMaterialManager(rag_system)
    repaired_existing_docs = material_manager.repair_existing_markdown_documents()
    chat_interface = ChatInterface(rag_system)

    def get_document_choices():
        return material_manager.get_available_documents()

    def normalize_document_selection(document_names):
        choices = set(get_document_choices())
        if isinstance(document_names, str):
            document_names = [document_names]
        return [name for name in (document_names or []) if name in choices]

    def build_dropdown_update(preferred=None, fallback=None):
        choices = get_document_choices()
        value = normalize_document_selection(preferred)
        if not value and fallback in choices:
            value = [fallback]
        return gr.update(choices=choices, value=value)

    def format_file_list():
        files = get_document_choices()
        if not files:
            return "当前还没有导入任何课程资料。"
        return "\n".join(files)

    def upload_handler(files, current_summary_docs, current_chat_docs):
        if not files:
            empty_selection = []
            return (
                None,
                format_file_list(),
                build_dropdown_update(current_summary_docs),
                build_dropdown_update(current_chat_docs),
                empty_selection,
                gr.update(value=""),
            )

        added, skipped = material_manager.add_documents(
            files,
            progress_callback=None,
        )
        latest_file = os.path.basename(files[-1]) if files else None
        summary_selection = normalize_document_selection(current_summary_docs)
        chat_selection = normalize_document_selection(current_chat_docs)
        if not summary_selection and latest_file:
            summary_selection = [latest_file]
        if not chat_selection and latest_file:
            chat_selection = [latest_file]
        gr.Info(f"新增 {added} 份资料，跳过 {skipped} 份")
        return (
            None,
            format_file_list(),
            build_dropdown_update(summary_selection, latest_file),
            build_dropdown_update(chat_selection, latest_file),
            normalize_document_selection(chat_selection),
            gr.update(value=""),
        )

    def refresh_handler(current_summary_docs, current_chat_docs):
        normalized_chat_docs = normalize_document_selection(current_chat_docs)
        return (
            format_file_list(),
            build_dropdown_update(current_summary_docs),
            build_dropdown_update(normalized_chat_docs),
            normalized_chat_docs,
        )

    def clear_handler():
        material_manager.clear_all()
        rag_system.reset_thread()
        rag_system.clear_active_documents()
        gr.Info("已清空课程资料库")
        return format_file_list(), build_dropdown_update(), build_dropdown_update(), [], "", []

    def summarize_handler(document_names, summary_mode):
        if not document_names:
            return "请先选择至少一份资料。"

        try:
            return material_manager.summarize_documents(
                document_names,
                summary_mode=summary_mode,
                progress_callback=None,
            )
        except Exception as exc:
            return format_runtime_error(exc, rag_system.llm_model)

    def should_use_global_course_context(message: str) -> bool:
        normalized_message = (message or "").strip()
        broad_patterns = [
            "这份ppt",
            "这个ppt",
            "整个ppt",
            "整份ppt",
            "整套ppt",
            "这门课",
            "这一讲",
            "这一章",
            "这一节",
            "整体内容",
            "主要内容",
            "讲了什么",
            "整体脉络",
            "课程框架",
            "总结一下",
        ]
        return any(pattern in normalized_message for pattern in broad_patterns)

    def chat_handler(message, history, document_names):
        selected_docs = normalize_document_selection(document_names)
        if selected_docs:
            rag_system.set_active_documents(selected_docs)
        else:
            rag_system.clear_active_documents()

        enriched_message = message
        if should_use_global_course_context(message):
            compact_context = material_manager.build_compact_course_context(selected_docs)
            if compact_context:
                enriched_message = (
                    "以下是课程资料的全局提纲，请优先结合它理解整份 PPT 的范围，再按需检索细节。\n\n"
                    f"{compact_context}\n\n"
                    f"用户问题：{message}"
                )

        for chunk in chat_interface.chat(enriched_message, history):
            yield chunk

    def clear_chat_handler():
        chat_interface.clear_session()

    def chat_scope_change_handler(document_names):
        selected_docs = normalize_document_selection(document_names)
        rag_system.reset_thread()
        rag_system.set_active_documents(selected_docs)
        return selected_docs, []

    def model_healthcheck_handler():
        try:
            response = rag_system.llm.invoke(
                [HumanMessage(content="请只用中文回复这句话：模型连接成功。")]
            )
            return (
                f"当前模型：`{rag_system.llm_model}`\n\n"
                f"模型返回：\n\n{response.content.strip()}"
            )
        except Exception as exc:
            return format_runtime_error(exc, rag_system.llm_model)

    with gr.Blocks(title=COURSE_APP_NAME) as demo:
        gr.Markdown(f"# {COURSE_APP_NAME}")
        gr.Markdown("上传课程 PDF 或 PPTX，自动解析内容，生成复习总结，并支持继续追问知识点。")
        gr.Markdown(f"当前总结模型：`{rag_system.llm_model}`")
        if repaired_existing_docs:
            gr.Markdown("已自动修复现有课程资料中的部分公式/符号抽取问题，并重建索引。")

        with gr.Row():
            model_check_btn = gr.Button("检查模型连接")
            model_check_output = gr.Markdown(value="")

        with gr.Tab("课程资料"):
            gr.Markdown("## 导入文件")
            gr.Markdown("支持 PDF、PPTX 和 Markdown。PPTX 会先按页面提取文本，再转换为 markdown 入库。")

            files_input = gr.File(
                label="上传文件",
                file_count="multiple",
                type="filepath",
                height=200,
                show_label=False,
            )
            add_btn = gr.Button("导入资料", variant="primary")

            gr.Markdown("## 当前资料库")
            file_list = gr.Textbox(
                value=format_file_list(),
                interactive=False,
                lines=8,
                max_lines=12,
                show_label=False,
            )

            with gr.Row():
                refresh_btn = gr.Button("刷新")
                clear_btn = gr.Button("清空资料库", variant="stop")

        with gr.Tab("复习总结"):
            gr.Markdown("## 生成课程总结")
            gr.Markdown("可选择一份或多份资料，让模型基于整份解析后的内容生成单文件总结或合并复习笔记。")

            summary_doc = gr.Dropdown(
                choices=get_document_choices(),
                value=[],
                multiselect=True,
                label="资料（可多选）",
            )
            summary_mode = gr.Radio(
                choices=list(SUMMARY_MODES.keys()),
                value="课程梳理",
                label="总结模式",
            )
            summarize_btn = gr.Button("生成总结", variant="primary")
            summary_output = gr.Markdown(value="")

        with gr.Tab("问答"):
            gr.Markdown("## 课程问答")
            gr.Markdown("可限定问答只检索指定资料；如果不选，默认会检索当前资料库中的全部课程资料。")

            chat_doc_scope = gr.Dropdown(
                choices=get_document_choices(),
                value=[],
                multiselect=True,
                label="问答资料范围（可多选）",
            )
            chat_scope_state = gr.State([])
            chatbot = gr.Chatbot(
                height=720,
                placeholder="可以继续提问概念、公式、推导过程、某一页内容，或者让它帮你做针对性复习。",
                show_label=False,
                layout="bubble",
            )
            chatbot.clear(clear_chat_handler)
            chat_doc_scope.change(chat_scope_change_handler, [chat_doc_scope], [chat_scope_state, chatbot])
            gr.ChatInterface(
                fn=chat_handler,
                chatbot=chatbot,
                additional_inputs=[chat_scope_state],
            )

        add_btn.click(
            upload_handler,
            [files_input, summary_doc, chat_doc_scope],
            [files_input, file_list, summary_doc, chat_doc_scope, chat_scope_state, summary_output],
        )
        refresh_btn.click(
            refresh_handler,
            [summary_doc, chat_doc_scope],
            [file_list, summary_doc, chat_doc_scope, chat_scope_state],
        )
        clear_btn.click(
            clear_handler,
            None,
            [file_list, summary_doc, chat_doc_scope, chat_scope_state, summary_output, chatbot],
        )
        summarize_btn.click(summarize_handler, [summary_doc, summary_mode], summary_output)
        model_check_btn.click(model_healthcheck_handler, None, model_check_output)

    return demo
