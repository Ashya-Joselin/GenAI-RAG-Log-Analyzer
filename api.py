import logging
import textwrap
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from transformers import pipeline

INDEX_PATH = Path("faiss_index")
EMBED_MODEL = "all-MiniLM-L6-v2"
GEN_MODEL = "google/flan-t5-base"
CHUNK_SIZE = 300
CHUNK_OVERLAP = 60
TOP_K = 8
MAX_CONTEXT_CHARS = 1400
MAX_NEW_TOKENS = 180
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

LOG_LEVEL_KEYWORDS = {
    "error": ["error", "failed", "failure", "exception", "critical", "fatal"],
    "warning": ["warn", "warning", "slow", "timeout", "high", "spike"],
    "security": ["sql injection", "unauthorized", "brute force", "blocked", "suspicious", "attack", "injection"],
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("log-analyzer")


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_embeddings()
    get_llm_pipeline()
    yield


app = FastAPI(
    title="GenAI Log Analyzer API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_llm_pipeline():
    return pipeline(
        "text2text-generation",
        model=GEN_MODEL,
        tokenizer=GEN_MODEL,
    )


def load_index() -> FAISS | None:
    if INDEX_PATH.exists():
        return FAISS.load_local(
            str(INDEX_PATH),
            get_embeddings(),
            allow_dangerous_deserialization=True,
        )
    return None


def build_and_save_index(text: str) -> FAISS:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )
    docs: list[Document] = splitter.create_documents([text])
    if not docs:
        raise ValueError("Uploaded file produced no text chunks.")

    db = FAISS.from_documents(docs, get_embeddings())
    INDEX_PATH.mkdir(parents=True, exist_ok=True)
    db.save_local(str(INDEX_PATH))
    return db


def classify_lines(context: str) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {k: [] for k in LOG_LEVEL_KEYWORDS}

    for line in context.splitlines():
        lower = line.lower()
        for category, keywords in LOG_LEVEL_KEYWORDS.items():
            if any(kw in lower for kw in keywords):
                if len(buckets[category]) < 3:
                    buckets[category].append(line.strip())

    return buckets


def build_prompt(query: str, buckets: dict[str, list[str]]) -> str:
    errors = "\n".join(buckets["error"]) or "None detected"
    warnings = "\n".join(buckets["warning"]) or "None detected"
    security = "\n".join(buckets["security"]) or "None detected"

    return textwrap.dedent(f"""
You are a DevOps assistant.

Analyze the categorized issues below and answer clearly.

Question:
{query}

Errors:
{errors}

Warnings:
{warnings}

Security Issues:
{security}

Provide:
- Summary
- Root cause
- Suggested fixes

Answer in bullet points.
""").strip()


def run_analysis(query: str, db: FAISS) -> dict:
    docs = db.similarity_search(query, k=TOP_K)
    context = " ".join(d.page_content for d in docs)[:MAX_CONTEXT_CHARS]
    buckets = classify_lines(context)
    prompt = build_prompt(query, buckets)

    llm = get_llm_pipeline()
    t0 = time.perf_counter()
    output = llm(
        prompt,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False
    )[0]["generated_text"]
    latency = round(time.perf_counter() - t0, 3)

    answer = output.strip()
    if not answer:
        answer = "The model returned an empty response."

    return {
        "answer": answer,
        "chunks_retrieved": len(docs),
        "latency_seconds": latency,
        "classified": {
            "errors": buckets["error"],
            "warnings": buckets["warning"],
            "security": buckets["security"],
        },
    }


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500)


class UploadResponse(BaseModel):
    message: str
    chunks_indexed: int
    file_name: str
    file_size_kb: float


class AnalyzeResponse(BaseModel):
    query: str
    answer: str
    chunks_retrieved: int
    latency_seconds: float
    classified: dict[str, list[str]]


class HealthResponse(BaseModel):
    status: str
    index_exists: bool
    models_loaded: bool


@app.get("/")
def root():
    return {"message": "GenAI Log Analyzer API"}


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        index_exists=INDEX_PATH.exists(),
        models_loaded=bool(get_embeddings() and get_llm_pipeline()),
    )


@app.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_log(file: Annotated[UploadFile, File()]):
    raw = await file.read()

    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(status_code=422, detail="Invalid text file")

    if not text.strip():
        raise HTTPException(status_code=422, detail="Empty file")

    db = build_and_save_index(text)
    chunks = db.index.ntotal

    return UploadResponse(
        message="Log file indexed successfully",
        chunks_indexed=chunks,
        file_name=file.filename or "unknown",
        file_size_kb=round(len(raw) / 1024, 2),
    )


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_logs(request: QueryRequest):
    db = load_index()

    if db is None:
        raise HTTPException(status_code=404, detail="No index found")

    result = run_analysis(request.query, db)

    return AnalyzeResponse(query=request.query, **result)


@app.delete("/index", status_code=status.HTTP_204_NO_CONTENT)
def delete_index():
    import shutil
    if INDEX_PATH.exists():
        shutil.rmtree(INDEX_PATH)