"""
rag_engine.py

Core RAG pipeline for the YouTube RAG Chatbot.

Design decisions (worth knowing cold for an interview):

1. Chunking preserves timestamps.
   The original tutorial flattens the whole transcript into one string,
   splits it with RecursiveCharacterTextSplitter, and loses all timing
   info in the process. Here, transcript snippets are merged into
   ~CHUNK_CHAR_SIZE-character windows *before* embedding, and each chunk
   keeps the start time of its first snippet as metadata. That lets the
   app cite "this answer came from ~2:14 in the video" and link straight
   to that timestamp — which is the actual point of grounding an answer,
   not just retrieving *some* relevant text.

2. No overlap between chunks (a deliberate simplification, not an
   oversight). Overlap helps when a sentence gets cut mid-thought at a
   chunk boundary, but it complicates timestamp attribution (which chunk
   does an overlapping sentence "belong" to?). For a ~10-20 min video
   transcript, non-overlapping ~1000-character windows keep enough
   context per chunk that boundary-splitting rarely loses meaning. For
   much longer or denser transcripts, this trade-off would need
   revisiting - noted in the README as a known limitation.

3. FAISS (in-memory, local) rather than a hosted vector DB. This is a
   single-user, single-session tool - there's no case for network
   latency or a managed service here.

4. Free-tier stack: embeddings run locally via a HuggingFace
   sentence-transformer (no API key, no cost, no network call per chunk),
   and the LLM call goes to Groq's free tier (fast inference, no card
   required). The trade-off: local embeddings are slower on the very
   first run (the model downloads once, ~90MB) and are a smaller/weaker
   embedding model than OpenAI's, so retrieval quality is a notch below
   a paid setup - acceptable for a free portfolio project, worth naming
   as a known trade-off in an interview rather than hiding it.
"""

import os
import re
from dataclasses import dataclass

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

load_dotenv()

CHUNK_CHAR_SIZE = 1000  # ~ a short paragraph; small enough for precise retrieval,
                        # large enough that most sentences stay intact


class RAGError(Exception):
    """Raised for any expected, user-facing failure (bad URL, no captions, etc.)."""


@dataclass
class SourceChunk:
    text: str
    start_seconds: float


def extract_video_id(url_or_id: str) -> str:
    """
    Accepts a full YouTube URL (watch, youtu.be, shorts, embed) or a bare
    11-character video ID, and returns just the ID.

    Raises RAGError with a clear message if nothing matches - the tutorial
    version just assumed you'd hand-copy the ID correctly.
    """
    url_or_id = url_or_id.strip()

    # Already looks like a bare video ID
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", url_or_id):
        return url_or_id

    patterns = [
        r"(?:v=|/videos/|embed/|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, url_or_id)
        if match:
            return match.group(1)

    raise RAGError(
        "Couldn't find a valid YouTube video ID in that input. "
        "Paste a full YouTube URL or an 11-character video ID."
    )


def fetch_transcript_chunks(video_id: str) -> list[SourceChunk]:
    """
    Fetches the transcript and merges snippets into ~CHUNK_CHAR_SIZE windows,
    each tagged with the start time of its first snippet.

    Uses the current youtube-transcript-api instance-based API
    (YouTubeTranscriptApi().fetch(...)) - the class-method style
    (YouTubeTranscriptApi.get_transcript(...)) from older tutorials was
    removed in v1.0 and throws AttributeError, which is the exact bug
    hit while building the first version of this project.
    """
    try:
        ytt_api = YouTubeTranscriptApi()
        fetched = ytt_api.fetch(video_id, languages=["en"])
    except TranscriptsDisabled as exc:
        raise RAGError("Captions are disabled for this video.") from exc
    except NoTranscriptFound as exc:
        raise RAGError("No English transcript is available for this video.") from exc
    except VideoUnavailable as exc:
        raise RAGError("This video is unavailable (private, deleted, or region-locked).") from exc
    except Exception as exc:  # noqa: BLE001 - surface anything unexpected as a clean error
        raise RAGError(f"Could not fetch transcript: {exc}") from exc

    snippets = list(fetched)
    if not snippets:
        raise RAGError("Transcript came back empty for this video.")

    chunks: list[SourceChunk] = []
    buffer_text = ""
    buffer_start: float | None = None

    for snippet in snippets:
        if buffer_start is None:
            buffer_start = snippet.start
        buffer_text += " " + snippet.text
        if len(buffer_text) >= CHUNK_CHAR_SIZE:
            chunks.append(SourceChunk(text=buffer_text.strip(), start_seconds=buffer_start))
            buffer_text = ""
            buffer_start = None

    if buffer_text.strip():
        chunks.append(SourceChunk(text=buffer_text.strip(), start_seconds=buffer_start or 0.0))

    return chunks


# Loaded once per process, not once per request - re-downloading/re-loading
# a sentence-transformer model on every question would be wasteful.
_embeddings = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _embeddings


def build_vectorstore(chunks: list[SourceChunk]) -> FAISS:
    docs = [
        Document(page_content=c.text, metadata={"start_seconds": c.start_seconds})
        for c in chunks
    ]
    return FAISS.from_documents(docs, _get_embeddings())


PROMPT = PromptTemplate(
    template="""You are answering questions about a YouTube video using only the
transcript excerpts below. Each excerpt is labeled with its timestamp in seconds.

If the answer isn't in the context, say you don't know based on this video -
do not make anything up.

Context:
{context}

Question: {question}

Answer, and if useful, mention which timestamp(s) support your answer:""",
    input_variables=["context", "question"],
)


def _format_docs_with_timestamps(retrieved_docs: list[Document]) -> str:
    parts = []
    for doc in retrieved_docs:
        ts = int(doc.metadata.get("start_seconds", 0))
        parts.append(f"[{ts}s] {doc.page_content}")
    return "\n\n".join(parts)


def build_chain(vectorstore: FAISS, k: int = 4):
    if not os.environ.get("GROQ_API_KEY"):
        raise RAGError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com/keys "
            "and add it to a .env file (see .env.example) - never hardcode it in source."
        )

    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)
    parser = StrOutputParser()

    parallel = RunnableParallel(
        {
            "context": retriever | RunnableLambda(_format_docs_with_timestamps),
            "question": RunnablePassthrough(),
        }
    )
    return parallel | PROMPT | llm | parser, retriever


def get_sources_for_question(retriever, question: str) -> list[Document]:
    """Exposed separately so the UI can show 'sources used' transparently."""
    return retriever.invoke(question)
