# YouTube RAG Chatbot

Paste in a YouTube video link, ask questions about what's said in the video, and get answers back that point to the exact timestamp they came from (with a clickable link to jump straight there).

## Why I built it this way

I started this after going through CampusX's LangChain playlist, which builds a basic version of this same idea. The tutorial version just dumps the whole transcript into text chunks and answers questions from them, but it doesn't tell you *where* in the video the answer actually came from. I wanted the app to be able to back up its answers, so I changed the chunking so every chunk keeps track of the timestamp it started at, and the answers cite that timestamp.

I also switched off OpenAI since it needs a paid key. This version runs on:
- Groq for the LLM (free, no card needed, currently using `openai/gpt-oss-20b`)
- A local sentence-transformer (`all-MiniLM-L6-v2`) for embeddings, so no embedding API cost either

## How it works

1. You paste a YouTube URL (or just the video ID)
2. It grabs the transcript using `youtube-transcript-api`
3. The transcript gets grouped into ~1000-character chunks, and each chunk remembers the timestamp of when it starts
4. Each chunk gets embedded and stored in a FAISS vector index (in memory, nothing persisted to disk)
5. When you ask a question, it retrieves the closest matching chunks, feeds them to the LLM along with your question, and the answer comes back citing which timestamp(s) it used
6. There's a "Sources used" section under each answer so you can actually check what it pulled from

## Some choices I made on purpose

**No overlap between chunks.** Most RAG tutorials overlap chunks so a sentence doesn't get cut off at a boundary. I skipped that here because once you overlap chunks it gets messy figuring out which timestamp an overlapping piece of text should count as. For a normal length video the chunks are big enough that this isn't really a problem.

**FAISS instead of a proper vector database.** This only ever needs to hold one video's transcript at a time in memory while you're using the app, so there's no reason to set up something like Qdrant or Pinecone for this.

**Free models over the paid ones.** Retrieval quality is a bit worse than it would be with OpenAI's embeddings, but I'd rather have something I can actually run without worrying about a bill.

## Bugs I actually ran into building this

- `YouTubeTranscriptApi.get_transcript()` doesn't exist anymore in the current version of the library — it's `YouTubeTranscriptApi().fetch()` now. The tutorial code was written against an older version.
- Some videos fail to fetch a transcript at all with a `no element found` error even when they clearly have captions. Turns out YouTube added a bot-detection thing called PO-tokens sometime in 2025/2026 and the transcript library hasn't fully caught up with it yet. Videos from big channels with manually added captions (like TED talks) tend to work fine; random auto-caption-only videos are hit or miss.
- Groq deprecated the model I was originally using (`llama-3.1-8b-instant`) partway through building this, so I had to switch to `openai/gpt-oss-20b`. If this app ever throws a `model_not_found` error again, that's probably why — check `console.groq.com/docs/models` for whatever's current.

## What's not done yet

- No proper evaluation of retrieval quality, right now I just eyeball it through the sources panel
- Only works for English transcripts
- If two chunk boundaries land badly, a sentence can get cut in half

## Running it

```bash
python -m venv venv
venv\Scripts\activate      # on Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and add a free Groq key from console.groq.com/keys, then:

```bash
streamlit run app.py
```

First run downloads the embedding model (~90MB), after that it's instant.

## Stack

Python, LangChain, Groq, HuggingFace sentence-transformers, FAISS, Streamlit, youtube-transcript-api
