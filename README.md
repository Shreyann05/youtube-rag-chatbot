# YouTube RAG Chatbot

Paste in a YouTube video link, ask questions about what's said in the video, and get answers back that point to the exact timestamp they came from, with a clickable link to jump straight there.

## How it works

1. You paste a YouTube URL (or just the video ID)
2. It grabs the transcript using `youtube-transcript-api`
3. The transcript gets grouped into ~1000-character chunks, and each chunk remembers the timestamp of when it starts
4. Each chunk gets embedded and stored in a FAISS vector index (in memory, nothing persisted to disk)
5. When you ask a question, it retrieves the closest matching chunks, feeds them to the LLM along with your question, and the answer comes back citing which timestamp(s) it used
6. There's a "Sources used" section under each answer so you can check exactly what it pulled from

Runs on Groq for the LLM (`openai/gpt-oss-20b`, free tier) and a local sentence-transformer (`all-MiniLM-L6-v2`) for embeddings, so there's no paid API needed to run it.

## Some choices I made on purpose

**No overlap between chunks.** Overlapping chunks help avoid cutting a sentence off at a boundary, but it gets messy figuring out which timestamp an overlapping piece of text should count as. For a normal length video the chunks are big enough that this isn't really a problem.

**FAISS instead of a proper vector database.** This only ever needs to hold one video's transcript at a time in memory while you're using the app, so there's no reason to set up something like Qdrant or Pinecone for this.

**Free models over paid ones.** Retrieval quality is a bit worse than it would be with OpenAI's embeddings, but it means anyone can run this without needing to pay for API access.

## Bugs I ran into building this

- `YouTubeTranscriptApi.get_transcript()` doesn't exist in the current version of the library anymore — it's `YouTubeTranscriptApi().fetch()` now.
- Some videos fail to fetch a transcript at all with a `no element found` error even when they clearly have captions. YouTube added a bot-detection mechanism called PO-tokens sometime in 2025/2026, and the transcript library hasn't fully caught up with it yet. Videos from big channels with manually added captions (like TED talks) tend to work reliably; random auto-caption-only videos are hit or miss.
- Groq deprecated the model I was originally using (`llama-3.1-8b-instant`) partway through building this, so I had to switch to `openai/gpt-oss-20b`. If this app ever throws a `model_not_found` error again, that's probably why — check `console.groq.com/docs/models` for whatever's current.

## What's not done yet

- No proper evaluation of retrieval quality — right now it's checked manually through the sources panel
- Only works for English transcripts
- If a chunk boundary lands badly, a sentence can get cut in half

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
