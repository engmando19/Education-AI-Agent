# How retrieval-augmented generation works

## The problem RAG solves

A language model only knows what was in its training data. It cannot know the
university's late policy, or the contents of a PDF that was written last week.
If you ask anyway, it will often produce a confident and wrong answer. That
behaviour is called hallucination, and it gets worse with small models.

Retrieval-augmented generation fixes this by putting the relevant text in front
of the model at question time. Instead of asking the model to remember, the
system looks the answer up and asks the model to read it.

## The five stages

1. Load. Read the source files into plain text, keeping the file name as
   metadata so an answer can be traced back to a document.

2. Chunk. Cut the text into passages of a few hundred characters. Chunking is
   necessary for two reasons: the embedding model has a hard input limit, and
   retrieval works better with small, focused passages than with whole files.
   Chunks overlap slightly (usually 10 to 20 percent of the chunk size) so that a
   sentence cut at the boundary still appears whole in one of the chunks.

3. Embed. Turn every chunk into a vector with an embedding model. A sentence
   transformer maps text to a fixed-length list of numbers, typically 384 for
   all-MiniLM-L6-v2, such that texts with similar meaning land close together.

4. Store and retrieve. Save the vectors in a vector database such as Chroma or
   FAISS. At question time, embed the question with the same model and ask for
   the k nearest chunks, usually k equals 3 to 5.

5. Generate. Put the retrieved chunks into the prompt as numbered context and
   instruct the model to answer only from that context and to cite the numbers.
   If the context does not contain the answer, the model is told to say so.

## Why the prompt matters as much as the retriever

A retrieval system that finds the right passage can still produce a bad answer if
the prompt is vague. Three instructions do most of the work: answer only from the
provided context, cite the passage number for every claim, and admit when the
context does not contain the answer. Without the third instruction, models tend
to fill the gap with something plausible.

## Evaluating a RAG system

Retrieval quality and answer quality are measured separately. Retrieval is
measured by whether the correct chunk appears in the top k results. Answer quality
is measured by whether the answer is supported by the retrieved chunks, which a
person can check quickly by reading the cited passages. A system that answers
well on questions it has seen but fails on a paraphrase has a retrieval problem,
not a generation problem.

## Common failure modes

Wrong chunk size: too large and the relevant sentence is diluted by surrounding
text; too small and the passage loses the context it needs to make sense.

Embedding model mismatch: if the chunks were embedded with one model and the
question with another, the similarity scores are meaningless. Always rebuild the
index after changing the embedding model.

Ignoring the score: a nearest neighbour is always returned, even when nothing is
relevant. A similarity threshold, or an explicit "not found" branch, prevents the
model from being handed unrelated text.

Stale index: the vector store is a copy of the documents at indexing time. Edit a
file and you must re-index it, otherwise the system keeps answering from the old
version.
