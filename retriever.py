import numpy as np
import openai

class Retriever:
    def __init__(self, chunks, embed_model="text-embedding-ada-002"):
        """
        Initialize the retriever with precomputed embeddings for each chunk.
        """
        self.chunks = chunks
        self.model = embed_model
        # Compute embeddings for all chunk texts using OpenAI API
        response = openai.Embedding.create(model=self.model, input=chunks)
        self.chunk_embeddings = np.array([item["embedding"] for item in response["data"]])
    
    def retrieve(self, query, top_k=3):
        """
        Return the top_k most relevant chunks for the given query (by cosine similarity).
        """
        # Compute embedding for the query
        res = openai.Embedding.create(model=self.model, input=[query])
        query_emb = np.array(res["data"][0]["embedding"])
        # Compute cosine similarities between query and each chunk embedding
        chunk_norms = np.linalg.norm(self.chunk_embeddings, axis=1)
        query_norm = np.linalg.norm(query_emb)
        if query_norm == 0:  # avoid division by zero
            sims = np.zeros(len(self.chunk_embeddings))
        else:
            sims = (self.chunk_embeddings @ query_emb) / (chunk_norms * query_norm + 1e-10)
        # Find the indices of the top_k highest similarity scores
        top_indices = sims.argsort()[::-1][:top_k]
        # Prepare results as list of (chunk_text, score) pairs
        results = []
        for idx in top_indices:
            results.append((self.chunks[idx], float(sims[idx])))
        return results