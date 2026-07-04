import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def query_knowledge_graph(query, model, embeddings, chunks, graph):
    q_embed = model.encode([query], convert_to_numpy=True)
    sims = cosine_similarity(q_embed, embeddings)[0]
    top_idx = np.argsort(sims)[::-1][:5]
    responses = [chunks[i] for i in top_idx]

    response = "Here’s what I found:\n\n" + "\n\n".join(responses)
    return response
