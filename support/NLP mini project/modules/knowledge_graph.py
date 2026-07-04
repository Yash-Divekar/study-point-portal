import networkx as nx
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def build_knowledge_graph(chunks, embeddings, clusters, threshold=0.7):
    G = nx.Graph()

    for i, text in enumerate(chunks):
        G.add_node(i, text=text)

    # Link nodes based on cosine similarity
    sim = cosine_similarity(embeddings)
    for i in range(len(sim)):
        for j in range(i+1, len(sim)):
            if sim[i, j] > threshold:
                G.add_edge(i, j, weight=sim[i, j])

    # Add hierarchical cluster relationships
    def add_cluster_edges(cluster, parent=None):
        if not cluster:
            return
        for label, data in cluster.items():
            for idx in data["indices"]:
                if parent is not None:
                    G.add_edge(parent, idx, relation="sub-topic")
            add_cluster_edges(data["sub_clusters"], parent=label)

    add_cluster_edges(clusters)
    return G
