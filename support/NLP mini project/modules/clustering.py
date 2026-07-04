import numpy as np
import hdbscan

def recursive_hdbscan(embeddings, min_cluster_size=5, depth=0, max_depth=3):
    if depth >= max_depth or len(embeddings) < min_cluster_size:
        return None

    clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size)
    labels = clusterer.fit_predict(embeddings)
    clusters = {}

    for label in np.unique(labels):
        if label == -1:
            continue  # skip noise
        indices = np.where(labels == label)[0]
        sub_embeds = embeddings[indices]
        sub_cluster = recursive_hdbscan(sub_embeds, min_cluster_size, depth+1, max_depth)
        clusters[int(label)] = {
            "indices": indices.tolist(),
            "sub_clusters": sub_cluster
        }
    return clusters
