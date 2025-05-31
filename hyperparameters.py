#!/usr/bin/env python
"""
@author: DemetersSon83
"""

"""
Script hyperparameters. Note: these have been optimized to get the best results. Adjust at your own peril. If you run into memory issues, consider reducing 'edge_sample_size' and 'umap_subset_size'.
"""

params = {
    'd_delta': 1,                         # Day stride for news download.
    'total_pages': 10,                    # Total number of pages of news to parse.
    'num_walks': 500,                     # Total walks generated on each graph.
    'window_size': 5,                     # Window size for pesistence computation.
    'stride': 1,                          # Stride for distance and entropy graphing.
    'dimensions': 64,                     # Total dimensions in Word2vec model.
    'walk_length': 50,                    # Walk length of each walk generated on graphs.
    'workers_per_model': 4,               # For gensim internal parallelism.
    'edge_sample_size': 2500,             # Number of edges sampled to compute embeddings.
    'umap_subset_size': 700,              # UMAP dimensionality reduction parameter.
    'embedding_dim': 64,                  # Number of dimensions for embedding computation.
    'max_dimension': 2,                   # Max dimensions in persistent homology computation.
    'epochs': 10,                         # Total epochs in each training run.
    'seed': 42                            # The answer to life, the Universe, and everything.
}