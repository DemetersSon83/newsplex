#!/usr/bin/env python
"""
@author: DemetersSon83
"""

"""
Functions to preprocess and tokenize article text.
"""

import helper_monkey as mojo

import sys
from contextlib import contextmanager

import os
import re
import sys
import json
import pickle
from collections import Counter
import tempfile
import random
import glob
import networkx as nx
import numpy as np
from typing import List, Tuple
from itertools import cycle, combinations, repeat
from tqdm import tqdm
from joblib import Parallel, delayed, parallel_backend
from multiprocessing import Pool, cpu_count
import psutil
import umap
from gudhi import RipsComplex
from gudhi.wasserstein import wasserstein_distance
from karateclub import Node2Vec
import scipy.spatial.distance as ssd
import scipy.stats as stats
from scipy.stats import entropy
from scipy.signal import savgol_filter
from scipy.signal import correlate
from scipy.stats import zscore
from gensim.models import Word2Vec
import gensim

import warnings
from sklearn.utils._testing import ignore_warnings

from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

# Create a temporary directory for cached union graphs
CACHE_DIR = tempfile.mkdtemp(prefix="graph_cache_")

def get_wordnet_pos(treebank_tag):
    """Helper to map NLTK POS tags to WordNet POS tags."""
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def preprocess_text(text):
    if not isinstance(text, str):
        return []

    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()

    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)

    # Tokenize and POS tag
    words = word_tokenize(text)
    pos_tags = pos_tag(words)

    # Define grammar for noun phrases
    grammar = r"""
        NP: {<DT>?<JJ.*>*<NN.*>+}
    """
    chunk_parser = RegexpParser(grammar)
    tree = chunk_parser.parse(pos_tags)

    noun_phrases = set()

    for subtree in tree.subtrees(filter=lambda t: t.label() == 'NP'):
        lemmatized_phrase = tuple(
            lemmatizer.lemmatize(word.lower(), get_wordnet_pos(pos))
            for word, pos in subtree.leaves()
            if word.lower() not in stop_words
        )
        if len(lemmatized_phrase) > 1:  # Only keep multi-word noun phrases
            noun_phrases.add(lemmatized_phrase)

    return sorted(noun_phrases)

def find_item_length(dataset, scale='day'):
    times = [v[scale] for (k,v) in dataset.items()]
    time_set = list(set(times))
    return len(time_set)

def time_selector(dataset, directory_path, scale='day'):
    times = [v[scale] for (k,v) in dataset.items()]
    time_set = list(set(times))
    for t in tqdm(time_set):
        edge_set = []
        token_set = []
        for v in dataset.values():
            if v[scale] == t:
                edge_set.extend(v['edges'])
                token_set.extend(v['tokens'])
        output = {t:{'edges':edge_set, 'tokens':token_set}}
        filepath = scale + '_agg_' + str(t) + '.json'
        with open(os.path.join(os.path.join(directory_path, 'pre_json'), filepath), 'w') as json_file:
            json.dump(output, json_file)

"""
Functions to generate graphs
"""

def build_edge_set(noun_phrase_list):
    filtered_list = [n for n in noun_phrase_list if len(n) > 1]
    edge_list = []
    for n in filtered_list:
        pairings = list(combinations(n, 2))
        edge_list.extend(pairings)
    edge_set = filter_tuples(edge_list)
    return edge_set

def build_node_set(edge_set):
    nodes = []
    for e in edge_set:
        for i in e:
            nodes.extend(i)
    return list(set(nodes))

def extract_graph_number(filename):
    match = re.search(r"(\\d+)(?=\\.json$)", filename)
    return int(match.group(1)) if match else float('inf')

def remove_degree_one_nodes(G):
    """
    Removes all nodes of degree 1 and their associated edges from a graph.

    Args:
        graph: A networkx graph object.

    Returns:
        The modified graph with nodes of degree 1 removed.
    """
    degrees = dict(G.degree())
    nodes_to_remove = [node for node, degree in degrees.items() if degree == 1]
    G.remove_nodes_from(nodes_to_remove)
    return G

def build_graph(nodes_set, edge_set):
    G = nx.Graph()
    G.add_nodes_from(nodes_set)
    G.add_edges_from(edge_set)
    G = remove_degree_one_nodes(G)
    return G

def iter_graph_builder(json_directory, graph_directory):
    files = os.listdir(json_directory)
    all_jsons = [f for f in files if f.endswith('.json') and 'pre_json' not in f]
    graph_jsons = sorted(all_jsons, key=extract_graph_number)
    json_paths = [os.path.join(json_directory, g) for g in graph_jsons]

    os.makedirs(graph_directory, exist_ok=True)

    for i, f in enumerate(json_paths):
        with open(f, 'r') as json_file:
            aggregation_file = json.load(json_file)
        graph_key = list(aggregation_file.keys())[0]
        edge_data = aggregation_file[graph_key]['edges']  # Direct list of edge pairs
        edge_set = build_edge_set(edge_data)
        nodes_set = build_node_set(edge_set)
        G = build_graph(nodes_set, edge_set)
        save_graph(G, os.path.join(graph_directory, f"{i}.pkl"))

"""
Graph Node Relabeling Functions
"""
def generate_mapping(filepath):
    graph_files = [x for x in os.listdir(filepath) if x.endswith('.pkl')]
    i = 0
    output = {}
    for g in tqdm(graph_files):
        g_path = os.path.join(filepath, g)
        G = mojo.load_graph(g_path)
        for n in G.nodes():
            if n not in output.keys():
                output.update({n:i})
                i += 1
    return output

def relabel_graphs(filepath, mapping):
    graph_files = [x for x in os.listdir(filepath) if x.endswith('.pkl')]
    for g in tqdm(graph_files):
        #graph_time = int(g.split('.')[0])
        g_path = os.path.join(filepath, g)
        G = mojo.load_graph(g_path)
        G = nx.relabel_nodes(G, mapping, copy=False)
        #nx.set_node_attributes(G, graph_time, 'time')
        save_graph(G, g_path)

def graph_index_list(directory):
    graph_files = [x for x in os.listdir(directory) if x.endswith('.pkl')]
    graph_titles = [i.split('.')[0] for i in graph_files]
    graph_indices = [int(i) for i in graph_titles]
    graph_indices = sorted(graph_indices)
    return graph_indices

def clean_diagram_json(diagram_json):
    cleaned = []
    all_deaths = []
    for item in diagram_json:
        dim = int(item[0])
        _, death = item[1]
        all_deaths.append(death)
        max_death = max([v for v in all_deaths if v is not None])
    for item in diagram_json:
        dim = int(item[0])
        birth, death = item[1]
        birth = float(birth) if birth is not None else 0.0
        death = float(death) if death is not None else max_death
        cleaned.append((dim, (birth, death)))
    return cleaned

def clean_diagram_set(diagram_sets):
    cleaned_set = {}
    for wsize, diagrams in diagram_sets.items():
        cleaned_set[int(wsize)] = [clean_diagram_json(dgm) for dgm in diagrams]
    return cleaned_set

def load_graphs_from_paths(graph_paths: List[str]) -> List[nx.Graph]:
    """
    Load a list of NetworkX graphs from their pickle file paths.
    """
    graphs = []
    for path in graph_paths:
        with open(path, 'rb') as f:
            graphs.append(pickle.load(f))
    return graphs

# Parallel version of sample_random_paths
def sample_random_paths(graph: nx.Graph, num_paths: int = 1000, max_length: int = 20, seed: int = None) -> List[List[str]]:
    with Pool(processes=cpu_count()) as pool:
        results = pool.starmap(
            single_random_walk,
            zip(repeat(graph), repeat(max_length), [seed + i if seed is not None else None for i in range(num_paths)])
        )
    return [path for path in results if path]

def random_path_iterator(graphs_path: str,
                         window_size: int = 5,
                         num_paths: int = 5000,
                         max_length: int = 20,
                         seed: int = None):
    out_paths = []
    graph_files = sorted(glob.glob(f"{graph_path}/*.pkl"),
                     key=lambda x: int(os.path.basename(x).split('.')[0]))
    for i in tqdm(range(0, len(graph_files) - window_size + 1)):
        window_paths = graph_files[i:i + window_size]
        graphs = load_graphs_from_paths(window_paths)
        G = union_graphs(graphs)
        paths = mojo.sample_random_paths(G, num_paths=num_paths, max_length=max_length, seed=seed)
        out_paths.extend(paths)
    return out_paths

def trim_rule(word, count, min_count):
    return gensim.utils.RULE_KEEP if count > 2 else gensim.utils.RULE_DISCARD

def train_word2vec_on_walks(
    walks: List[List[str]],
    vector_size: int = 64,
    window: int = 5,
    min_count: int = 0,
    sg: int = 1,
    workers: int = 4,
    epochs: int = 5
) -> Word2Vec:
    """
    Train Word2Vec model on a list of walks.
    Returns the trained Word2Vec model.
    """
    model = Word2Vec(
        sentences=walks,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=sg,
        workers=workers,
        epochs=epochs, trim_rule=trim_rule
 
    )
    return model

def get_cache_path(i: int) -> str:
    """Generate a cache path for a given window index."""
    return os.path.join(CACHE_DIR, f"union_graph_{i}.pkl")

def union_graphs(graphs: List[nx.Graph]) -> nx.Graph:
    """Create a union of multiple graphs."""
    G = nx.Graph()
    for g in graphs:
        G.add_nodes_from(g.nodes(data=True))
        G.add_edges_from(g.edges(data=True))
    #G = nx.compose_all(graphs)
    #G = remove_degree_one_nodes(G)
    return G

def flatten_graph_series(graph_files):
    G = nx.Graph()
    for path in tqdm(graph_files, desc="Flattening graphs"):
        with open(path, 'rb') as f:
            g = pickle.load(f)
        G.add_nodes_from(g.nodes(data=True))
        G.add_edges_from(g.edges(data=True))

    G = remove_degree_one_nodes(G)  # Optional, depending on if you want backbone structure only
    return G

def generate_flattened_walks(
    graph: nx.Graph,
    total_walks: int = 100000,
    max_length: int = 20,
    seed: int = None
) -> List[List[str]]:
    return sample_random_paths(graph, num_paths=total_walks, max_length=max_length, seed=seed)

def analyze_walk_coverage(walks, all_graph_files):
    node_counter = Counter()
    for walk in walks:
        node_counter.update(walk)

    print(f"Total unique nodes visited: {len(node_counter)}")
    print('Computing Graph Coverage...')

    # Check overlap per graph
    total_nodes = 0
    for i, path in enumerate(all_graph_files):
        with open(path, 'rb') as f:
            G = pickle.load(f)
        graph_nodes = set(map(str, G.nodes()))
        total_nodes += len(graph_nodes)
    total_coverage = len(node_counter) / total_nodes
    total_coverage = 100*round(total_coverage, 3)
    print(f"Total Node Coverage: {total_coverage}")
    
def get_or_compute_union_graph(window_paths, cache_dir='temp'):
    os.makedirs(cache_dir, exist_ok=True)

    # Unique cache filename based on window content
    cache_key = "_".join([os.path.basename(p).split(".")[0] for p in window_paths])
    cache_path = os.path.join(cache_dir, f"{cache_key}.pkl")

    # If already cached, try to load
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except (EOFError, pickle.UnpicklingError):
            print(f"[Cache warning] Corrupted file at {cache_path}, regenerating...")
            os.remove(cache_path)

    # Recompute and write to temp file
    G = union_graphs(load_graphs_from_paths(window_paths))

    # Use a temp file to ensure atomicity
    fd, temp_path = tempfile.mkstemp(dir=cache_dir, prefix='tmp_', suffix='.pkl')
    os.close(fd)
    try:
        with open(temp_path, 'wb') as f:
            pickle.dump(G, f)
        os.replace(temp_path, cache_path)  # atomic move
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise e

    return G

def generate_w2v_model(walks, model_path, dimensions=64, workers=4, epochs=10):
    os.makedirs(model_path, exist_ok=True)
    model = train_word2vec_on_walks(
        walks,
        vector_size=dimensions,
        window=5,
        workers=workers,
        epochs=epochs)
    model.save(os.path.join(model_path, "word2vec_model.model"))

def compute_graph_embedding_global_model(model, G):
    #model = Word2Vec.load(os.path.join(model_path, "word2vec_model.model"))
    nodes = list(G.nodes())
    
    missing = [n for n in nodes if str(n) not in model.wv]
    present = [n for n in nodes if str(n) in model.wv]
    
    #print(f"Total nodes: {len(nodes)} | Embedded: {len(present)} | Missing: {len(missing)}")

    if len(present) == 0:
        raise ValueError("No nodes in the graph are found in the global Word2Vec model.")

    return {str(node): model.wv[str(node)] for node in present}

def compute_graph_embedding(walks, dimensions = 64, workers = 4, epochs = 5):
    # Generate walks
    #walks = generate_random_walks(graph, num_walks=num_walks, walk_length=walk_length)
    # Train Word2Vec
    w2v_model = train_word2vec_on_walks(
        walks,
        vector_size=dimensions,
        window=5,
        workers=workers,
        epochs=epochs
    )
    # Extract embeddings
    return {node: w2v_model.wv[node] for node in w2v_model.wv.key_to_index}

def unique_unordered_pairs(strings: list):
    return list(combinations(strings, 2))

# Vectorized version of compute_edge_embeddings
def compute_edge_embeddings(G: nx.Graph, node_embeddings: dict) -> np.ndarray:
    edges = [(str(u), str(v)) for u, v in G.edges() if str(u) in node_embeddings and str(v) in node_embeddings]
    if not edges:
        return np.array([])

    u_embeddings = np.array([node_embeddings[u] for u, _ in edges])
    v_embeddings = np.array([node_embeddings[v] for _, v in edges])
    edge_vectors = (u_embeddings + v_embeddings) / 2.0
    return edge_vectors

def reduce_embeddings_umap(embeddings: np.ndarray, n_components: int = 2, min_dist = 0.1, n_neighbors = 10) -> np.ndarray:
    if HAS_UMAP:
        reducer = umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, low_memory=True)
        return reducer.fit_transform(embeddings)
    else:
        reducer = PCA(n_components=n_components)
        return reducer.fit_transform(embeddings)

def compute_persistence(embeddings_2d: np.ndarray, max_dimension: int = 2):
    rips = RipsComplex(points=embeddings_2d)
    simplex_tree = rips.create_simplex_tree(max_dimension=max_dimension)
    return simplex_tree.persistence()

def process_window_for_analysis_global_model(
    i: int,
    window_paths: List[str],
    model,
    edge_sample_size: int,
    umap_subset_size: int,
    walk_length: int,
    num_walks: int,
    embedding_dim: int,
    epochs: int,
    seed: int,
    max_dimension: int
):
    #union_g = union_graphs(load_graphs_from_paths(window_paths))
    union_g = get_or_compute_union_graph(window_paths)
    union_g = remove_degree_one_nodes(union_g)
    #union_g = remove_degree_one_nodes(union_g)
    walks = sample_random_paths(union_g, num_paths = num_walks, max_length = walk_length, seed = seed)
    node_embeddings = compute_graph_embedding_global_model(model, union_g)
    #node_embeddings = compute_graph_embedding(walks, dimensions = max_dimension, workers = workers, epochs = epochs)
    #node_embeddings = compute_graph_embedding(union_g, dimensions=embedding_dim, walk_length=walk_length,
                                              #num_walks=num_walks, workers=workers)
    edge_embs = compute_edge_embeddings(union_g, node_embeddings)
    if len(edge_embs) == 0:
        return []
    if len(edge_embs) > umap_subset_size:
        indices = farthest_point_sampling(edge_embs, k=umap_subset_size, seed=seed)
        edge_embs = edge_embs[indices]
    if edge_sample_size is not None and len(edge_embs) > edge_sample_size:
        edge_embs = edge_embs[:edge_sample_size]
    if len(edge_embs) == 0:
        return []
    #if len(edge_embs) > umap_subset_size:
        #edge_embs = edge_embs[:umap_subset_size]
    reduced = reduce_embeddings_umap(edge_embs)
    diagram = compute_persistence(reduced, max_dimension=max_dimension)
    return diagram

def process_window_for_analysis(
    i: int,
    window_paths: List[str],
    edge_sample_size: int,
    umap_subset_size: int,
    walk_length: int,
    num_walks: int,
    embedding_dim: int,
    max_dimension: int,
    workers: int,
    epochs: int,
    seed: int
):
    #start = time.time()
    #union_g = union_graphs(load_graphs_from_paths(window_paths))
    union_g = get_or_compute_union_graph(i, window_paths)
    #print(f"[Window {i}] Elapsed: {time.time() - start:.2f}s")
    #union_g = remove_degree_one_nodes(union_g)
    #start = time.time()
    walks = sample_random_paths(union_g, num_paths = num_walks, max_length = walk_length, seed = seed)
    #print(f"[Window {i}] Elapsed: {time.time() - start:.2f}s")
    #start = time.time()
    node_embeddings = compute_graph_embedding(walks, dimensions = max_dimension, workers = workers, epochs = epochs)
    #print(f"[Window {i}] Elapsed: {time.time() - start:.2f}s")
    #node_embeddings = compute_graph_embedding(union_g, dimensions=embedding_dim, walk_length=walk_length,
                                              #num_walks=num_walks, workers=workers)
    #start = time.time()
    edge_embs = compute_edge_embeddings(union_g, node_embeddings)
    #print(f"[Window {i}] Elapsed: {time.time() - start:.2f}s")
    if len(edge_embs) == 0:
        return []
    if len(edge_embs) > umap_subset_size:
        indices = farthest_point_sampling(edge_embs, k=umap_subset_size, seed=seed)
        edge_embs = edge_embs[indices]
    elif edge_sample_size is not None and len(edge_embs) > edge_sample_size:
        edge_embs = edge_embs[:edge_sample_size]
    else:
        edge_embs = edge_embs
    if len(edge_embs) == 0:
        return []
    #if len(edge_embs) > umap_subset_size:
        #edge_embs = edge_embs[:umap_subset_size]
    #start = time.time()
    reduced = reduce_embeddings_umap(edge_embs)
    diagram = compute_persistence(reduced, max_dimension=max_dimension)
    #print(f"[Window {i}] Elapsed: {time.time() - start:.2f}s")
    return diagram

def analyze_graph_windows(
    graph_files: List[str],
    global_model_path: str = None,
    window_size: int = 5,
    stride: int = 1,
    edge_sample_size: int = 500,
    umap_subset_size: int = 150,
    walk_length: int = 40,
    num_walks: int = 10,
    embedding_dim: int = 64,
    max_dimension: int = 2,
    workers: int = 4,
    n_jobs: int = 1,
    epochs: int = 5,
    seed: int = None
):
    tasks = []
    #start = time.time()
    for i in range(0, len(graph_files) - window_size + 1, stride):
        window_paths = graph_files[i:i + window_size]
        tasks.append((i, window_paths))
    #print(f"[Window {i}] Elapsed: {time.time() - start:.2f}s")
        
    #print(f"Dispatching {len(tasks)} parallel jobs with n_jobs={n_jobs}")
    
    if global_model_path is None:
        #start = time.time()
        #with parallel_backend("loky", n_jobs=n_jobs):
        diagrams = Parallel(n_jobs=n_jobs)(
            delayed(process_window_for_analysis)(
                i, window_paths, edge_sample_size, umap_subset_size,
                walk_length, num_walks, embedding_dim, max_dimension, workers, epochs, seed
            ) for i, window_paths in tasks
        )
        #print(f"[Window {i}] Elapsed: {time.time() - start:.2f}s")

    else:
        #start = time.time()
        model = Word2Vec.load(os.path.join(global_model_path, "word2vec_model.model"))
        #with parallel_backend("loky", n_jobs=n_jobs):
        diagrams = Parallel(n_jobs=n_jobs)(
            delayed(process_window_for_analysis_global_model)(
                i, window_paths, model, edge_sample_size, umap_subset_size,
                walk_length, num_walks, embedding_dim, epochs, seed, max_dimension
            ) for i, window_paths in tasks
        )
        #print(f"[Window {i}] Elapsed: {time.time() - start:.2f}s")

    return diagrams

def farthest_point_sampling(X: np.ndarray, k: int, seed: int = None) -> np.ndarray:
    """
    Farthest Point Sampling (FPS) to select k diverse points from X.

    Parameters:
        X (np.ndarray): Input data of shape (n_samples, n_features).
        k (int): Number of points to sample.
        seed (int): Optional random seed.

    Returns:
        np.ndarray: Indices of selected points.
    """
    if seed is not None:
        np.random.seed(seed)

    n_points = X.shape[0]
    selected = [np.random.randint(n_points)]
    distances = pairwise_distances(X, X[[selected[0]]]).reshape(-1)

    for _ in range(1, k):
        next_index = np.argmax(distances)
        selected.append(next_index)
        new_distances = pairwise_distances(X, X[[next_index]]).reshape(-1)
        distances = np.minimum(distances, new_distances)

    return np.array(selected)

"""
FUNCTIONS FOR ENTROPY AND DISTANCE CALCULATIONS
"""

def diagram_to_dimension(diagram, dim):
    return [pair for d, pair in diagram if d == dim]

def compute_persistence_entropy(diagram, dim):
    with np.errstate(divide='ignore', invalid='ignore'):
        lifetimes = [d - b for b, d in diagram_to_dimension(diagram, dim) if d > b]
        n = len(lifetimes)
        lifetimes = np.array(lifetimes)
        total = lifetimes.sum()
        if total == 0 or n == 0:
            return 0.0
        else:
            probs = lifetimes / total
            raw_entropy = entropy(probs)
            max_entropy = np.log(n)
        return raw_entropy / max_entropy if max_entropy > 0 else 0.0

def compute_wasserstein_series(diagrams, dim=1, p=1, normalize=True, mode="points"):
    """
    Compute (optionally normalized) Wasserstein distances between consecutive diagrams.

    Parameters:
        diagrams: List of persistence diagrams.
        dim: Homology dimension to consider (0, 1, etc.).
        p: Wasserstein order.
        normalize: Whether to normalize distances.
        mode: "points" to normalize by number of points, "scale" to normalize by maximum lifetime scale.

    Returns:
        List of Wasserstein distances (normalized if specified).
    """
    distances = []
    for i in range(len(diagrams) - 1):
        d1 = [pt[1] for pt in diagrams[i] if pt[0] == dim]
        d2 = [pt[1] for pt in diagrams[i + 1] if pt[0] == dim]
        if d1 and d2:
            d1 = np.array(d1)
            d2 = np.array(d2)
            w_dist = wasserstein_distance(d1, d2, order=p, internal_p=2.0)
            if normalize:
                if mode == "points":
                    normalization_factor = max(len(d1), len(d2))
                elif mode == "scale":
                    # Compute maximum lifetime scale across both diagrams
                    max_lifetime_1 = np.max(d1[:, 1] - d1[:, 0]) if len(d1) else 0
                    max_lifetime_2 = np.max(d2[:, 1] - d2[:, 0]) if len(d2) else 0
                    normalization_factor = max(max_lifetime_1, max_lifetime_2)
                else:
                    raise ValueError("Mode must be 'points' or 'scale'.")
                if normalization_factor > 0:
                    w_dist /= normalization_factor
                else:
                    w_dist = float('nan')
            distances.append(w_dist)
        else:
            distances.append(float('nan'))
    return distances

def compute_multiscale_wasserstein(diagram_sets, dims=[0, 1], p=1):
    """
    Compute Wasserstein distances across multiple time resolutions (window sizes).

    Parameters:
        diagram_sets (Dict[int, List[List[Tuple[int, Tuple[float, float]]]]]):
            Dictionary mapping window size to list of persistence diagrams.
        dims (List[int]): List of homology dimensions to compute.
        p (int): Wasserstein distance order.

    Returns:
        Dict[int, Dict[int, List[float]]]:
            {window_size: {dim: distance_series}}
    """
    results = {}
    for wsize, diagrams in diagram_sets.items():
        results[wsize] = {}
        for dim in dims:
            results[wsize][dim] = compute_wasserstein_series(diagrams, dim=dim, p=p)
    return results

def print_lifetimes(diagram, dim=1):
    lifetimes = [d - b for b, d in diagram_to_dimension(diagram, dim) if d > b]
    print(f"Dim {dim} | Lifetimes: {lifetimes}")

def compute_multiscale_entropies(diagram_sets, dims=[0, 1]):
    """
    Compute entropies across multiple time resolutions (window sizes).

    Parameters:
        diagram_sets (Dict[int, List[List[Tuple[int, Tuple[float, float]]]]]):
            Dictionary mapping window size to list of persistence diagrams.
        dims (List[int]): List of homology dimensions to compute.
        p (int): Wasserstein distance order.

    Returns:
        Dict[int, Dict[int, List[float]]]:
            {window_size: {dim: entropy_series}}
    """
    results = {}
    for wsize, diagrams in diagram_sets.items():
        results[wsize] = {}
        for dim in dims:
            results[wsize][dim] = compute_persistence_entropy(diagrams, dim=dim)
    return results

"""
PLOTTING FUNCTIONS
"""

def plot_wasserstein_series(h0_distances, h1_distances, stride=1, date=54, title="Wasserstein Distance Over Time", outpath=''):
    """
    Plot the Wasserstein distance time series for H0 and H1.

    Parameters:
        h0_distances (list of float): Distances between windowed diagrams for H0.
        h1_distances (list of float): Distances between windowed diagrams for H1.
        stride (int): Stride used during sliding window (for x-axis scaling).
        title (str): Title of the plot.
    """
    steps = list(range(0, len(h0_distances) * stride, stride))

    plt.figure(figsize=(12, 5))
    plt.plot(steps, h0_distances, label="H0 (components)", linestyle='--', marker=None, linewidth=0.5, color='black')
    plt.plot(steps, h1_distances, label="H1 (loops)", linestyle='-.', marker=None, linewidth=0.5, color='black')
    if date is not None:
        plt.axvline(x=date, color='black', linestyle='--')
    plt.xlabel("Time Step")
    plt.ylabel("Wasserstein Distance")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outpath, 'wasserstein_series.png'), dpi=300)
    plt.show()

def plot_entropy_series(entropy_h0, entropy_h1, stride=1, date=54, title="Persistence Entropy Over Time", outpath=''):
    steps = list(range(0, len(entropy_h0) * stride, stride))
    plt.figure(figsize=(12, 5))
    plt.plot(steps, entropy_h0, label="H0 Entropy", linestyle='--', marker=None, linewidth=0.5, color='black')
    plt.plot(steps, entropy_h1, label="H1 Entropy", linestyle='-.', marker=None, linewidth=0.5, color='black')
    if date is not None:
        plt.axvline(x=date, color='black', linestyle='--')
    plt.xlabel("Time Step")
    plt.ylabel("Entropy")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outpath, 'entropy_series.png'), dpi=300)
    plt.clf()
    #plt.show()

def plot_wasserstein_multiscale_series_dual(distance_dict, stride=1, date=None, title="Wasserstein Distance at Multiple Scales", outpath=''):
    """
    Plot Wasserstein distance traces for both H0 and H1 across different window sizes in two subplots.

    Parameters:
        distance_dict (dict): Nested dict, where distance_dict[window_size][dim] = list of distances.
        stride (int): Stride used in windowing.
        date (int or None): Optional vertical reference line.
        title (str): Main title of the figure.
        outpath (str): Directory to save the figure (optional).
    """
    lines = ["-","--","-.",":"]
    linecycler = cycle(lines)
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={'hspace': 0.3})

    homology_labels = {0: "H0 (Connected Components)", 1: "H1 (Loops)"}

    for dim, ax in zip([0, 1], axs):
        for w, trace in sorted(distance_dict.items()):
            distances = trace.get(dim)
            if not isinstance(distances, (list, np.ndarray)):
                print(f"Skipping window size {w} (H{dim}): No valid data")
                continue

            distances = np.array(distances)
            steps = np.arange(len(distances)) * stride

            if len(steps) != len(distances) or len(distances) < 2:
                print(f"Skipping window size {w} (H{dim}): Bad shape ({len(steps)} vs {len(distances)})")
                continue

            ax.plot(steps, distances, linestyle=next(linecycler), color='black', linewidth=0.5, label=f"Window = {w}", marker=None)

        if date is not None:
            ax.axvline(x=date, color='black', linestyle='--', linewidth=1, label=f"Reference Point (t={date})")

        ax.set_ylabel(f"Wasserstein Distance\n{homology_labels[dim]}")
        ax.legend()
        ax.grid(True)

    axs[1].set_xlabel("Time Step")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if outpath:
        filename = os.path.join(outpath, 'wasserstein_multiscale_dual.png')
        plt.savefig(filename, dpi=300)
        #print(f"Saved plot to {filename}")

    #plt.show()
    plt.clf()

def plot_entropy_multiscale_series_dual(entropy_dict, stride=1, date=None, title="Persistence Entropy at Multiple Scales", outpath=''):
    """
    Plot persistence entropy traces for both H0 and H1 across different window sizes in two subplots.

    Parameters:
        entropy_dict (dict): Nested dict, where entropy_dict[window_size][dim] = list of entropy values.
        stride (int): Stride used in windowing.
        date (int or None): Optional vertical reference line.
        title (str): Main title of the figure.
        outpath (str): Directory to save the figure (optional).
    """
    lines = ["-", "--", "-.", ":"]
    linecycler = cycle(lines)
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={'hspace': 0.3})

    homology_labels = {0: "H0 (Connected Components)", 1: "H1 (Loops)"}

    for dim, ax in zip([0, 1], axs):
        for w, trace in sorted(entropy_dict.items()):
            entropies = trace.get(dim)
            if not isinstance(entropies, (list, np.ndarray)):
                print(f"Skipping window size {w} (H{dim}): No valid data")
                continue

            entropies = np.array(entropies)
            steps = np.arange(len(entropies)) * stride

            if len(steps) != len(entropies) or len(entropies) < 2:
                print(f"Skipping window size {w} (H{dim}): Bad shape ({len(steps)} vs {len(entropies)})")
                continue

            ax.plot(steps, entropies, linestyle=next(linecycler), color='black', linewidth=0.5, label=f"Window = {w}")

        if date is not None:
            ax.axvline(x=date, color='black', linestyle='--', linewidth=1, label=f"Reference Point (t={date})")

        ax.set_ylabel(f"Entropy\n{homology_labels[dim]}")
        ax.legend()
        ax.grid(True)

    axs[1].set_xlabel("Time Step")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if outpath:
        filename = os.path.join(outpath, 'entropy_multiscale_dual.png')
        plt.savefig(filename, dpi=300)

    #plt.show()
    plt.clf()

def plot_entropy_multiscale_series(entropy_dict, stride=1, date=None, title="Persistence Entropy at Multiple Scales", outpath=''):
    """
    Plot persistence entropy traces across different window sizes.

    Parameters:
        entropy_dict (dict): Keys are window sizes, values are lists of entropy values.
        stride (int): Step between each window (x-axis scale).
        date (int or None): Optional vertical line marker for a reference time step.
        title (str): Title for the entire plot.
        outpath (str): Path to save the figure (if specified).
    """
    plt.figure(figsize=(12, 5))

    for w, entropies in sorted(entropy_dict.items()):
        entropies = np.array(entropies)
        steps = np.arange(len(entropies)) * stride

        if len(steps) != len(entropies):
            print(f"Skipping window size {w}: step-entropy mismatch ({len(steps)} vs {len(entropies)})")
            continue

        plt.plot(steps, entropies, label=f"Window = {w}", marker='o', linewidth=0.5)

    if date is not None:
        plt.axvline(x=date, color='black', linestyle='--', label=f"Reference Point (t={date})")

    plt.xlabel("Time Step")
    plt.ylabel("Persistence Entropy")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    if outpath:
        plt.savefig(os.path.join(outpath, 'multiscale_entropy.png'), dpi=300)

    #plt.show()
    plt.clf()

def plot_divergence_heatmap_matplotlib_annotated(matrix, window_sizes, method='l2', title='Trace Divergence Across Window Sizes', outpath=''):
    """
    Plot a divergence heatmap using matplotlib, highlighting the most and least stable windows.

    Parameters:
        matrix (2D array): Divergence matrix
        window_sizes (list): List of window sizes
        method (str): 'l2' or 'correlation'
        title (str): Plot title
    """

    # Compute average divergence
    avg_div = matrix.mean(axis=1)
    best_idx = int(np.argmin(avg_div))
    worst_idx = int(np.argmax(avg_div))

    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.imshow(matrix, cmap='viridis', interpolation='nearest')

    # Show all ticks and label them
    ax.set_xticks(np.arange(len(window_sizes)))
    ax.set_yticks(np.arange(len(window_sizes)))
    ax.set_xticklabels(window_sizes)
    ax.set_yticklabels(window_sizes)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # Annotate cells with values
    for i in range(len(window_sizes)):
        for j in range(len(window_sizes)):
            value = matrix[i, j]
            color = "white" if value > matrix.max() / 2 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color)

    # Highlight best and worst rows/cols with borders
    def draw_box(i, color):
        ax.add_patch(plt.Rectangle(
            (i - 0.5, i - 0.5), 1, 1,
            fill=False, edgecolor=color, linewidth=2
        ))
        # Annotate with tag
        ax.text(i, -0.7, "BEST" if color == "lime" else "WORST",
                ha="center", va="center", fontsize=8, color=color)

    draw_box(best_idx, "lime")
    draw_box(worst_idx, "red")

    ax.set_title(f"{title} ({method.upper()})")
    ax.set_xlabel("Window Size")
    ax.set_ylabel("Window Size")

    fig.colorbar(cax)
    plt.tight_layout()
    plt.savefig(os.path.join(outpath, 'divergence_heatmap_' + method + '.png'), dpi=300)
    #plt.show()
    plt.clf()

def generate_reduced_embeddings_for_plotting(
    graph_files: List[str],
    model_path: str,
    window_size: int = 5,
    window_index: int = 0,
    walk_length: int = 40,
    num_walks: int = 10,
    umap_subset_size: int = 500,
    seed: int = None
) -> np.ndarray:
    """
    Generate UMAP-reduced edge embeddings for visualization.

    Parameters:
        graph_files (list): Sorted list of graph .pkl files.
        model_path (str): Path to the trained global Word2Vec model.
        window_size (int): Number of graphs to include in the window.
        window_index (int): Which window to visualize (0 = first).
        walk_length (int): Max walk length for random paths.
        num_walks (int): Number of random walks to sample.
        umap_subset_size (int): Max number of edge embeddings to reduce.
        seed (int): Random seed for reproducibility.

    Returns:
        np.ndarray: UMAP-reduced 2D edge embeddings.
    """
    import random
    random.seed(seed)
    np.random.seed(seed)

    window_paths = graph_files[window_index:window_index + window_size]
    graphs = load_graphs_from_paths(window_paths)
    G = union_graphs(graphs)

    node_embeddings = compute_graph_embedding_global_model(model_path, G)
    edge_embs = compute_edge_embeddings(G, node_embeddings)

    if len(edge_embs) == 0:
        raise ValueError("No valid edge embeddings found for plotting.")

    if len(edge_embs) > umap_subset_size:
        indices = farthest_point_sampling(edge_embs, k=umap_subset_size, seed=seed)
        edge_embs = edge_embs[indices]

    reduced = reduce_embeddings_umap(edge_embs)
    return reduced

def visualize_reduced_embeddings(reduced):
    plt.figure(figsize=(12, 5))
    plt.scatter(reduced[:, 0], reduced[:, 1], color='black')
    plt.title('Reduced Embeddings')
    #plt.show()
    plt.clf()

def plot_wasserstein_smoothed(h0_distances, h1_distances, stride=1, date=54, title="Smoothed Wasserstein Distance Over Time", outpath=''):
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={'hspace': 0.3})
    steps = list(range(0, len(h0_distances) * stride, stride))
    lines = ["-", "--", "-.", ":"]
    linecycler = cycle(lines)

    h0_smoothed = savgol_filter(h0_distances, window_length=5, polyorder=2)
    h1_smoothed = savgol_filter(h1_distances, window_length=5, polyorder=2)
    
    axs[0].plot(steps, h0_smoothed, label="H0 (components)", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')
    axs[0].plot(steps, h1_smoothed, label="H1 (loops)", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')

    axs[0].set_ylabel('Normalized Wasserstein Distances')

    h0_grad_1 = np.gradient(h0_smoothed)
    h0_grad_2 = np.gradient(h0_grad_1)

    h1_grad_1 = np.gradient(h1_smoothed)
    h1_grad_2 = np.gradient(h1_grad_1)
    
    axs[1].plot(steps, h0_grad_1, label="H0 1st Derivative", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')
    axs[1].plot(steps, h1_grad_1, label="H1 1st Derivative", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')

    axs[1].plot(steps, h0_grad_2, label="H0 2nd Derivative", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')
    axs[1].plot(steps, h1_grad_2, label="H1 2nd Derivative", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')

    axs[1].set_ylabel('Derivative')
    
    if date is not None:
        axs[0].axvline(x=date, color='black', linestyle='--', linewidth=1)
        axs[1].axvline(x=date, color='black', linestyle='--', linewidth=1)

    axs[0].legend(loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.15))
    axs[1].legend(loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.15))
    axs[0].grid(True)
    axs[1].grid(True)

    axs[1].set_xlabel("Time Step")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if outpath:
        filename = os.path.join(outpath, 'distance_derivatives.png')
        plt.savefig(filename, dpi=300)

    #plt.show()
    plt.clf()

def plot_entropies_smoothed(entropy_h0, entropy_h1, stride=1, date=54, title="Smoothed Persistence Entropies Over Time", outpath=''):
    fig, axs = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={'hspace': 0.3})
    steps = list(range(0, len(entropy_h0) * stride, stride))
    lines = ["-", "--", "-.", ":"]
    linecycler = cycle(lines)

    h0_smoothed = savgol_filter(entropy_h0, window_length=5, polyorder=2)
    h1_smoothed = savgol_filter(entropy_h1, window_length=5, polyorder=2)
    
    axs[0].plot(steps, h0_smoothed, label="H0 (components)", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')
    axs[0].plot(steps, h1_smoothed, label="H1 (loops)", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')

    axs[0].set_ylabel('Normalized Entropy')

    h0_grad_1 = np.gradient(h0_smoothed)
    h0_grad_2 = np.gradient(h0_grad_1)

    h1_grad_1 = np.gradient(h1_smoothed)
    h1_grad_2 = np.gradient(h1_grad_1)
    
    axs[1].plot(steps, h0_grad_1, label="H0 1st Derivative", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')
    axs[1].plot(steps, h1_grad_1, label="H1 1st Derivative", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')

    axs[1].plot(steps, h0_grad_2, label="H0 2nd Derivative", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')
    axs[1].plot(steps, h1_grad_2, label="H1 2nd Derivative", linestyle=next(linecycler), marker=None, linewidth=0.5, color='black')

    axs[1].set_ylabel('Derivative')
    
    if date is not None:
        axs[0].axvline(x=date, color='black', linestyle='--', linewidth=1)
        axs[1].axvline(x=date, color='black', linestyle='--', linewidth=1)

    axs[0].legend(loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.15))
    axs[1].legend(loc='upper center', ncol=4, bbox_to_anchor=(0.5, 1.15))
    axs[0].grid(True)
    axs[1].grid(True)

    axs[1].set_xlabel("Time Step")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if outpath:
        filename = os.path.join(outpath, 'entropy_derivatives.png')
        plt.savefig(filename, dpi=300)

    #plt.show()
    plt.clf()

def plot_cross_correlation(trace_h0, trace_h1, title="Cross-Correlation: H0 vs H1", normalize=True, max_lag=None, outpath='', name=''):
    """
    Plot cross-correlation between two signals (H0 and H1).

    Parameters:
        trace_h0 (array-like): First time series (e.g., entropy or distance for H0)
        trace_h1 (array-like): Second time series (e.g., entropy or distance for H1)
        title (str): Plot title
        normalize (bool): Whether to z-score normalize before computing correlation
        max_lag (int or None): Max lag for display; default uses full range
    """
    trace_h0 = np.array(trace_h0)
    trace_h1 = np.array(trace_h1)

    if normalize:
        trace_h0 = zscore(trace_h0, nan_policy='omit')
        trace_h1 = zscore(trace_h1, nan_policy='omit')

    # Handle NaNs
    mask = ~np.isnan(trace_h0) & ~np.isnan(trace_h1)
    trace_h0 = trace_h0[mask]
    trace_h1 = trace_h1[mask]

    # Ensure equal length
    min_len = min(len(trace_h0), len(trace_h1))
    trace_h0 = trace_h0[:min_len]
    trace_h1 = trace_h1[:min_len]

    # Compute cross-correlation
    corr = correlate(trace_h1, trace_h0, mode='full') / min_len
    lags = np.arange(-min_len + 1, min_len)

    # Optional truncation
    if max_lag is not None:
        lag_mask = (lags >= -max_lag) & (lags <= max_lag)
        corr = corr[lag_mask]
        lags = lags[lag_mask]

    # Find peak lag
    peak_lag = lags[np.argmax(np.abs(corr))]
    peak_val = corr[np.argmax(np.abs(corr))]

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(lags, corr, label="Cross-correlation", color="black")
    plt.axvline(0, color="gray", linestyle="--", label="Lag 0")
    plt.axvline(peak_lag, color="black", linestyle="--", label=f"Peak lag = {peak_lag}")
    plt.title(title)
    plt.xlabel("Lag")
    plt.ylabel("Correlation")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_path, name + '_' + 'cross_correlation.png'))
    #plt.show()
    plt.clf()