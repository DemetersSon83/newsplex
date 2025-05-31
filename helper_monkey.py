#!/usr/bin/env python
"""
@author: DemetersSon83
"""

"""
TEXT
"""

import argparse
import psutil
import hashlib
import sys
import os
from contextlib import contextmanager
import json
import networkx as nx
import pickle
import nltk
import random
from typing import List

"""
Helper Functions
"""
# Get run arguments
def parse_args():
    parser = argparse.ArgumentParser(
        description="Run text processing pipeline over a specified date range and method."
    )

    parser.add_argument(
        "--date",
        type=str,
        required=True,
        help="Start date for processing in YYYY-MM-DD format (e.g., 2023-10-07)"
    )

    parser.add_argument(
        "--span",
        type=int,
        default=100,
        help="Number of days to include in the date span (default: 100)"
    )

    parser.add_argument(
        "--method",
        type=str,
        choices=["news", "analysis"],
        required=True,
        help="Processing method to apply. Must be one of: 'news', 'analysis'"
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Number of threads to use (default: all available cores)"
    )

    parser.add_argument(
        "--key",
        type=str,
        default=None,
        help="API Key for NewsAPI."
    )

    return parser.parse_args()

# get safe number of cores
def adaptive_n_jobs(per_job_gb=1.5, max_jobs=None, safety_buffer=2.0):
    free_memory_gb = psutil.virtual_memory().available / 1e9
    usable_memory = max(free_memory_gb - safety_buffer, 0)
    cpu_count = os.cpu_count() if max_jobs is None else min(os.cpu_count(), max_jobs)
    max_by_memory = int(usable_memory // per_job_gb)
    return max(1, min(cpu_count, max_by_memory))

# Check if Word2Vec model exists
def check_global_w2v_model_exists(model_path, filename="word2vec_model.model"):
    """
    Check if a trained Word2Vec model exists at the specified path.

    Parameters:
        model_path (str): Path to the directory where the model file should be stored.
        filename (str): Name of the model file (default: "word2vec_model.model")

    Returns:
        bool: True if model file exists, False otherwise.
    """
    full_path = os.path.join(model_path, filename)
    return os.path.isfile(full_path)

# Get API key from json file
def get_key(key_location, key='api_key'):
    with open(key_location, 'r') as json_file:
        api_dict = json.load(json_file)
    api_key = api_dict[key]
    return api_key

def make_hash(string):
    s = str(string)
    m = hashlib.sha256()
    encoded = s.encode('utf-8')
    m.update(encoded)
    return m.hexdigest()

def load_json(filepath):
    with open(filepath, 'r') as json_file:
        output = json.load(json_file)
    return output

def clean_diagram_json(diagram_json, cap=1e6):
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

def fix_json(json_path):
    with open(json_path, "r") as f:
        raw = f.read()
    raw = raw.replace("Infinity", "null")
    data = json.loads(raw)
    return data

def load_graph(filepath):
    with open(filepath, 'rb') as f:
        G = pickle.load(f)
    return G

def save_graph(G, filepath):
    with open(filepath, 'wb') as f:
        pickle.dump(G, f)

def check_directory(directory):
    if not os.path.isdir(directory):
        os.mkdir(directory)

def single_random_walk(G: nx.Graph, max_length: int, seed: int = None) -> List[str]:
    if seed is not None:
        random.seed(seed)
    nodes = list(G.nodes())
    if len(nodes) < 2:
        return []
    p, q = random.sample(nodes, 2)
    path = [p]
    current = p
    visited = {p}
    for _ in range(max_length - 1):
        neighbors = list(G.neighbors(current))
        unvisited_neighbors = [n for n in neighbors if n not in visited]
        if not unvisited_neighbors:
            break
        next_node = random.choice(unvisited_neighbors)
        path.append(next_node)
        visited.add(next_node)
        current = next_node
        if current == q:
            break
    return [str(n) for n in path] if len(path) > 1 else []

# Get NLTK sources
def download_nltk_resources(resources):
    """
    Silently download a list of NLTK resources if not already present.

    Parameters:
        resources (list of str): List of resource names (e.g., 'punkt', 'stopwords')
    """
    for resource in resources:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

@contextmanager
def suppress_output():
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = devnull
            sys.stderr = devnull
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr