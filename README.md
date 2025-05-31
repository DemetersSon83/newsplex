# Newsplex: Topological News Analytics

(C) 2025 Mark M. Bailey, PhD

## About

**Newsplex** is a research-oriented Python framework that ingests and analyzes news articles using topological data analysis (TDA) and graph-based word embeddings. It is designed to identify discursive structure, persistence patterns, and anomalies over time in public discourse.

---

## Key Features

- **Automated News Collection** from [NewsAPI](https://newsapi.org)
- **Natural Language Preprocessing** and lemmatized noun phrase extraction
- **Temporal Graph Construction** linking co-occurring phrases
- **Random Walk–based Word2Vec Embeddings**
- **Persistent Homology** via GUDHI and Wasserstein metrics
- **Entropy and Topological Divergence Visualization**
- **Multiscale Windowed Analysis** using UMAP-reduced edge embeddings

---

## Repository Structure
```
├── run.py                         # Entry point for news collection or analysis
├── newsplex.py                    # Main classes: `newsaggregator`, `newsplex`
├── news_query.py                  # API interaction and metadata utilities
├── hyperparameters.py             # Central config for model and analysis parameters
├── helper_monkey.py               # Utility functions and multiprocessing helpers
├── discursive_graph_generator.py  # Graph construction and TDA pipeline
```

---

## Getting Started

### 1. Install Dependencies

`pip install -r requirements.txt`

### 2. Run News Aggregation
This downloads articles and builds graphs.

`python run.py --date 2024-11-01 --method news --key YOUR_API_KEY`

### 3. Run TDA Analysis
Once graphs are built, run persistence and entropy computations.

`python run.py --date 2024-11-01 --method analysis --threads 8`

---

## Configuration
Edit `hyperparameters.py` to adjust model parameters.

---

## Output
news_data/graphs/: Serialized networkx graphs
news_data/model/: Trained Word2Vec model
news_data/output/:
Wasserstein distance plots
Entropy plots
Cross-correlation plots

---

## Updates
* 2025-01-17: Initial commit.

---

## Citation

If you use this work, please cite:

```bibtex
@misc{bailey2025topo,
  title   = {Detecting Narrative Shifts through Persistent Structures: A Topological Analysis of Media Discourse},
  author  = {Mark M. Bailey, Mark I. Heiligman},
  year    = {2025},
  eprint  = {arXiv:xxxx.xxxxx},
  archivePrefix = {arXiv},
  primaryClass = {cs.SI}
}