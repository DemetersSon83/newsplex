#!/usr/bin/env python
"""
@author: DemetersSon83
"""

import datetime

__all__ = ['newsplex', 'news_query', 'hyperparameters', 'helper_monkey', 'discursive_graph_generator', 'run']
__title__ = 'newsplex'
__version__ = '1.0'
__license__ = 'MIT'
_this_year = datetime.datetime.now(tz=datetime.UTC).date().year
__copyright__ = f"Copyright {_this_year} Mark M. Bailey, PhD"

from .newsplex import newsaggregator, newsplex
from .news_query import run_news, gen_metadata
from .discursive_graph_generator import (
    process_csv_files,
    find_item_length,
    time_selector,
    iter_graph_builder,
    generate_mapping,
    relabel_graphs,
    flatten_graph_series,
    generate_flattened_walks,
    generate_w2v_model,
    analyze_graph_windows,
    compute_persistence_entropy,
    compute_wasserstein_series,
    plot_wasserstein_smoothed,
    plot_entropies_smoothed,
    plot_cross_correlation
)
from .helper_monkey import (
    parse_args,
    adaptive_n_jobs,
    get_key,
    check_global_w2v_model_exists,
    download_nltk_resources
)
from .hyperparameters import params