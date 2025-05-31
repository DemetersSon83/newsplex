#!/usr/bin/env python
"""
@author: DemetersSon83
"""

"""
TEXT
"""

import helper_monkey as mojo
import news_query
import discursive_graph_generator
import hyperparameters as params

import os
from datetime import datetime, timedelta
import glob



class newsaggregator():
    """
    News aggregator downloads news articles from the NewsAPI service and preprocesses them for topological analysis.
    """
    def __init__(self, key_location, **kwargs):
        self.filepath = kwargs.pop('filepath', 'news_data')
        self.json_path = os.path.join(self.filepath, 'pre_json')
        self.api_key = kwargs.pop('API_key', '')
        sources_1 = 'abc-news,al-jazeera-english,associated-press,axios,bloomberg,business-insider,cbs-news,cnn,espn,fox-news,google-news,hacker-news,ign,msnbc,national-geographic,national-review,nbc-news,new-scientist,newsweek'
        sources_2 = 'new-york-magazine,next-big-future,politico,recode,reddit-r-all,reuters,techcrunch,techradar,the-american-conservative,the-hill,the-huffington-post,the-next-web,the-wall-street-journal,the-washington-post,the-washington-times,time,usa-today,vice-news,wired'
        self.sources = [sources_1, sources_2]

    
    def run_query(self, event_date, **kwargs):
        """
        event date format: YYYY-MM-DD
        """
        d_delta = kwargs.pop('d_delta', 1)
        total_pages = kwargs.pop('pages', 10)
        date_bracket = kwargs.pop('date_bracket', 100)

        mojo.check_directory(self.filepath)

        event_date_object = datetime.strptime(event_date, '%Y-%m-%d')
        # get start and end dates
        delta = timedelta(days=date_bracket)
        start = event_date_object - delta
        end = event_date_object + delta
        start_date = start.strftime('%Y-%m-%d')
        end_date = end.strftime('%Y-%m-%d')

        # run query
        print('Running News Query...')
        news_query.run_news(start_date, end_date, self.sources, self.api_key, filepath=self.filepath, d_delta=d_delta, total_pages=total_pages)
        print('News API Query Complete')

        print('Generating Metadata...')
        news_query.gen_metadata(self.filepath, event_date)
        print(f'News Data Saved in {self.filepath}.')


    def generate_json(self):
        """
        Generates JSON file from downloaded news csv files. Aggregates on day and extracts noun phrases.
        """
        mojo.check_directory(self.json_path)
            
        print('Generating Master JSON File.')
        discursive_graph_generator.process_csv_files(self.filepath)

        json_file_path = os.path.join(self.json_path, 'pre_json.json')

        dataset = mojo.load_json(json_file_path)

        print('Generating Day Aggregated JSON Files.')
        item_length = discursive_graph_generator.find_item_length(dataset, scale='day')
        print(f'Day Vector Size: {item_length}')
        discursive_graph_generator.time_selector(dataset, self.filepath, scale='day')
        print('Day Aggregation Complete.')


    def build_graphs(self):
        """
        Generates graphs from edge JSON files.
        """
        self.graph_directory = os.path.join(self.filepath, 'graphs')
        mojo.check_directory(self.graph_directory)
        
        print('Building Graphs...')
        discursive_graph_generator.iter_graph_builder(self.json_path, self.graph_directory)
        print('Mapping Graph Nodes...')
        graph_map = discursive_graph_generator.generate_mapping(self.graph_directory)
        with open(os.path.join(self.filepath, 'graph_mapping.json'), 'w') as json_file:
            json.dump(graph_map, json_file)
        print('Labeling Graphs...')
        discursive_graph_generator.relabel_graphs(self.graph_directory, graph_map)
        print('Action Complete.')


class newsplex():
    """
    Generates simplicial complex from filtration of news data, weighted by date. Generates persistence distributions using a moving window and computes the Wasserstein distances between persistence diagrams to identify regions of topological variance.
    """
    def __init__(self, **kwargs):
        self.filepath = kwargs.pop('filepath', 'news_data')
        self.graph_path = os.path.join(self.filepath, 'graphs')
        self.json_path = os.path.join(self.filepath, 'pre_json')
        #self.embeddings_path = os.path.join(self.filepath, 'embeddings')
        #mojo.check_directory(self.embeddings_path)
        self.model_path = os.path.join(self.filepath, 'model')
        mojo.check_directory(self.model_path)
        
        with open(os.path.join(self.filepath, 'metadata.json'), 'r') as json_file:
            self.metadata = json.load(json_file)


    def build_model(self):
        """
        Compute word embeddings using Word2vec model.
        """
        if not mojo.check_global_w2v_model_exists(self.model_path):
            # build model
            print('Building Word2Vec model...')
            graph_files = sorted(glob.glob(f"{self.graph_path}/*.pkl"),
                     key=lambda x: int(os.path.basename(x).split('.')[0]))
            print('Flattening Graphs...')
            flat_graph = discursive_graph_generator.flatten_graph_series(graph_files)
            print("Generating Walks...")
            all_paths = discursive_graph_generator.generate_flattened_walks(flat_graph, total_walks=100000, max_length=params.params['walk_length'], seed=params.params['seed'])
            discursive_graph_generator.analyze_walk_coverage(all_paths, graph_files)
            discursive_graph_generator.generate_w2v_model(all_paths, self.model_path, dimensions=params.params['dimensions'], workers=params.params['workers_per_model'], epochs=params.params['epochs'])
            print('Action Complete.')
        else:
            print('Model Already Exists -- Skipping Training.')

    
    def compute_persistences(self, **kwargs):
        """
        Calculates moving persistence distributions for a single window size.
        """
        window_size = kwargs.pop('window_size', 5)
        n_jobs_global = kwargs.pop('n_jobs_global', 1)
        dimensions = kwargs.pop('dimensions', 64)
        edge_sample_size = kwargs.pop('edge_sample_size', 2500)
        stride = kwargs.pop('stride', 1)
        umap_subset_size = kwargs.pop('umap_subset_size', 700)
        walk_length = kwargs.pop('walk_length', 50)
        num_walks = kwargs.pop('num_walks', 500)
        workers_per_model = kwargs.pop('workers_per_model', 4)
        epochs = kwargs.pop('epochs', 10)
        max_dimension = kwargs.pop('max_dimension', 2)
        seed = kwargs.pop('seed', None)
        graph_files = sorted(glob.glob(f"{self.graph_path}/*.pkl"),
                             key=lambda x: int(os.path.basename(x).split('.')[0]))
        graph_file_limit = kwargs.pop('graph_file_limit', 150)
        
        print('Computing Persistence Diagrams...')
        print(f'Running {n_jobs_global} jobs...')

        graph_files = graph_files[:graph_file_limit]

        diagrams = discursive_graph_generator.analyze_graph_windows(graph_files=graph_files, global_model_path=self.model_path, window_size = window_size, stride = stride, 
                                         edge_sample_size = edge_sample_size, umap_subset_size = umap_subset_size, walk_length = walk_length, 
                                         num_walks = num_walks, embedding_dim = dimensions, max_dimension = max_dimension, 
                                         workers = workers_per_model, n_jobs = n_jobs_global, epochs = epochs, seed = seed)

        with open(os.path.join(self.graph_path, 'computed_distances.json'), 'w') as json_file:
            json.dump({0:diagrams}, json_file)
        
        print('Homology Computation Complete.')


    def build_plots(self, **kwargs):
        """
        Plots Wasserstein distances and persistence entropy.
        """
        json_path = os.path.join(self.graph_path, 'computed_distances.json')
        self.output_directory = os.path.join(self.filepath, 'output')
        mojo.check_directory(self.output_directory)
        stride = kwargs.pop('stride', 1)
        
        data = mojo.fix_json(json_path)
        diagram_data =  mojo.clean_diagram_set(data)
        event_index = self.metadata['event_index']

        # Compute Distances
        print('Computing Wasserstein Distances...')
        dist_h0 = discursive_graph_generator.compute_wasserstein_series(diagram_data[0], dim=0)
        dist_h1 = discursive_graph_generator.compute_wasserstein_series(diagram_data[0], dim=1)
        print(f'Saving Wasserstein Distance Plot to {self.output_directory}')
        discursive_graph_generator.plot_wasserstein_smoothed(dist_h0, dist_h1, stride=stride, date=event_index, title="Smoothed Wasserstein Distance Over Time", outpath=self.output_directory)

        # Compute Entropies
        print('Computing Entropies...')
        entropy_h0 = [discursive_graph_generator.compute_persistence_entropy(dgm, dim=0) for dgm in diagram_data[0]]
        entropy_h1 = [discursive_graph_generator.compute_persistence_entropy(dgm, dim=1) for dgm in diagram_data[0]]
        print(f'Saving Entropy Plot to {self.output_directory}')
        discursive_graph_generator.plot_entropies_smoothed(entropy_h0, entropy_h1, stride=stride, date=event_index, title="Smoothed Persistence Entropies Over Time", outpath=self.output_directory)

        # Plot Cross Correlations
        print('Plotting Entropy Cross Correlation...')
        discursive_graph_generator.plot_cross_correlation(entropy_h0, entropy_h1, title="Entropy H0 vs H1", max_lag=50, outpath=self.output_directory, name='entropy')
        print(f'Saving Entropy Cross Correlation Plot to {self.output_directory}')
        print('Plotting Entropy Cross Correlation...')
        discursive_graph_generator.plot_cross_correlation(dist_h0, dist_h1, title="Wasserstein H0 vs H1", max_lag=50, outpath=self.output_directory, name='wasserstein')
        print(f'Saving Distance Cross Correlation Plot to {self.output_directory}')

        print('Plotting Results Complete.')
        
        

        
        