#!/usr/bin/env python
"""
@author: DemetersSon83
"""

import helper_monkey as mojo
import hyperparameters as params
import newsplex
import os

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', category=UserWarning)


if __name__ == '__main__':
    args = mojo.parse_args()
    args_dict = vars(args)
    output_path = args_dict['date'].replace('-', '_')
    mojo.check_directory(output_path)

    if args_dict['method'] == 'news':
        if args_dict['key'] is None:
            try:
                api_key = mojo.get_key('API_KEY.json', key='api_key')
            except:
                raise ValueError(f"API Key is missing. Include --key parameter or API key JSON file with key='api_key'")
        else:
            api_key = args_dict['key']

        # Run news download script
        nltk_resources = ['punkt', 'averaged_perceptron_tagger', 'stopwords', 'wordnet', 'omw-1.4']
        print('Checking and Updating NLTK Resources...')
        mojo.download_nltk_resources(nltk_resources)
        print('NLTK Resources Updated.')

        # Run news query
        aggregator = newsplex.newsaggregator(filepath=args_dict['date'], API_key=api_key)
        aggregator.run_query(args_dict['date'], date_bracket=args_dict['span'], d_delta=params.params['d_delta'], total_pages=params.params['total_pages'])
        
        # Generate JSON files
        aggregator.generate_json()
        
        # Build graphs
        aggregator.build_graphs()
            

    elif args_dict['method'] == 'analysis':
        if args_dict['threads'] is None:
            n_jobs_global = mojo.adaptive_n_jobs()

        # Train global Word2Vec model
        news_results = newsplex.newsplex(filepath=output_path)
        news_results.build_model()

        # Compute persistences
        print(f'Running on {n_jobs_global} threads...')
        news_results.compute_persistences(graph_file_limit=150, window_size = params.params['window_size'], stride = params.params['stride'], 
                                         edge_sample_size = params.params['edge_sample_size'], umap_subset_size = params.params['umap_subset_size'], walk_length = params.params['walk_length'], 
                                         num_walks = params.params['num_walks'], embedding_dim = params.params['dimensions'], max_dimension = params.params['max_dimension'], 
                                         workers = params.params['workers_per_model'], n_jobs = n_jobs_global, epochs = params.params['epochs'], seed = params.params['seed'])

        # Plot persistences
        news_results.build_plots()

    else:
         raise ValueError(f"Invalid entry encountered: {args_dict['method']}. Acceptable values are 'news' or 'analysis.'")
    
