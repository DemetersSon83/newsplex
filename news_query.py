#!/usr/bin/env python
"""
@author: DemetersSon83
"""

import helper_monkey as mojo

from tqdm import tqdm
import requests
from datetime import datetime, timedelta
import pandas as pd
import os

"""
Functions to build NewsAPI query.
"""
def construct_query(api_key, from_date, to_date, source_str, page=1):
    # from_date format : YYYY-MM-DD
    # limit per page: 100
    end_point = f'https://newsapi.org/v2/everything?from={from_date}&to={to_date}&language=en&page={str(page)}&sources={source_str}&apiKey={api_key}'
    return end_point

def run_query(url):
    response = requests.get(url)
    return response

def run_multi_query(api_key, from_date, to_date, source_str, total_pages=1):
    page_list = list(range(1,total_pages+1))
    responses = []
    for page in page_list:
        url = construct_query(api_key, from_date, to_date, source_str, page=page)
        response = run_query(url)
        responses.append(response)
    return responses

def agg_responses(responses):
    output = []
    for r in responses:
        o = filter_response(r)
        output.extend(o)
    return output

"""
Functions to filter and aggragate responses.
"""
def filter_response(response):
    if response.status_code == 200:
        json_ = response.json()
        totalResults = json_['totalResults']
        output = []
        for s in json_['articles']:
            output.append({'author':s['author'], 'title':s['title'], 
                           'date':s['publishedAt'], 'text':s['content']})
        return output
    else:
        print('ERROR: Response failed.')
        return []

def date_convert(date_string):
    try:
        date_object = datetime.strptime(date_string, '%Y-%m-%dT%H:%M:%SZ')
    except:
        date_object = datetime.strptime(date_string, '%Y-%m-%d')
    return date_object

def convert_all_dates(csv_file, metadata):
    df = pd.read_csv(csv_file)
    response_output = df.to_dict(orient='records')
    start_date = date_convert(metadata['start'])
    for a in response_output:
        date_ = date_convert(a['date'])
        delta = date_ - start_date
        a.update({'day':delta.days, 'hour':delta.total_seconds()/3600.0})
    return response_output

"""
Functions to process and save responses.
"""
def gen_date_list(start_date, end_date, d_delta=1):
    start = datetime.strptime(start_date, '%Y-%m-%d')
    end = datetime.strptime(end_date, '%Y-%m-%d')
    date_delta = end - start
    days = date_delta.days
    d_ = timedelta(days=d_delta)
    date_list = []
    for d in range(days):
        s = start.strftime('%Y-%m-%d')
        s_ = start + d_
        s1 = s_.strftime('%Y-%m-%d')
        date_list.append((s,s1))
        start = s_
    return date_list

def run_news(start_date, end_date, sources, api_key, filepath='news_data', d_delta=1, total_pages=10):
    date_list = gen_date_list(start_date, end_date, d_delta=d_delta)
    for l in range(len(sources)):
        print(f'Running source list {l}.')
        for d in tqdm(date_list):
            responses = run_multi_query(api_key, d[0], d[1], sources[l], total_pages=total_pages)
            aggregated = agg_responses(responses)
            if len(aggregated) != 0:
                filename = os.path.join(filepath, f'date_range_' + d[0] + f'_' + d[1] + f'_{l}.csv')
                df = pd.DataFrame(aggregated)
                df.to_csv(filename)

def gen_metadata(directory, event_date):
    files = os.listdir(directory)
    csv_files = [f for f in files if '.csv' in f]
    dates_list = []
    for f in tqdm(csv_files):
        df = pd.read_csv(os.path.join(directory, f))
        dates_list.extend(list(df['date']))
    dates_list = [d.split('T')[0] for d in dates_list]
    dates_list = list(set(dates_list))
    date_objects = [datetime.strptime(date_string, '%Y-%m-%d') for date_string in dates_list]
    sorted_date_objects = sorted(date_objects)
    date_strings = [d.strftime('%Y-%m-%d') for d in sorted_date_objects]
    try:
        event_date_index = date_strings.index(event_date)
    except:
        event_date_index = len(date_strings)/2
    min_date = min(date_objects)
    max_date = max(date_objects)
    out_dict = {'start':min_date.strftime('%Y-%m-%d'), 'end':max_date.strftime('%Y-%m-%d'), 'event_date':event_date, 'event_index':event_date_index}
    with open(os.path.join(directory,'metadata.json'), 'w') as json_file:
        json.dump(out_dict, json_file)