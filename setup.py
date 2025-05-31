#!/usr/bin/env python
"""
@author: DemetersSon83
"""

from setuptools import setup, find_packages

with open("README.md", "r") as fh:
    long_description = fh.read()

setup(
    name='newsplex',
    version='1.0',
    description='Topological data analysis of news media using persistent homology and graph embeddings',
    author='Mark M. Bailey, PhD',
    author_email='mark@drmmbailey.com',
    license='MIT',
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        'numpy',
        'scipy',
        'pandas',
        'requests',
        'matplotlib',
        'networkx',
        'gensim',
        'nltk',
        'tqdm',
        'joblib',
        'umap-learn',
        'scikit-learn',
        'karateclub',
        'gudhi'
    ],
    python_requires='>=3.8',
    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Topic :: Scientific/Engineering :: Information Analysis',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
    ],
    keywords='TDA topology news NLP persistent-homology graph-embeddings',
)