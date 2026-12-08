import argparse
from collections.abc import Mapping
import os
from pathlib import Path
from time import perf_counter
import pandas as pd
import yaml
from constants import NAN_VALUES
from llm_inference import retrieve_seed_types, cluster_type_annotation, closed_cta_single, judge_column_type
from compute_features import (NUM_FEATURE_MODES, compute_column_name_embeddings, compute_column_value_embeddings,
                              compute_numerical_column_embeddings, normalize_numerical_features,
                              numerical_weight_fractions)
from utils import get_embeddings_index, normalize_string
from sentence_transformers import  SentenceTransformer, util
from sklearn.preprocessing import normalize
import pickle
import json
from tqdm import tqdm
from pandas.api.types import is_numeric_dtype
import numpy as np


def store_checkpoint(path, value):
    pending = path.with_suffix('.tmp')
    with pending.open('wb') as file:
        pickle.dump(value, file)
    pending.replace(path)


class TableFrames(Mapping):
    """Keep one parsed CSV at a time for collections too large to retain in memory."""

    def __init__(self, path):
        self.path = path
        self.names = tuple(name for name in os.listdir(path) if name.endswith('.csv'))
        self.frame = None
        self.last = None

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)

    def __contains__(self, name):
        return name in self.names

    def __getitem__(self, name):
        if name not in self:
            raise KeyError(name)
        if name != self.last:
            self.frame = self.last = None
            self.frame = pd.read_csv(os.path.join(self.path, name), na_values=NAN_VALUES)
            self.last = name
        return self.frame


class Stratyper:

    @classmethod
    def from_config(cls, config, *, lazy_frames=False):
        return cls(
            dataset_path=config['dataset_path'], respath=config['results_path'], metadata_path=config.get('metadata_path'),
            other_annotations_paths=config.get('other_annotations_paths'), providers=config['providers'],
            models=config['models'], temperatures=config['temperatures'],
            thresholds={'name_clusters': config['name_clusters'], 'value_clusters': config['value_clusters']},
            number_of_samples_ctd=config['number_of_samples_ctd'], number_of_samples_ccta=config['number_of_samples_ccta'],
            number_of_rows_ccta=config['number_of_rows_ccta'], number_of_rows_judge=config['number_of_samples_judge'],
            min_cluster_size=config['min_cluster_size'], sampling_type=config['sampling_type'], context=config['context'],
            ccta_refinement=config.get('ccta_refinement', False), text_ctd_sampling_type=config.get('text_ctd_sampling_type'),
            text_ctd_sample_budget=config.get('text_ctd_sample_budget', 10), ctd_sampling_seed=config.get('ctd_sampling_seed', 0),
            text_ctd_sampling_scope=config.get('text_ctd_sampling_scope', 'column'),
            num_feature_mode=config.get('num_feature_mode', 'both'), num_hist_weight=config.get('num_hist_weight', 0.5),
            num_mag_weight=config.get('num_mag_weight', 0.5),
            ctd_response_attempts=config.get('ctd_response_attempts', 1),
            lazy_frames=lazy_frames,
        )

    def __init__(self, dataset_path: str, respath: str, metadata_path: str, other_annotations_paths: dict[str, str], thresholds: dict[str, list[float]], 
                 number_of_samples_ctd: int, number_of_samples_ccta: int,number_of_rows_ccta: int, number_of_rows_judge:int,
                 min_cluster_size: int, sampling_type: str, providers: dict[str, str], models: dict[str, str], 
                 temperatures: dict[str, float], context:str, ccta_refinement: bool = False,
                 text_ctd_sampling_type: str | None = None, text_ctd_sample_budget: int = 10,
                 ctd_sampling_seed: int = 0, text_ctd_sampling_scope: str = 'column',
                 num_feature_mode: str = 'both', num_hist_weight: float = 0.5, num_mag_weight: float = 0.5,
                 ctd_response_attempts: int = 1, lazy_frames: bool = False):
        if num_feature_mode not in NUM_FEATURE_MODES:
            raise ValueError(f'Unsupported num_feature_mode: {num_feature_mode}')
        if num_feature_mode == 'weighted':
            numerical_weight_fractions(num_hist_weight, num_mag_weight)
        sampling_methods = {'column': (None, 'character_pattern'),
                            'cluster': ('random', 'length', 'character_pattern', 'character_pattern_tail')}
        if text_ctd_sampling_scope not in sampling_methods:
            raise ValueError('text_ctd_sampling_scope must be column or cluster.')
        if text_ctd_sampling_type not in sampling_methods[text_ctd_sampling_scope]:
            raise ValueError(f'Unsupported CTD sampler {text_ctd_sampling_type!r} for {text_ctd_sampling_scope} scope.')
        if text_ctd_sampling_type is not None:
            if type(text_ctd_sample_budget) is not int or text_ctd_sample_budget <= 0:
                raise ValueError('text_ctd_sample_budget must be a positive integer.')
            if type(ctd_sampling_seed) is not int:
                raise ValueError('ctd_sampling_seed must be an integer.')
        self.dataset_path= dataset_path
        self.respath = respath
        self.metadata_path = metadata_path
        self.other_annotations_paths = other_annotations_paths
        self.thresholds = thresholds
        self.number_of_rows_ccta = number_of_rows_ccta
        self.number_of_rows_judge = number_of_rows_judge
        self.context = context
        self.number_of_samples_ctd = number_of_samples_ctd
        self.number_of_samples_ccta = number_of_samples_ccta
        self.min_cluster_size = min_cluster_size
        self.providers = providers
        self.models = models
        self.temperatures = temperatures
        self.sampling_type = sampling_type
        self.text_ctd_sampling_type = text_ctd_sampling_type
        self.text_ctd_sample_budget = text_ctd_sample_budget
        self.ctd_sampling_seed = ctd_sampling_seed
        self.text_ctd_sampling_scope = text_ctd_sampling_scope
        self.ctd_response_attempts = ctd_response_attempts
        self.num_feature_mode = num_feature_mode
        self.num_hist_weight = num_hist_weight
        self.num_mag_weight = num_mag_weight
        frames = TableFrames(self.dataset_path)
        self.dataframes = frames if lazy_frames else dict(frames)
        self.lazy_frames = lazy_frames
        self.table_rows = dict()
        self.column_dtypes = dict()
        self._is_num = dict()
        self.annotations = {'stage_1': dict(), 'stage_2': dict()}
        self.communities_names_columns = dict()
        self.communities_values_columns = dict()
        self.clusters_combined = dict()
        self.input_tokens_ccta = 0
        self.output_tokens_ccta = 0
        self.ccta_refinement = ccta_refinement

        if not os.path.exists(self.respath):
            os.makedirs(self.respath)

        for fname, df in self.dataframes.items():
            self.table_rows[fname] = len(df)
            dtypes = df.dtypes.to_dict()
            self.column_dtypes[fname] = dtypes
            self._is_num[fname] = {column: is_numeric_dtype(dtype) for column, dtype in dtypes.items()}
        if lazy_frames:
            frames.frame = frames.last = None

    def compute_clusters(self, embedding_path: str, print_progress: bool = True, recompute: bool = False,
                         *, resume_value_embeddings: bool = False):

        started = perf_counter()

        def communities_columns(communities:list[list[int]], index_file_column: dict[int, tuple[str, str]]) -> list[list[tuple[str, str]]]:
            communities_columns = [list() for i in range(len(communities))]
            
            for index, community in enumerate(communities):
            
                for c_index in community:
                    file, col = index_file_column[c_index]
                    to_append = [file, col]
                    communities_columns[index].append(to_append)   
            return communities_columns

        embedding_model = self.models['embedding_model']
        model_suffix = embedding_model.replace('/', '_')
        # Unsuffixed historical caches do not identify the representation that produced them.
        number_suffix = f'_{self.num_feature_mode}_v2'
        cache = Path(embedding_path) if embedding_path else None
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            name_path = cache / f'column_name_embeddings_{model_suffix}.pickle'
            text_path = cache / f'column_value_embeddings_{model_suffix}.pickle'
            number_path = cache / f'column_num_value_embeddings_{model_suffix}{number_suffix}.pickle'

        name_cached = bool(cache and name_path.is_file() and not recompute)
        text_cached = bool(cache and text_path.is_file() and not recompute)
        number_cached = text_cached and number_path.is_file()
        self.embedding_cache = dict(zip(('names', 'text', 'numerical'),
                                        ('reused' if cached else 'built' for cached in (name_cached, text_cached, number_cached))))
        if print_progress:
            print('Embedding cache: ' + ', '.join(f'{kind}={state}' for kind, state in self.embedding_cache.items()))

        if name_cached:
            with name_path.open('rb') as file:
                column_name_embeddings = pickle.load(file)
        else:
            column_name_embeddings = compute_column_name_embeddings(self.dataset_path, model_name=embedding_model)
            if cache:
                store_checkpoint(name_path, column_name_embeddings)

        if text_cached:
            with text_path.open('rb') as file:
                column_value_embeddings = pickle.load(file)
            if number_cached:
                with number_path.open('rb') as file:
                    column_num_value_embeddings = pickle.load(file)
            else:
                column_num_value_embeddings = compute_numerical_column_embeddings(
                    self.dataset_path, num_feature_mode=self.num_feature_mode,
                )
                store_checkpoint(number_path, column_num_value_embeddings)
        else:
            table_checkpoints = (cache / f"value_tables_{model_suffix}{number_suffix}"
                                 if cache and resume_value_embeddings and not recompute else None)
            column_value_embeddings, column_num_value_embeddings = compute_column_value_embeddings(
                self.dataset_path, model_name=embedding_model, num_feature_mode=self.num_feature_mode,
                embedding_block_size=8192 if self.lazy_frames else None,
                checkpoint_directory=table_checkpoints,
            )
            if cache:
                store_checkpoint(text_path, column_value_embeddings)
                store_checkpoint(number_path, column_num_value_embeddings)

        clustering_started = perf_counter()
        self.embedding_elapsed_seconds = clustering_started - started

        name_embeddings, index_file_column = get_embeddings_index(column_name_embeddings)
        name_embeddings_norm = normalize(name_embeddings, norm='l2')

        value_embeddings_num, index_column_value_num = get_embeddings_index(column_num_value_embeddings, scale=False)
        value_embeddings_num_norm = normalize_numerical_features(
            value_embeddings_num, self.num_feature_mode, self.num_hist_weight, self.num_mag_weight,
        ) if value_embeddings_num else []
        value_embeddings_norm, index_column_value = [], {}
        if any(column_value_embeddings.values()):
            value_embeddings, index_column_value = get_embeddings_index(column_value_embeddings)
            value_embeddings_norm = normalize(value_embeddings, norm='l2')

        for name_threshold, value_threshold in zip(self.thresholds['name_clusters'], self.thresholds['value_clusters']):
            if print_progress:
                print(f'Computing clusters for thresholds: name clusters - {name_threshold}, value clusters - {value_threshold}')
            communities_names = util.community_detection(name_embeddings_norm, threshold=name_threshold, min_community_size=self.min_cluster_size)
            communities_names_columns = communities_columns(communities_names, index_file_column)

            communities_values = util.community_detection(value_embeddings_norm, threshold=value_threshold, min_community_size=self.min_cluster_size) if len(value_embeddings_norm) else []
            communities_values_columns = communities_columns(communities_values, index_column_value)

            communities_values_num = util.community_detection(value_embeddings_num_norm, threshold=value_threshold, min_community_size=self.min_cluster_size) if len(value_embeddings_num_norm) else []
            communities_values_num_columns = communities_columns(communities_values_num, index_column_value_num)

            communities_values_columns.extend(communities_values_num_columns)

            self.communities_names_columns[name_threshold] = communities_names_columns
            self.communities_values_columns[value_threshold] = communities_values_columns

            column_to_indices = dict()

            for index, community in enumerate(communities_names_columns):
                for col in community:
                    column_to_indices[tuple(col)] = [index]

            for index, community in enumerate(communities_values_columns):
                for col in community:
                    if tuple(col) in column_to_indices:
                        column_to_indices[tuple(col)].append(index)

            keys_list = list(column_to_indices.keys())
            for col in keys_list:
                indices = column_to_indices[col]
                if len(indices) < 2:
                    del column_to_indices[col]

            clusters_combined_dict = dict()

            for col, indices in column_to_indices.items():

                key_val = str(indices[0]) + '-' +  str(indices[1])

                if key_val in clusters_combined_dict:
                    clusters_combined_dict[key_val].append(col)
                else:
                    clusters_combined_dict[key_val] = [col]

            clusters_combined = list(clusters_combined_dict.values())
            clusters_combined = sorted(clusters_combined, key=len, reverse=True)
    
            clusters_combined_filtered = []

            for cluster in clusters_combined:
                if len(cluster) >= self.min_cluster_size:
                    clusters_combined_filtered.append(cluster)
            
            clusters_combined = clusters_combined_filtered

            comnam_indices = set()
            for key in clusters_combined_dict:
                comnam_indices.add(int(key.split('-')[0]))

            # Add remaining name communities that do not appear in combined clusters - do this only for non-numeric columns
            for i in range(len(communities_names_columns)):
                if i not in comnam_indices:
                    if len(communities_names_columns[i]) > self.min_cluster_size:
                        if not self._is_num[communities_names_columns[i][0][0]][communities_names_columns[i][0][1]]:
                            community = [tuple(col) for col in communities_names_columns[i]]
                            clusters_combined.append(community)
        

            self.clusters_combined[(name_threshold, value_threshold)] = clusters_combined

        self.clustering_elapsed_seconds = perf_counter() - clustering_started


    def column_type_discovery(self, store_files: bool = True, print_progress: bool = True):

        if os.path.exists(os.path.join(self.respath, 'annotations_stage_1.pickle')):
            with open(os.path.join(self.respath, 'annotations_stage_1.pickle'), 'rb') as file:
                annotations_stage_1 = pickle.load(file)
            with open(os.path.join(self.respath, 'communities_types.pickle'), 'rb') as file:
                communities_types = pickle.load(file)
            with open(os.path.join(self.respath, 'inverted_index.pickle'), 'rb') as file:
                inverted_index = pickle.load(file)
            with open(os.path.join(self.respath, 'semantic_types.pickle'), 'rb') as file:
                semantic_types = pickle.load(file)
            self.annotations['stage_1'] = annotations_stage_1
            self.semantic_types = semantic_types
            self.inverted_index = inverted_index
            self.communities_types = communities_types
            return

        if self.ccta_refinement:
            api_ccta_refinement = self.providers['ccta']
            model_ccta_refinement = self.models['ccta']
            logpath_ccta_refinement = os.path.join(self.respath, 'logs_stage_1_refinement_ccta.jsonl')
        else:
            api_ccta_refinement = None
            model_ccta_refinement = None
            logpath_ccta_refinement = None  

        name_threshold = self.thresholds['name_clusters'][0]
        value_threshold = self.thresholds['value_clusters'][0]
        if print_progress and len(self.clusters_combined) > 1:
            print(f'Running CTD for thresholds: name clusters - {name_threshold}, value clusters - {value_threshold}')

        semantic_types, inverted_index, communities_types, annotations_stage_1, total_input_tokens, total_output_tokens = retrieve_seed_types(
            file_path=self.dataset_path, log_path_ctd=os.path.join(self.respath, 'logs_ctd.jsonl'),
            clusters=self.clusters_combined[(name_threshold, value_threshold)],
            api_ctd=self.providers['ctd'], model_ctd=self.models['ctd'], sampling=self.sampling_type,
            num_samples=self.number_of_samples_ctd, temperature=self.temperatures['ctd'], context=self.context,
            num_rows=self.number_of_rows_ccta, ccta_refinement=self.ccta_refinement,
            logpath_ccta_refinement=logpath_ccta_refinement, api_ccta_refinement=api_ccta_refinement,
            model_ccta_refinement=model_ccta_refinement, text_ctd_sampling_type=self.text_ctd_sampling_type,
            text_ctd_sample_budget=self.text_ctd_sample_budget, ctd_sampling_seed=self.ctd_sampling_seed,
            text_ctd_sampling_scope=self.text_ctd_sampling_scope, response_attempts=self.ctd_response_attempts,
            dataframes=self.dataframes if self.lazy_frames else None,
        )

        if len(self.clusters_combined) > 1:
            for name_threshold, value_threshold in zip(self.thresholds['name_clusters'][1:], self.thresholds['value_clusters'][1:]):

                if print_progress:
                    print(f'Running CTD and closed-set CTA for thresholds: name clusters - {name_threshold}, value clusters - {value_threshold}')


                clusters_combined_difference = []
                possible_types = dict()

                for cluster in self.clusters_combined[(name_threshold, value_threshold)]:
                    
                    cluster_new = []

                    types_cluster = set()
                    for fname, cname in cluster:

                        if not fname in annotations_stage_1 or not cname in annotations_stage_1[fname]:
                            cluster_new.append((fname, cname))
                        else:
                            types_cluster.update(annotations_stage_1[fname][cname])

                    if cluster_new:
                        clusters_combined_difference.append(cluster_new)
    
    
                    for fname, cname in cluster_new:
                                
                        possible_types[(fname, cname)] = list(types_cluster)

                for cluster in clusters_combined_difference:
                    for fname, cname in cluster:

                        if fname in annotations_stage_1 and cname in annotations_stage_1[fname]:
                            continue
                        else:
                            types = possible_types[(fname, cname)]
                    
                            if types:

                                response, input_tokens_ccta, output_tokens_ccta = closed_cta_single(os.path.join(self.dataset_path,fname), log_path=os.path.join(self.respath, 'logs_stage_1_ccta.jsonl'),api=self.providers['ccta'], 
                                                                                                    model=self.models['ccta'], column=cname, semantic_types=types, num_samples=self.number_of_samples_ccta, num_rows=self.number_of_rows_ccta, temperature=self.temperatures['ccta'])
                        

                                self.input_tokens_ccta += input_tokens_ccta
                                self.output_tokens_ccta += output_tokens_ccta

                                if not response:
                                    response_types = []
                                else:
                                    response_types = list(response.values())
                                    if isinstance(response_types[0], list):
                                        if response_types[0] == ['None']:
                                            response_types = []
                                        else:
                                            response_types = response_types[0]
                                    elif response_types[0] == 'None':
                                        response_types = []
                                    elif not response_types[0]:
                                        response_types = []
                                if response_types:
                                    if fname in annotations_stage_1:
                                        annotations_stage_1[fname][cname] = response_types
                                    else:
                                        annotations_stage_1[fname] = {cname:response_types}
               

                clusters_combined_difference_ctd = []
                for cluster in clusters_combined_difference:

                    cols = []
                    for fname, cname in cluster:

                        if not fname in annotations_stage_1 or not cname in annotations_stage_1[fname]:
                            cols.append((fname, cname))

                    if len(cols) > 1:
                        clusters_combined_difference_ctd.append(cols)

                print(f'Running CTD for {len(clusters_combined_difference_ctd)} clusters')

                for cluster in tqdm(clusters_combined_difference_ctd):
                    numeric_flag = False
                    non_numeric_flag = False
                    community_values = set()
                    for column in cluster:
                        df = self.dataframes[column[0]]
                        community_values.update(df[column[1]].dropna().unique())
                        if is_numeric_dtype(df[column[1]]):
                            numeric_flag = True
                        else:
                            non_numeric_flag = True
                    types = set()
                    for value in community_values:
                        if value in inverted_index:
                            types.update(inverted_index[value])
                    if types:
                        types_to_use = types
                    elif numeric_flag and non_numeric_flag:
                        types_to_use = semantic_types['numeric'] | semantic_types['non_numeric']
                    else:
                        types_to_use = semantic_types['numeric' if numeric_flag else 'non_numeric']

                    response, input_tokens, output_tokens = cluster_type_annotation(
                        self.dataset_path, cluster, log_path=os.path.join(self.respath, 'logs_ctd.jsonl'),
                        api=self.providers['ctd'], model=self.models['ctd'], num_samples=self.number_of_samples_ctd,
                        whole_cluster=True, sampling=self.sampling_type, multiple_types=not numeric_flag or non_numeric_flag,
                        semantic_types=types_to_use, inverted_index=inverted_index, temperature=self.temperatures['ctd'],
                        context=self.context, text_ctd_sampling_type=self.text_ctd_sampling_type,
                        text_ctd_sample_budget=self.text_ctd_sample_budget, ctd_sampling_seed=self.ctd_sampling_seed,
                        text_ctd_sampling_scope=self.text_ctd_sampling_scope, response_attempts=self.ctd_response_attempts,
                        dataframes=self.dataframes if self.lazy_frames else None,
                    )
                    total_input_tokens += input_tokens
                    total_output_tokens += output_tokens
                    if response is None:
                        continue
                    answer = response['answer']
                    if not isinstance(answer, list):
                        answer = [answer]

                    for t in answer:
                        if numeric_flag:
                            semantic_types['numeric'].add(t)
                        if non_numeric_flag:
                            semantic_types['non_numeric'].add(t)

                    if self.ccta_refinement and len(answer) > 1: # CCTA step only if multiple types are assigned to the community
                        for fname, cname in cluster:
                            unique_vals = pd.Series(self.dataframes[fname][cname].dropna().astype(str).unique())
                            lengths = unique_vals.str.len()
                            num_like = unique_vals.str.match(r'^\s*-?\d+(\.\d+)?\s*$').mean()
                            sorted_ulens = np.sort(lengths.unique())
                            iqr = np.percentile(lengths, 75) - np.percentile(lengths, 25)
                            has_length_gap = len(sorted_ulens) > 1 and np.any(np.diff(sorted_ulens) > max(iqr, 1))
                            column_is_homogeneous = not has_length_gap and (num_like < 0.1 or num_like > 0.9)
                            if not column_is_homogeneous:
                                continue
                            response_ccta, _, _ = closed_cta_single(os.path.join(self.dataset_path,fname), log_path=logpath_ccta_refinement, api=api_ccta_refinement, model=model_ccta_refinement,
                                                                    num_samples=self.number_of_samples_ccta, num_rows=self.number_of_rows_ccta, column=cname, semantic_types=answer,
                                                                    sampling=self.sampling_type, inverted_index=inverted_index, temperature=self.temperatures['ccta'])
                            
                            if not response_ccta:
                                response_types = []
                            else:
                                response_types = list(response_ccta.values())
                                if isinstance(response_types[0], list):
                                    if response_types[0] == ['None']:
                                        response_types = []
                                    else:
                                        response_types = response_types[0]
                                elif response_types[0] == 'None':
                                    response_types = []
                                elif not response_types[0]:
                                    response_types = []

                            if response_types: # if the model was able to assign a type
                                df = self.dataframes[fname]

                                for value in df[cname].dropna().unique():
                                    if value in inverted_index:
                                        inverted_index[value].update(response_types)
                                    else:
                                        inverted_index[value] = set(response_types)
                                if fname in annotations_stage_1:
                                    annotations_stage_1[fname][cname] = response_types
                                else:
                                    annotations_stage_1[fname] = {cname: response_types}
                    else:                
                        for fname, cname in cluster:
                            if fname in annotations_stage_1:
                                annotations_stage_1[fname][cname] = answer
                            else:
                                annotations_stage_1[fname] = {cname: answer}

                    
                        for value in community_values:
                            if value in inverted_index:
                                inverted_index[value].update(answer)
                            else:
                                inverted_index[value] = set(answer)
    

        
        if store_files:
            with open(os.path.join(self.respath, 'communities_types.pickle'), 'wb') as file:
                pickle.dump(communities_types, file)
            with open(os.path.join(self.respath, 'inverted_index.pickle'), 'wb') as file:
                pickle.dump(inverted_index, file)
            with open(os.path.join(self.respath, 'semantic_types.pickle'), 'wb') as file:
                pickle.dump(semantic_types, file)
            store_checkpoint(Path(self.respath) / 'annotations_stage_1.pickle', annotations_stage_1)
        
        self.annotations['stage_1'] = annotations_stage_1
        self.semantic_types = semantic_types
        self.inverted_index = inverted_index
        self.communities_types = communities_types
        self.total_input_tokens = total_input_tokens
        self.total_output_tokens = total_output_tokens
   

    def ccta_step(self, col_to_possible_types: dict[str, dict[str, dict[str, set[str]]]], numerical: bool, type_source: str):

        for fname, cname_types in tqdm(col_to_possible_types.items(), total=len(col_to_possible_types)):

            for cname, category_types in cname_types.items():
                if (self._is_num[fname][cname] and numerical) or (not self._is_num[fname][cname] and not numerical):

                    if fname in self.annotations['stage_2'] and cname in self.annotations['stage_2'][fname]:
                        continue
                    else:
                        possible_types = list(category_types[type_source])

                        if possible_types:

                            response, input_tokens_ccta, output_tokens_ccta = closed_cta_single(os.path.join(self.dataset_path,fname), log_path=os.path.join(self.respath, 'logs_stage_2_ccta.jsonl'),api=self.providers['ccta'], 
                                                                                                model=self.models['ccta'], column=cname, semantic_types=possible_types, num_samples=self.number_of_samples_ccta, 
                                                                                                temperature=self.temperatures['ccta'], num_rows=self.number_of_rows_ccta)

                            self.input_tokens_ccta += input_tokens_ccta
                            self.output_tokens_ccta += output_tokens_ccta

                            if not response:
                                response_types = []
                            else:
                                response_types = list(response.values())
                                if isinstance(response_types[0], list):
                                    if response_types[0] == ['None']:
                                        response_types = []
                                    else:
                                        response_types = response_types[0]
                                elif response_types[0] == 'None':
                                    response_types = []
                            if response_types:
                                if fname in self.annotations['stage_2']:
                                    if numerical:
                                        self.annotations['stage_2'][fname][cname] = response_types
                                    else:
                                        if cname in self.annotations['stage_2'][fname]:
                                            self.annotations['stage_2'][fname][cname].extend(response_types)
                                        else:
                                            self.annotations['stage_2'][fname][cname] = response_types
                                else:
                                    self.annotations['stage_2'][fname] = {cname:response_types}

    def closed_cta(self, store_files: bool = True, print_progress: bool = True):

        if os.path.exists(os.path.join(self.respath, 'annotations_stage_2.pickle')):
            with open(os.path.join(self.respath, 'annotations_stage_2.pickle'), 'rb') as file:
                annotations_stage_2 = pickle.load(file)
            self.annotations['stage_2'] = annotations_stage_2
            return

        assigned_cols = set()
        for fname, cans in self.annotations['stage_1'].items():
            for cname in cans:
                assigned_cols.add((fname, cname))


        for name_threshold, value_threshold in zip(self.thresholds['name_clusters'], self.thresholds['value_clusters']):

            if print_progress:
                print(f'Running closed CCTA for thresholds: name clusters - {name_threshold}, value clusters - {value_threshold}')

            communities_values_columns_remaining = []
            comval_to_types = dict()
            for community in self.communities_values_columns[value_threshold]:
                rem_community = set([tuple(col) for col in community]).difference(assigned_cols)
                
                if rem_community:
                    communities_values_columns_remaining.append(list(rem_community))
                    types = set()
                    for col in community:
                        fname, cname = col
                        if fname in self.annotations['stage_1'] and cname in self.annotations['stage_1'][fname]:
                            if isinstance(self.annotations['stage_1'][fname][cname], list):
                                types.update(self.annotations['stage_1'][fname][cname])
                            else:
                                types.add(self.annotations['stage_1'][fname][cname])
                    if types:
                        comval_to_types[len(communities_values_columns_remaining) - 1] = types

            communities_names_columns_remaining = []
            comnam_to_types = dict()
            for community in self.communities_names_columns[name_threshold]:
                rem_community = set([tuple(col) for col in community]).difference(assigned_cols)
                
                if rem_community:
                    communities_names_columns_remaining.append(list(rem_community))
                    types = set()
                    for col in community:
                        fname, cname = col
                        if fname in self.annotations['stage_1'] and cname in self.annotations['stage_1'][fname]:
                            if isinstance(self.annotations['stage_1'][fname][cname], list):
                                types.update(self.annotations['stage_1'][fname][cname])
                            else:
                                types.add(self.annotations['stage_1'][fname][cname])
                    if types:
                        comnam_to_types[len(communities_names_columns_remaining) - 1] = types
            
            col_to_possible_types = dict()

            for index, types in comnam_to_types.items():

                columns = communities_names_columns_remaining[index]

                for fname, cname in columns:

                    if fname not in col_to_possible_types:
                        col_to_possible_types[fname] = dict()

                    if cname not in col_to_possible_types[fname]:
                        
                        col_to_possible_types[fname][cname] = {'comnam': set(), 'comval': set(), 'inverted_index': set()}

                        df = self.dataframes[fname]

                        values = df[cname].dropna().unique()

                        for value in values:
                            if value in self.inverted_index:
                                col_to_possible_types[fname][cname]['inverted_index'].update(self.inverted_index[value])

                    col_to_possible_types[fname][cname]['comnam'].update(types)

            for index, types in comval_to_types.items():

                columns = communities_values_columns_remaining[index]

                for fname, cname in columns:

                    if fname not in col_to_possible_types:
                        col_to_possible_types[fname] = dict()

                    if cname not in col_to_possible_types[fname]:
                        
                        col_to_possible_types[fname][cname] = {'comnam': set(), 'comval': set(), 'inverted_index': set()}

                        df = self.dataframes[fname]

                        values = df[cname].dropna().unique()

                        for value in values:
                            if value in self.inverted_index:
                                col_to_possible_types[fname][cname]['inverted_index'].update(self.inverted_index[value])

                    col_to_possible_types[fname][cname]['comval'].update(types)


            self.ccta_step(col_to_possible_types, numerical=True, type_source='comnam')
            for type_source in ['comnam', 'comval', 'inverted_index']:
                self.ccta_step(col_to_possible_types, numerical=False, type_source=type_source)
            

            for fname, cans in self.annotations['stage_2'].items():
                for cname in cans:
                    assigned_cols.add((fname, cname))
              
        

        if store_files:
            store_checkpoint(Path(self.respath) / 'annotations_stage_2.pickle', self.annotations['stage_2'])

    def combine_annotations(self, store_files: bool = True):

        all_annotations = dict()

        for fname, cans in self.annotations['stage_1'].items():
            for cname, ans in cans.items():
                if fname in all_annotations:
                    all_annotations[fname][cname] = ans
                else:
                    all_annotations[fname] = {cname: ans}

        for fname, cans in self.annotations['stage_2'].items():
            for cname, ans in cans.items():
                if fname in all_annotations:
                    all_annotations[fname][cname] = ans
                else:
                    all_annotations[fname] = {cname: ans}

        if store_files:
            store_checkpoint(Path(self.respath) / 'all_annotations.pickle', all_annotations)


        self.annotations['all'] = all_annotations

    def get_token_usage(self, include_ccta: bool = False):

        if os.path.exists(os.path.join(self.respath, 'token_usage.txt')):
            with open(os.path.join(self.respath, 'token_usage.txt'), 'r') as file:
                print(file.read())
            return
        else:
            if hasattr(self, 'total_input_tokens') and hasattr(self, 'total_output_tokens'):
                print(f'Total CTD input tokens: {self.total_input_tokens}')
                print(f'Total CTD output tokens: {self.total_output_tokens}')
            else:
                print('Token usage information for CTD not available.')
            
            if include_ccta:
                print(f'Total CCTA input tokens: {self.input_tokens_ccta}')
                print(f'Total CCTA output tokens: {self.output_tokens_ccta}')
                if hasattr(self, 'total_input_tokens') and hasattr(self, 'total_output_tokens'):
                    print(f'Total input tokens (CTD + CCTA): {self.total_input_tokens + self.input_tokens_ccta}')
                    print(f'Total output tokens (CTD + CCTA): {self.total_output_tokens + self.output_tokens_ccta}')

            with open(os.path.join(self.respath, 'token_usage.txt'), 'w') as file:
                if hasattr(self, 'total_input_tokens') and hasattr(self, 'total_output_tokens'):
                    file.write(f'Total CTD input tokens: {self.total_input_tokens}\n')
                    file.write(f'Total CTD output tokens: {self.total_output_tokens}\n')
                else:
                    file.write('Token usage information for CTD not available.\n')
                
                if include_ccta:
                    file.write(f'Total CCTA input tokens: {self.input_tokens_ccta}\n')
                    file.write(f'Total CCTA output tokens: {self.output_tokens_ccta}\n')
                    if hasattr(self, 'total_input_tokens') and hasattr(self, 'total_output_tokens'):
                        file.write(f'Total input tokens (CTD + CCTA): {self.total_input_tokens + self.input_tokens_ccta}\n')
                        file.write(f'Total output tokens (CTD + CCTA): {self.total_output_tokens + self.output_tokens_ccta}\n')

    def set_token_usage(self, input_tokens: int, output_tokens: int):
        self.total_input_tokens = input_tokens
        self.total_output_tokens = output_tokens

    def get_number_of_types(self):
        if hasattr(self, 'semantic_types'):
            print(f'Number of semantic types discovered: {len(self.semantic_types["numeric"].union(self.semantic_types["non_numeric"]))}')
        else:
            print('Semantic types information not available.')

    def load_columns_descriptions(self):
        columns_descriptions = dict()
        if not self.metadata_path:
            print('Metadata path does not exist. Column descriptions not loaded. Proceeding without them.')
            self.columns_descriptions = columns_descriptions
            return
        for filename in os.listdir(self.metadata_path):
            filedir = filename[:-5]
            columns_descriptions[f'{filedir}.csv'] = dict()
            with open(os.path.join(self.metadata_path, filename), 'r') as file:
                cds = json.load(file)

            for sd in cds:
                columns_descriptions[f'{filedir}.csv'][sd['column_name']] = sd['description']

        self.columns_descriptions = columns_descriptions

    def get_coverage(self):
        total_cols = 0

        for _, df in self.dataframes.items():
            total_cols += len(df.columns)
        
        annotated_cols = 0
        for _, cans in self.annotations['all'].items():
            annotated_cols += len(cans)

        print(f'Column Coverage: {annotated_cols}/{total_cols} = {annotated_cols/total_cols:.2%}')
    
    def load_evaluation_dict(self):
        if os.path.exists(os.path.join(self.respath, 'eval_dict.pickle')):
            with open(os.path.join(self.respath, 'eval_dict.pickle'), 'rb') as file:
                self.eval_dict = pickle.load(file)
        else:
            print('Evaluation dictionary not found.')

    def evaluate(self, restart: bool = False, store_dict: bool = True) -> pd.DataFrame:
        # Load other annotations

        if self.other_annotations_paths:
            other_annotations = dict()
            for method_name, path in self.other_annotations_paths.items():
                with open(path, 'rb') as file:
                    other_annotations[method_name] = pickle.load(file)
        else:
            other_annotations = None

        #if restart is True, ignore existing eval_dict

        if not hasattr(self, 'eval_dict'):

            if os.path.exists(os.path.join(self.respath, 'eval_dict.pickle')) and not restart:
                with open(os.path.join(self.respath, 'eval_dict.pickle'), 'rb') as file:
                    self.eval_dict = pickle.load(file)
            else:
                self.eval_dict = dict()

        model = SentenceTransformer(self.models['embedding_model'])

        cos_sum_desc = {'StraTyper': 0.0}
        sum_correct = {'StraTyper': 0}
        sum_correct_non_num = {'StraTyper': 0}
        sum_correct_num = {'StraTyper': 0}
        hits = {'StraTyper': 0}
        hits_non_num = {'StraTyper': 0}
        hits_num = {'StraTyper': 0}
        count_desc = {'StraTyper': 0}
        sum_all_num = {'StraTyper': 0}
        sum_all_non_num = {'StraTyper': 0}

        if other_annotations:
            for method_name in other_annotations:
                cos_sum_desc[method_name] = 0.0
                sum_correct[method_name] = 0
                sum_correct_non_num[method_name] = 0
                sum_correct_num[method_name] = 0
                hits[method_name] = 0
                hits_non_num[method_name] = 0
                hits_num[method_name] = 0
                count_desc[method_name] = 0
                sum_all_num[method_name] = 0
                sum_all_non_num[method_name] = 0
        count_num = 0
        count_non_num = 0
        for fname, col_annotations in tqdm(self.annotations['all'].items()):
            if fname not in self.eval_dict:
                self.eval_dict[fname] = dict()

            for col, annotation_list in col_annotations.items():


                col_description = None
                if fname in self.columns_descriptions and col in self.columns_descriptions[fname]:
                    col_description = self.columns_descriptions[fname][col]
                method_types = dict()
              
                method_types['StraTyper'] = annotation_list

                if other_annotations:
                    for method_name, method_annotations in other_annotations.items():
                        if fname in method_annotations and col in method_annotations[fname]:
                            method_types[method_name] = method_annotations[fname][col]
                        else:
                            method_types[method_name] = []

                # Collect all original types and build normalized→original mapping
                all_original_types = [t for v in method_types.values() for t in v]
                norm_to_original = {}
                for t in all_original_types:
                    nt = normalize_string(t)
                    if nt not in norm_to_original:
                        norm_to_original[nt] = t  # keep the first original form
                types_to_use = list(norm_to_original.keys())

                if col in self.eval_dict[fname]:
                    eval_response = self.eval_dict[fname][col]
                else:
                    eval_response, _, _ = judge_column_type(
                        os.path.join(self.dataset_path, fname), log_path=os.path.join(self.respath, 'logs_judge.jsonl'),
                        column=col, api=self.providers['judge'], model=self.models['judge'],
                        col_description=col_description, semantic_types=types_to_use,
                        num_samples=self.number_of_samples_ctd, inverted_index=self.inverted_index,
                        temperature=self.temperatures['judge'], explanation=False,
                    )
                    if not eval_response or 'judgment' not in eval_response:
                        raise ValueError(f"Judge returned no judgment for {fname} / {col}.")
                    eval_response['judgment'] = {
                        norm_to_original.get(label, label): judgment
                        for label, judgment in eval_response['judgment'].items()
                    }
                    self.eval_dict[fname][col] = eval_response

                if self._is_num[fname][col]:
                    count_num += 1
                    totals, correct, column_hits = sum_all_num, sum_correct_num, hits_num
                else:
                    count_non_num += 1
                    totals, correct, column_hits = sum_all_non_num, sum_correct_non_num, hits_non_num

                correct_labels = {
                    normalize_string(label) for label, verdict in eval_response['judgment'].items()
                    if verdict == 'correct'
                }
                for method_name, annotations in method_types.items():
                    predicted_labels = {normalize_string(label) for label in annotations}
                    matches = len(predicted_labels & correct_labels)
                    totals[method_name] += len(annotations)
                    correct[method_name] += matches
                    sum_correct[method_name] += matches
                    if matches:
                        hits[method_name] += 1
                        column_hits[method_name] += 1

                    if col_description and annotations:
                        desc_emb = model.encode(col_description)
                        for annotation in annotations:
                            annotated_emb = model.encode(annotation)
                            cos_sim_desc = util.cos_sim(annotated_emb, desc_emb)
                            cos_sum_desc[method_name] += cos_sim_desc.item()
                            count_desc[method_name] += 1


        if store_dict and not os.path.exists(os.path.join(self.respath, 'eval_dict.pickle')):
            with open(os.path.join(self.respath, 'eval_dict.pickle'), 'wb') as file:
                pickle.dump(self.eval_dict, file)

        
        def format_ratio(numerator, denominator):
            return f'{numerator / denominator:.3f}' if denominator else None

        rows = []
        for method in hits:
            rows.append({
                'Method': method,
                'BERTScore Description Similarity': format_ratio(cos_sum_desc[method], count_desc[method]),
                'Hits': format_ratio(hits[method], count_num + count_non_num),
                'Precision': format_ratio(sum_correct[method], sum_all_num[method] + sum_all_non_num[method]),
                'Hits (NUMERICAL)': format_ratio(hits_num[method], count_num),
                'Precision (NUMERICAL)': format_ratio(sum_correct_num[method], sum_all_num[method]),
                'Hits (TEXTUAL)': format_ratio(hits_non_num[method], count_non_num),
                'Precision (TEXTUAL)': format_ratio(sum_correct_non_num[method], sum_all_non_num[method]),
            })
        return pd.DataFrame(rows)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/stratyper.yaml')
    parser.add_argument('--print', action='store_true', dest='print_progress', default=False, help='Whether to print progress information during execution.')
    parser.add_argument('--evaluate', action='store_true', dest='evaluate', help='Run LLM-Judge evaluation after completing StraTyper execution.')
    parser.add_argument('--restart-eval', action='store_true', dest='restart_eval', help='Whether to restart the evaluation process from scratch, ignoring any existing evaluation results.')
    args = parser.parse_args()
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    stratyper = Stratyper.from_config(config)
    
    if args.print_progress:
        print('Computing Metadata, Content and Seed Clusters...')

    stratyper.compute_clusters(embedding_path=config['embedding_path'], recompute=False) # recompute = True if we want to recompute embeddings

    if args.print_progress:
        print('Starting Semantic Type Discovery...')

    stratyper.column_type_discovery()

    if args.print_progress:
        print('Semantic Type Discovery Completed.')
        stratyper.get_number_of_types()
        print('Starting Closed-Set Column Type Annotation...')

    stratyper.closed_cta()

    stratyper.combine_annotations()


    if args.print_progress:
        print('Closed-Set Column Type Annotation Completed.')
        stratyper.get_token_usage(include_ccta=True)
        stratyper.get_coverage()
    
    if args.evaluate:
        if args.print_progress:
            print('Starting Evaluation with LLM-as-a-Judge...')

        stratyper.load_columns_descriptions()
        eval_df = stratyper.evaluate(restart=args.restart_eval, store_dict=True)

        if args.print_progress:
            print('Evaluation Completed.')
            print(eval_df)

        eval_df.to_csv(os.path.join(config['results_path'], 'evaluation_results.csv'), index=False)
