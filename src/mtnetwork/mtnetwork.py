from typing import Optional

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


class MolecularTwinNetwork:

    def __init__(self, n_neighbors: int = 10, neighbor_metric: str = 'euclidean', prune_edges: bool = True,
                 alpha: float = 0.85, method: str = "ppr", tolerance: float = 1e-12, max_iter: int = 100,
                 prune_sample_edges: bool = True, p: Optional[int] = None):
        self.annotations = None
        self.weights_ = None
        self.X_ = None
        self.full_estimator = None
        self.network_ = None
        self.n_neighbors = n_neighbors
        self.neighbor_metric = neighbor_metric
        self.prune_edges = prune_edges
        self.method = method
        self.estimators_ = []
        self.data_ = []
        self.alpha = alpha
        self.tolerance = tolerance
        self.max_iter = max_iter
        self.prune_sample_edges = prune_sample_edges
        self.neighborhood_p = p

    def fit(self, X, annotations: pd.DataFrame):

        self.annotations = annotations

        if self.neighbor_metric == "minkowski":

            self.full_estimator = NearestNeighbors(
                algorithm='brute',
                n_neighbors=self.n_neighbors,
                metric=self.neighbor_metric,
                p=self.neighborhood_p,
            )

        else:

            self.full_estimator = NearestNeighbors(
                algorithm='brute',
                n_neighbors=self.n_neighbors,
                metric=self.neighbor_metric,
            )

        self.full_estimator.fit(X)

        connectivity_matrix = self.full_estimator.kneighbors_graph(n_neighbors=self.n_neighbors, mode='distance')

        G = nx.Graph()
        self.X_ = X.copy()

        for i in range(connectivity_matrix.shape[0]):
            node_idx = int(X.index[i])
            node_data = annotations.loc[node_idx].to_dict()

            G.add_node(node_idx, **node_data)

        for i in range(connectivity_matrix.shape[0]):

            node_idx = int(X.index[i])
            row = connectivity_matrix.getrow(i)

            for j in range(row.indices.size):
                neighbor = int(row.indices[j])
                weight = row.data[j]
                G.add_edge(node_idx, neighbor, weight=weight)

        if self.prune_edges:

            rng = nx.Graph()
            rng.add_nodes_from(G.nodes(data=True))

            for u, v, attrs in G.edges(data=True):

                d_uv = G[u][v]["weight"]

                keep_edge = True

                common_candidates = set(
                    G.neighbors(u)
                ).intersection(G.neighbors(v))

                for w in common_candidates:

                    d_uw = G[u][w]["weight"]
                    d_vw = G[v][w]["weight"]

                    if d_uw < d_uv and d_vw < d_uv:
                        keep_edge = False
                        break

                if keep_edge:
                    rng.add_edge(u, v, weight=d_uv)

            self.network_ = rng

        else:
            self.network_ = G

    def predict(self, X, target_columns: list[str]):

        distances, knn_results = self.full_estimator.kneighbors(X, return_distance=True)

        node_ids = sorted(list(self.network_.nodes()))
        num_nodes = len(node_ids)

        Y = np.zeros((num_nodes, len(target_columns)))
        for i, node_id in enumerate(node_ids):
            for j, col in enumerate(target_columns):
                Y[i, j] = self.network_.nodes[node_id][col]

        results = np.zeros((X.shape[0], len(target_columns)))
        weights = np.zeros((X.shape[0], num_nodes))

        if self.method in ["ppr", "rng_knn", "rng_weighted_knn"]:

            for i in range(X.shape[0]):

                neighbor_distances = distances[i, :]
                neighbors = knn_results[i, :]

                query_node = "query"
                self.network_.add_node(query_node)

                added_edges = []
                for neighbor, distance in zip(neighbors, neighbor_distances):
                    self.network_.add_edge(query_node, neighbor, weight=distance)
                    added_edges.append((query_node, neighbor))

                if self.prune_sample_edges:

                    for query_neighbor in neighbors:

                        prune_edge = False
                        d_uv = self.network_[query_node][query_neighbor]["weight"]
                        query_neighbors = set(self.network_.neighbors(query_neighbor))
                        target_neighbors = set(self.network_.neighbors(query_node))

                        common_candidates = query_neighbors.intersection(target_neighbors)

                        for w in common_candidates:

                            d_uw = self.network_[query_node][w]["weight"]
                            d_vw = self.network_[query_neighbor][w]["weight"]

                            if d_uw < d_uv and d_vw < d_uv:
                                prune_edge = True
                                break

                        if prune_edge:
                            self.network_.remove_edge(query_node, query_neighbor)

                if self.method == "ppr":

                    scores = nx.pagerank(
                        self.network_,
                        alpha=self.alpha,
                        personalization={query_node: 1.0},
                        weight="weight",
                        tol=self.tolerance,
                        max_iter=self.max_iter,
                    )

                    scores.pop(query_node)
                    _scores = np.asarray(list(scores.values()))
                    w = _scores / np.sum(_scores)
                    weights[i, :] = w
                    results[i, :] = w @ Y

                elif self.method == "rng_knn":

                    query_neighbors = list(self.network_.neighbors(query_node))

                    results[i, :] = np.mean(Y[query_neighbors, :], axis=0)

                elif self.method == "rng_weighted_knn":

                    query_neighbors = list(self.network_.neighbors(query_node))
                    query_weights = np.asarray(
                        [self.network_[query_node][node]["weight"] for node in query_neighbors]
                    )
                    query_weights = 1 / query_weights
                    query_weights = query_weights / np.sum(query_weights)
                    results[i, :] = np.average(Y[query_neighbors, :], axis=0, weights=query_weights)

                for q_node, neighbor in added_edges:
                    if self.network_.has_edge(q_node, neighbor):
                        self.network_.remove_edge(q_node, neighbor)
                self.network_.remove_node(query_node)

            self.weights_ = weights

        elif self.method == "weighted_knn":

            for i in range(X.shape[0]):
                neighbors = knn_results[i, :]
                weights = 1.0 / distances[i, :]
                weights = weights / np.sum(weights)
                results[i, :] = np.average(Y[neighbors,], axis=0, weights=weights)

        elif self.method == "knn":

            for i in range(X.shape[0]):
                neighbors = knn_results[i, :]
                results[i, :] = np.mean(Y[neighbors], axis=0)

        return results

    def introspect(self, target_columns: list[str]):

        node_ids = sorted(list(self.network_.nodes()))
        num_nodes = len(node_ids)

        Y = np.zeros((num_nodes, len(target_columns)))
        for i, node_id in enumerate(node_ids):
            for j, col in enumerate(target_columns):
                Y[i, j] = self.network_.nodes[node_id][col]

        results = np.zeros((self.X_.shape[0], len(target_columns)))

        self.introspection_weights = []

        for i, node in enumerate(self.network_.nodes):
            query_node = node

            scores = nx.pagerank(
                self.network_,
                alpha=self.alpha,
                personalization={query_node: 1.0},
                weight="weight",
                tol=self.tolerance,
                max_iter=self.max_iter,
            )

            scores.pop(query_node)
            _scores = np.asarray(list(scores.values()))
            w = _scores / np.sum(_scores)
            remaining_graph_data = np.delete(
                Y, i, axis=0
            )
            self.introspection_weights.append(w)
            results[i, :] = w @ remaining_graph_data

        return results

    def explain(self, X, target_columns: list[str], n_iterations: int = 10, random_seed: int | None = 42):

        rng = np.random.default_rng(random_seed)

        base_predictions = self.predict(X, target_columns)

        reference_data = self.X_.copy()

        feature_columns = list(reference_data.columns)

        results = {
            target_col: np.zeros((X.shape[0], len(feature_columns))) for target_col in target_columns
        }

        shuffled_dfs = {}
        for col in feature_columns:
            shuffled_dfs[col] = reference_data[[col]].copy()
        num_samples = X.shape[0]

        for i in range(num_samples):

            sample_data = X.iloc[[i], :].copy()

            feature_results = {
                target_col: np.zeros((n_iterations, len(feature_columns))) for target_col in target_columns
            }

            for j, col in enumerate(feature_columns):

                sample_feature_data = sample_data.copy()

                for k in range(n_iterations):

                    sampled_value = shuffled_dfs[col].sample(n=1, random_state=rng)[col]

                    sample_feature_data[col] = sampled_value.iloc[0]

                    iteration_result = self.predict(sample_feature_data, target_columns)

                    for tcol_idx, target_col in enumerate(target_columns):
                        feature_results[target_col][k, j] = iteration_result[0, tcol_idx]

            for tcol_idx, target_col in enumerate(target_columns):
                results[target_col][i, :] = (
                        base_predictions[i, tcol_idx] - feature_results[target_col].mean(axis=0)
                )

        for target_col in target_columns:
            results[target_col] = pd.DataFrame(results[target_col], columns=feature_columns)

        return results

    def model_sample(self, sample_data, features: list[str]):

        new_index = len(self.X_)

        sample_df = pd.DataFrame([sample_data])

        distances, neighbors = self.full_estimator.kneighbors(sample_df[features], return_distance=True)

        patient_specific_graph = self.network_.copy()

        for distance, neighbor in zip(distances[0, :], neighbors[0, :]):
            patient_specific_graph.add_edge(
                new_index, int(neighbor), weight=1 / distance
            )

        return patient_specific_graph

    def neighbors(self, X, features: list[str]):

        distances, knn_results = self.full_estimator.kneighbors(X[features], return_distance=True)

        return distances, knn_results
