# Dummy partition script
import numpy as np

def dirichlet_partition_indices(labels, num_clients, alpha, random_state):
    rng = np.random.default_rng(random_state)
    n = len(labels)
    indices = np.arange(n)
    rng.shuffle(indices)
    return np.array_split(indices, num_clients)

def enforce_client_constraints_indices(client_indices, min_samples, random_state):
    return client_indices, []
