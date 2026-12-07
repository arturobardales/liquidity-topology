"""Strongly connected components and exact maximum circulation of a payment graph.

Inputs:  edge arrays x (sender index), y (receiver index) and w (value) over V nodes
Outputs: scc_edges and max_circ
Usage:   from common import network

scc_edges finds the edges inside strongly connected components (SCC).
b1 = sum over SCCs of (edges - nodes + 1).
max_circ solves one linear program per SCC for the maximum circulation, with four retry attempts.
"""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components

# --- Constants ---

# Linear program retries as (capacity scale, solver).
# Capacities are divided by the scale to keep the solver well conditioned.
LP_ATTEMPTS = ((1e3, "highs"), (1e6, "highs"), (1e3, "highs-ipm"), (1e4, "highs"))


# --- Strongly connected components ---

def scc_edges(x, y, V, keep):
    """Return (edge indices into keep inside SCCs, SCC labels, b1) of the subgraph keep."""
    # Subgraph of the kept edges.
    xs = x[keep]
    ys = y[keep]
    if len(xs) == 0:
        return np.zeros(0, np.int64), None, 0
    adjacency = sp.coo_matrix((np.ones(len(xs)), (xs, ys)), shape=(V, V)).tocsr()

    # An edge is inside an SCC when both ends have the same component label.
    _, labels = connected_components(adjacency, directed=True, connection="strong")
    inside    = np.flatnonzero(labels[xs] == labels[ys])
    if len(inside) == 0:
        return inside, labels, 0

    # b1 = edges - nodes + number of components, over the nodes touched by inside edges.
    components = labels[xs[inside]]
    nodes      = np.unique(np.concatenate([xs[inside], ys[inside]]))
    b1         = int(len(inside) - len(nodes) + len(np.unique(components)))
    return inside, labels, b1


# --- Maximum circulation ---

def max_circ(x, y, w, e_idx, lab):
    """Return (total, per-edge flow, failed edge count) of the maximum circulation on e_idx.

    All edges in e_idx lie inside SCCs with labels lab.
    The total is NaN if any component's linear program fails every attempt.
    """
    flow   = np.zeros(len(e_idx))
    failed = 0
    if len(e_idx) == 0:
        return 0.0, flow, 0
    # Group the edges by component, in a stable order.
    component        = lab[x[e_idx]]
    order            = np.argsort(component, kind="stable")
    sorted_component = component[order]
    starts           = np.flatnonzero(np.r_[True, sorted_component[1:] != sorted_component[:-1]])
    ends             = np.r_[starts[1:], len(order)]

    # One linear program per component of two or more edges.
    for first, last in zip(starts, ends):
        local = order[first:last]
        edges = e_idx[local]
        m     = len(edges)
        if m < 2:
            continue
        # Node-edge incidence matrix: +1 at the sender, -1 at the receiver.
        nodes, node_index = np.unique(np.concatenate([x[edges], y[edges]]), return_inverse=True)
        n                 = len(nodes)
        rows              = np.r_[node_index[:m], node_index[m:]]
        cols              = np.r_[np.arange(m), np.arange(m)]
        incidence = sp.coo_matrix((np.r_[np.ones(m), -np.ones(m)], (rows, cols)), shape=(n, m)).tocsr()

        # Maximise the flow subject to conservation and flow <= value.
        # Retry with other scales and solvers.
        solved = False

        for scale, method in LP_ATTEMPTS:
            bounds = np.c_[np.zeros(m), w[edges] / scale]
            result = linprog(-np.ones(m), A_eq=incidence, b_eq=np.zeros(n), bounds=bounds, method=method)

            if result.status == 0:
                flow[local] = np.clip(result.x * scale, 0, w[edges])
                solved      = True
                break

        if not solved:
            failed += m
            flow[local] = np.nan

    # The total is NaN if any component failed every attempt.
    total = np.nan if failed else float(np.nansum(flow))
    return total, flow, failed
