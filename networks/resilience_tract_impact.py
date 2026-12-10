import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import sys
import pickle
import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra



def build_sparse(D_graph, node_idx, N, weight="t0"): #building the adjacency matrix
   rows, cols, data = [], [], []
   for u, v, d in D_graph.edges(data=True):
      rows.append(node_idx[u])
      cols.append(node_idx[v])
      data.append(d[weight])
   
   return csr_matrix((data, (rows, cols)), shape=(N, N))


def global_efficiency(W, N, sources):
   """Average 1/d(i,j) over all node pairs. Disconnected pairs contribute 0."""

   dists = dijkstra(W, directed=True, indices=sources)

   inv = np.zeros_like(dists)
   mask = (dists > 0) & np.isfinite(dists) #ignore divisions by 0 and inf
   inv[mask] = 1.0 / dists[mask]

   return inv.sum() / (len(sources) * (N - 1))



def flow_ordering(x):
    pairs = {}
    for (u, v), f in x.items():
        key = tuple(sorted((u, v)))
        pairs[key] = pairs.get(key, 0.0) + f
    return sorted(pairs.keys(), key=lambda p: -pairs[p])


def bc_ordering(bc):
    pairs = {}
    for (u, v), b in bc.items():
        key = tuple(sorted((u, v)))
        pairs[key] = max(pairs.get(key, 0.0), b)
    return sorted(pairs.keys(), key=lambda p: -pairs[p])


def random_ordering(D, seed):
    rng = np.random.default_rng(seed)
    pairs = list({tuple(sorted((u, v))) for u, v in D.edges()})
    rng.shuffle(pairs)
    return pairs

def ref_matches(ref_str, ref_keywords): #helper for spatial_ordering
    return any(k in ref_str for k in ref_keywords)

def matches(d, name_keywords, ref_keywords): #helper for spatial_ordering
   name = d.get("name")
   ref = d.get("ref")

   # flatten to strings
   name_str = " ".join(name) if isinstance(name, list) else (name or "")
   ref_str  = " ".join(ref)  if isinstance(ref, list)  else (ref  or "")

   # only consider as a "crossing" if it's actually tagged as a bridge
   is_bridge = d.get("bridge") not in (None, "no")

   if not is_bridge:
      return False
   
   name_lower = name_str.lower()

   if any(c.lower() in name_lower for c in name_keywords):
      return True
   if ref_str in ref_keywords:
      return True
   if ref_matches(ref_str, ref_keywords):
    return True
   
   return False


def spatial_ordering(D):
   # name matches: for bridges OSM labels by name
   name_keywords = {"Ballard Bridge", "Fremont Bridge", "Aurora Bridge",
                  "University Bridge", "Montlake Bridge",
                  "Ship Canal Bridge", "West Seattle Bridge",
                  "1st Avenue South Bridge", "South Park Bridge"}
   # ref matches: for freeway bridge segments labelled only by route
   ref_keywords = {"I 5", "I 90", "SR 520", "SR 99", "SR 519"}


   bridge_pairs, other_pairs = set(), set()
   for u, v, d in D.edges(data=True):
      key = tuple(sorted((u, v)))
      if matches(d, name_keywords, ref_keywords):
         bridge_pairs.add(key)
      else:
         other_pairs.add(key)

   rng = np.random.default_rng(0)      
   rest = list(other_pairs)
   rng.shuffle(rest)
   return list(bridge_pairs) + rest


def resilience_curve(D, ordering, node_idx, N, sources,
                     n_points=50, max_fraction=0.10):
    
   D_damaged = D.copy()
   total_pairs = len({tuple(sorted((u, v))) for u, v in D.edges()})
   edges_to_remove = int(total_pairs * max_fraction)
   batch_size = max(1, edges_to_remove // n_points)

   W = build_sparse(D_damaged, node_idx, N)
   baseline_eff = global_efficiency(W, N, sources)

   fractions = [0.0]
   efficiencies = [1.0]

   removed = 0

   for step in range(n_points):

      batch = ordering[removed : removed + batch_size]

      for u, v in batch:

         if D_damaged.has_edge(u, v):
               D_damaged.remove_edge(u, v)

         if D_damaged.has_edge(v, u):
               D_damaged.remove_edge(v, u)

      removed += batch_size

      W = build_sparse(D_damaged, node_idx, N) #rebuilding the matrix after batch of edges was removed

      eff = global_efficiency(W, N, sources) #dijkistra
      fractions.append(removed / total_pairs)
      efficiencies.append(eff / baseline_eff)
      print(f"  step {step+1}/{n_points}: eff={eff/baseline_eff:.3f}", flush=True)

   return fractions, efficiencies

def tract_impact_curve(D, ordering, zone_nodes, node_idx, N,
                       n_points=30, max_fraction=0.30):


   D_damaged = D.copy()
   total_pairs = len({tuple(sorted((u, v))) for u, v in D.edges()})
   edges_to_remove = int(total_pairs * max_fraction)
   batch_size = max(1, edges_to_remove // n_points)

   # tract access node indices in the sparse matrix
   tract_indices = np.array([node_idx[n] for n in zone_nodes])

   # baseline: average travel time from each tract to all other tracts
   W = build_sparse(D_damaged, node_idx, N)
   baseline_dists = dijkstra(W, directed=True, indices=tract_indices)

   # take only the columns that are other tract nodes
   tract_to_tract = baseline_dists[:, tract_indices]
   np.fill_diagonal(tract_to_tract, np.nan)  # self-pairs don't count
   baseline_avg = np.nanmean(np.where(np.isfinite(tract_to_tract),
                                       tract_to_tract, np.nan), axis=1)

   records = []  # list of (fraction, tract_idx, avg_time, ratio_to_baseline)
   for step in range(n_points + 1):
      
      W = build_sparse(D_damaged, node_idx, N)
      dists = dijkstra(W, directed=True, indices=tract_indices)
      tract_to_tract = dists[:, tract_indices]
      np.fill_diagonal(tract_to_tract, np.nan)

      # share of destinations unreachable (treat as a cap: 5× baseline)
      reachable = np.isfinite(tract_to_tract)
      capped = np.where(reachable, tract_to_tract,
                        np.nan)  # will handle with nanmean
      avg = np.nanmean(capped, axis=1)
      unreach_share = 1 - reachable.sum(axis=1) / (len(tract_indices) - 1)

      actual_frac = (step * batch_size) / total_pairs

      for i in range(len(tract_indices)):
         records.append({
               "fraction": actual_frac,
               "tract_idx": i,
               "avg_time": avg[i],
               "ratio": avg[i] / baseline_avg[i] if baseline_avg[i] > 0 else np.nan,
               "unreachable_share": unreach_share[i],
         })

      # remove next batch (but not on the last iteration)
      if step < n_points:
         batch = ordering[step * batch_size : (step + 1) * batch_size]
         for u, v in batch:
               if D_damaged.has_edge(u, v):
                  D_damaged.remove_edge(u, v)
               if D_damaged.has_edge(v, u):
                  D_damaged.remove_edge(v, u)

      print(f"  step {step}/{n_points}: avg ratio = {np.nanmean([r['ratio'] for r in records if r['fraction']==actual_frac]):.2f}", flush=True)

   return pd.DataFrame(records)



if __name__ == "__main__":
   task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
   mode = os.environ.get("MODE", "resilience")   # NEW: default to resilience if unset

   with open("baseline_state_resilience.pkl", "rb") as f:
      state = pickle.load(f)

   D = state["D"]
   x = state["x"]
   bc = state["bc"]
   access = state["access"]

   node_list = list(D.nodes())
   node_idx = {n: i for i, n in enumerate(node_list)}
   N = len(node_list)

   # pick the ordering (same for either mode)
   if task_id == 0:
      name = "flow"
      ordering = flow_ordering(x)
   elif task_id == 1:
      name = "betweenness"
      ordering = bc_ordering(bc)
   elif task_id == 2:
      name = "spatial"
      ordering = spatial_ordering(D)
   else:
      seed = task_id - 3
      name = f"random_{seed:02d}"
      ordering = random_ordering(D, seed)

   print(f"task {task_id}: {mode} / {name}", flush=True)

   if mode == "resilience":
      # sample 500 source nodes for efficiency estimation; same sample every run
      rng = np.random.default_rng(42)
      sources = rng.choice(N, size=500, replace=False)

      fractions, efficiencies = resilience_curve(
         D, ordering, node_idx, N, sources,
         n_points=50, max_fraction=0.10,
      )
      df = pd.DataFrame({"fraction": fractions, "efficiency": efficiencies})
      df["ordering"] = name
      df.to_csv(f"resilience_{name}.csv", index=False)

   elif mode == "tract":
      # one representative access node per tract
      zone_nodes = [access[i][0][0] for i in range(len(access))]

      df = tract_impact_curve(
         D, ordering, zone_nodes, node_idx, N,
         n_points=30, max_fraction=0.30,
      )
      df["ordering"] = name
      df.to_csv(f"tract_impact_{name}.csv", index=False)

   else:
      raise ValueError(f"Unknown MODE: {mode!r}. Set MODE=resilience or MODE=tract")
