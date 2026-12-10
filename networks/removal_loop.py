import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import pickle
import numpy as np
import pandas as pd
import networkx as nx

#assignmnet functions

def bpr_time(t0, f, cap):
    return t0 * (1 + 0.15 * (f / cap) ** 4)

def load_all_or_nothing(D, OD, access_nodes, time="time"):
    
    flow = {e: 0.0 for e in D.edges} #no vehicles on any road (edge) {(u1, v1): 0.0, (u2, v2): 0.0, ...}
    
    unmet = 0.0 #nodes that cannot reach each other
    
    for i, (o_nodes, o_weight) in enumerate(access_nodes):

        for o_n, o_w in zip(o_nodes, o_weight):
            
            paths = nx.single_source_dijkstra_path(D, o_n, weight=time) #fastest path from o to every node, based on time
        
            for j, (d_nodes, d_weight) in enumerate(access_nodes):
                if i != j and OD[i, j] != 0: #about 1m trips are within tract, these are not included in the assignment. 
                    
                    for d_n, d_w in zip(d_nodes, d_weight):
                        traffic_amount = OD[i, j] * o_w * d_w
                        
                        if o_n != d_n:
                            if d_n in paths: #if d can be reached from o
                                path = paths[d_n]
            
                                for e in zip(path[:-1], path[1:]): #orderless combination of nodes in shortest path
                                    flow[e] += traffic_amount
                            else:
                                unmet += traffic_amount
    return flow, unmet

def update_times(D, x):
    
    for (u, v), f in x.items(): #f: flow attempting to use link u-v
        e_attr = D[u][v]
        # e["time"] = e["t0"] * (1 + 0.15 * (f / e["capacity"]) ** 4)
        e_attr["time"] = bpr_time(e_attr["t0"], f, e_attr["capacity"])
        
def line_search(D, x, y, tol=1e-4):
    
    edges = [e for e in x if y[e] != x[e]]
    
    flow_x  = np.array([x[e] for e in edges])
    flow_diff = np.array([y[e] - x[e] for e in edges])
    t0  = np.array([D.edges[e]["t0"] for e in edges])
    cap = np.array([D.edges[e]["capacity"] for e in edges])

    def slope(lam):
        trial_f = flow_x + lam * flow_diff #trail flow
        return float(np.sum(flow_diff * bpr_time(t0, trial_f, cap))) #BPR cost function

    if slope(1.0) <= 0: #slope(1) means evryone switched to new flow
        return 1.0
        
    lo, hi = 0.0, 1.0
    
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if slope(mid) > 0: 
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2

def relative_gap(D, x, y):
    tstt = sum(x[e] * D[e[0]][e[1]]["time"] for e in x)   # cost of the current flows
    sptt = sum(y[e] * D[e[0]][e[1]]["time"] for e in x)   # cost if everyone took their shortest path
    return (tstt - sptt) / tstt

def frank_wolfe(D, OD, access, max_iters=50, gap_tol=0.01):

    for u, v, e in D.edges(data=True):
        e["time"] = e["t0"]
        
    x, unmet = load_all_or_nothing(D, OD, access) #iteration 1
    
    for n in range(2, max_iters + 1):
        update_times(D, x) # times at current x
        y, unmet = load_all_or_nothing(D, OD, access) #AON under those times
        gap = relative_gap(D, x, y)
        
        print(f"iter {n}: gap {gap:.4f}, unmet {unmet:.0f}")
        
        if gap < gap_tol:
            break
            
        lam = line_search(D, x, y)
        print(f"   lam {lam:.3f}")
        
        x = {e: x[e] + lam * (y[e] - x[e]) for e in x}
        
    update_times(D, x)
    return x, unmet #final state

def count_reachable_od(D_graph, access, OD):

    reachable = 0

    for i, (o_nodes, o_w) in enumerate(access):

        o_reach = set()

        for o in o_nodes:
            o_reach.update(nx.single_source_dijkstra_path_length(D_graph, o, weight="time").keys())
        
        for j, (d_nodes, d_w) in enumerate(access):
            if i != j and OD[i, j] != 0:
                if any(d in o_reach for d in d_nodes):
                    reachable += 1
    return reachable

def evaluate_removal(args):
    u_cand, v_cand, D, OD, access, baseline_tstt, baseline_reach, undirected_flow = args

    t_start = time.time()
    D_removed = D.copy()
    for a, b in [(u_cand, v_cand), (v_cand, u_cand)]:
        if D_removed.has_edge(a, b):
            D_removed.remove_edge(a, b)

    for a, b, e in D_removed.edges(data=True):
        e["time"] = e["t0"]

    try:
        x_new, unmet_new = frank_wolfe(D_removed, OD, access, max_iters=15, gap_tol=0.05)
        tstt_new = sum(x_new[e] * D_removed[e[0]][e[1]]["time"] for e in x_new)
        delta_tstt = tstt_new - baseline_tstt
        reach_new = count_reachable_od(D_removed, access, OD)
        newly_unreachable = baseline_reach - reach_new
    except Exception as err:
        return {"edge": (u_cand, v_cand), "error": str(err)}

    d = D.get_edge_data(u_cand, v_cand) or D.get_edge_data(v_cand, u_cand)
    hw = d.get("highway")
    hw = hw[0] if isinstance(hw, list) else hw

    return {
        "edge": (u_cand, v_cand),
        "name": d.get("name"),
        "highway": hw,
        "flow_baseline": undirected_flow.get((u_cand, v_cand), 0),
        "delta_tstt": delta_tstt,
        "delta_unmet": unmet_new,
        "newly_unreachable": newly_unreachable,
        "seconds": time.time() - t_start,
    }


if __name__ == "__main__":
    task_id = int(os.environ["SLURM_ARRAY_TASK_ID"])
    n_tasks = int(os.environ["SLURM_ARRAY_TASK_COUNT"])

    with open("baseline_state.pkl", "rb") as f:
        state = pickle.load(f)

    my_candidates = state["candidates"][task_id::n_tasks]
    print(f"task {task_id}: {len(my_candidates)} candidates", flush=True)

    results = []
    for i, (u, v) in enumerate(my_candidates):
        res = evaluate_removal((u, v, state["D"], state["OD"], state["access"],
                                state["baseline_tstt"], state["baseline_reach"],
                                state["undirected"]))
        results.append(res)
        print(f"task {task_id}, {i+1}/{len(my_candidates)}: "
              f"{res.get('name')} ΔTSTT={res.get('delta_tstt')}", flush=True)

    pd.DataFrame(results).to_csv(f"impacts_task_{task_id}.csv", index=False)
