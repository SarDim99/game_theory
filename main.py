import numpy as np
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CORE SOLVER
# ============================================================

def solve_wardrop(edges, paths, r, latency_fns):
    
    n_paths = len(paths)
    
    def beckmann(path_flows):
        # compute edge flows
        edge_flows = {}
        for e in edges:
            edge_flows[e] = 0.0
        for i, p in enumerate(paths):
            for e in p:
                edge_flows[e] += path_flows[i]
        # potential
        total = 0.0
        for e in edges:
            fe = edge_flows[e]
            if fe > 1e-12:
                # numerical integration via quadrature
                xs = np.linspace(0, fe, 200)
                ys = np.array([latency_fns[e](x) for x in xs])
                total += np.trapezoid(ys, xs)
        return total
    
    # constraints: sum of path flows = r
    constraints = [{'type': 'eq', 'fun': lambda f: np.sum(f) - r}]
    bounds = [(0, None)] * n_paths
    
    # initial guess: uniform
    x0 = np.ones(n_paths) * r / n_paths
    
    res = minimize(beckmann, x0, method='SLSQP', bounds=bounds, constraints=constraints, options={'ftol': 1e-14, 'maxiter': 1000})
    
    path_flows = res.x
    
    # compute edge flows
    edge_flows = {}
    for e in edges:
        edge_flows[e] = 0.0
    for i, p in enumerate(paths):
        for e in p:
            edge_flows[e] += path_flows[i]
    
    # total cost
    cost = sum(latency_fns[e](edge_flows[e]) * edge_flows[e] for e in edges)
    
    # equilibrium latency
    path_latencies = []
    for i, p in enumerate(paths):
        lat = sum(latency_fns[e](edge_flows[e]) for e in p)
        path_latencies.append(lat)
    
    used = [i for i in range(n_paths) if path_flows[i] > 1e-8]
    eq_latency = np.mean([path_latencies[i] for i in used]) if used else 0
    
    return path_flows, edge_flows, cost, eq_latency


def solve_social_optimum(edges, paths, r, latency_fns):
    
    n_paths = len(paths)
    
    def total_cost(path_flows):
        edge_flows = {}
        for e in edges:
            edge_flows[e] = 0.0
        for i, p in enumerate(paths):
            for e in p:
                edge_flows[e] += path_flows[i]
        return sum(latency_fns[e](edge_flows[e]) * edge_flows[e] for e in edges)
    
    constraints = [{'type': 'eq', 'fun': lambda f: np.sum(f) - r}]
    bounds = [(0, None)] * n_paths
    x0 = np.ones(n_paths) * r / n_paths
    
    res = minimize(total_cost, x0, method='SLSQP', bounds=bounds, constraints=constraints, options={'ftol': 1e-14, 'maxiter': 1000})
    
    path_flows = res.x
    edge_flows = {}
    for e in edges:
        edge_flows[e] = 0.0
    for i, p in enumerate(paths):
        for e in p:
            edge_flows[e] += path_flows[i]
    
    cost = sum(latency_fns[e](edge_flows[e]) * edge_flows[e] for e in edges)
    return path_flows, edge_flows, cost


# ============================================================
# EXPERIMENT 1: Pigou's Network
# ============================================================

def experiment_pigou():
    print("=" * 60)
    print("EXPERIMENT 1: Pigou's Network")
    print("=" * 60)
    
    edges = [0, 1]
    paths = [[0], [1]]  # path 0 uses edge 0, path 1 uses edge 1
    r = 1.0
    latency_fns = {0: lambda x: 1.0, 1: lambda x: x}
    
    pf_nash, ef_nash, cost_nash, eq_lat = solve_wardrop(edges, paths, r, latency_fns)
    pf_opt, ef_opt, cost_opt = solve_social_optimum(edges, paths, r, latency_fns)
    poa = cost_nash / cost_opt
    
    print(f"Nash flow: edge 0 = {ef_nash[0]:.4f}, edge 1 = {ef_nash[1]:.4f}")
    print(f"Nash cost: {cost_nash:.4f}")
    print(f"Opt flow: edge 0 = {ef_opt[0]:.4f}, edge 1 = {ef_opt[1]:.4f}")
    print(f"Opt cost: {cost_opt:.4f}")
    print(f"PoA: {poa:.4f}")
    print(f"Expected: 1.3333")
    print()
    
    return {'nash_flows': [ef_nash[0], ef_nash[1]], 
            'opt_flows': [ef_opt[0], ef_opt[1]],
            'nash_cost': cost_nash, 'opt_cost': cost_opt, 'poa': poa}


# ============================================================
# EXPERIMENT 2: Braess's Network
# ============================================================

def experiment_braess():
    print("=" * 60)
    print("EXPERIMENT 2: Braess's Network")
    print("=" * 60)
    
    
    edges_no = [0, 1, 2, 3]
    paths_no = [[0, 1], [2, 3]]
    r = 1.0
    lat_no = {0: lambda x: x, 1: lambda x: 1.0, 2: lambda x: 1.0, 3: lambda x: x}
    
    pf_nash_no, ef_nash_no, cost_nash_no, _ = solve_wardrop(edges_no, paths_no, r, lat_no)
    _, _, cost_opt_no = solve_social_optimum(edges_no, paths_no, r, lat_no)
    
    print("WITHOUT v->w edge:")
    print(f"  Nash: s->v->t = {pf_nash_no[0]:.4f}, s->w->t = {pf_nash_no[1]:.4f}")
    print(f"  Nash cost = {cost_nash_no:.4f}, Opt cost = {cost_opt_no:.4f}")
    print(f"  PoA = {cost_nash_no/cost_opt_no:.4f}")
    
    edges_yes = [0, 1, 2, 3, 4]
    paths_yes = [[0, 1], [2, 3], [0, 4, 3]]
    lat_yes = {0: lambda x: x, 1: lambda x: 1.0, 2: lambda x: 1.0, 3: lambda x: x, 4: lambda x: 0.0}
    
    pf_nash_yes, ef_nash_yes, cost_nash_yes, _ = solve_wardrop(edges_yes, paths_yes, r, lat_yes)
    _, _, cost_opt_yes = solve_social_optimum(edges_yes, paths_yes, r, lat_yes)
    
    print("\nWITH v->w edge (latency 0):")
    print(f"  Nash: s->v->t = {pf_nash_yes[0]:.4f}, s->w->t = {pf_nash_yes[1]:.4f}, s->v->w->t = {pf_nash_yes[2]:.4f}")
    print(f"  Nash cost = {cost_nash_yes:.4f}, Opt cost = {cost_opt_yes:.4f}")
    print(f"  PoA = {cost_nash_yes/cost_opt_yes:.4f}")
    print(f"  Adding the edge INCREASED Nash cost from {cost_nash_no:.4f} to {cost_nash_yes:.4f}")
    print()
    
    return {
        'without': {'nash_cost': cost_nash_no, 'opt_cost': cost_opt_no, 
                     'poa': cost_nash_no/cost_opt_no},
        'with': {'nash_cost': cost_nash_yes, 'opt_cost': cost_opt_yes,
                 'poa': cost_nash_yes/cost_opt_yes}
    }


# ============================================================
# EXPERIMENT 3: Random networks, verify PoA <= 4/3
# ============================================================

def experiment_random_linear(n_instances=500):
    print("=" * 60)
    print("EXPERIMENT 3: PoA on random networks with linear latencies")
    print("=" * 60)
    
    np.random.seed(42)
    poas = []
    
    for trial in range(n_instances):
        # Random parallel-path network: 2 to 5 paths, each 1 to 3 edges
        n_paths_count = np.random.randint(2, 6)
        
        edge_idx = 0
        edges = []
        paths = []
        latency_fns = {}
        
        for p in range(n_paths_count):
            n_edges_in_path = np.random.randint(1, 4)
            path = []
            for _ in range(n_edges_in_path):
                a = np.random.uniform(0.1, 5.0)
                b = np.random.uniform(0.0, 3.0)
                edges.append(edge_idx)
                latency_fns[edge_idx] = (lambda x, a=a, b=b: a * x + b)
                path.append(edge_idx)
                edge_idx += 1
            paths.append(path)
        
        r = np.random.uniform(0.5, 5.0)
        
        try:
            _, _, cost_nash, _ = solve_wardrop(edges, paths, r, latency_fns)
            _, _, cost_opt = solve_social_optimum(edges, paths, r, latency_fns)
            
            if cost_opt > 1e-10:
                poa = cost_nash / cost_opt
                poas.append(poa)
        except:
            continue
    
    poas = np.array(poas)
    print(f"Instances computed: {len(poas)}")
    print(f"Max PoA observed: {poas.max():.6f}")
    print(f"Mean PoA: {poas.mean():.4f}")
    print(f"Min PoA: {poas.min():.6f}")
    print(f"All <= 4/3? {np.all(poas <= 4/3 + 1e-6)}")
    print()
    
    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    ax.hist(poas, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
    ax.axvline(x=4/3, color='red', linestyle='--', linewidth=2, label='4/3 bound')
    ax.set_xlabel('Price of Anarchy', fontsize=12)
    ax.set_ylabel('Number of instances', fontsize=12)
    ax.set_title(f'PoA distribution over {len(poas)} random linear-latency networks', fontsize=13)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig('fig_random_poa.png', dpi=150)
    plt.close()
    
    return {'n': len(poas), 'max': float(poas.max()), 'mean': float(poas.mean()), 'all_below_bound': bool(np.all(poas <= 4/3 + 1e-6)), 'poas': poas.tolist()}


# ============================================================
# EXPERIMENT 4: PoA vs traffic rate on Pigou and Braess
# ============================================================

def experiment_poa_vs_rate():
    print("=" * 60)
    print("EXPERIMENT 4: PoA as a function of traffic rate")
    print("=" * 60)
    
    rates = np.linspace(0.1, 5.0, 50)
    
    # Pigou
    poa_pigou = []
    for r in rates:
        edges = [0, 1]
        paths = [[0], [1]]
        lat = {0: lambda x: 1.0, 1: lambda x: x}
        _, _, cn, _ = solve_wardrop(edges, paths, r, lat)
        _, _, co = solve_social_optimum(edges, paths, r, lat)
        poa_pigou.append(cn / co if co > 1e-12 else 1.0)
    
    # Braess
    poa_braess = []
    for r in rates:
        edges = [0, 1, 2, 3, 4]
        paths = [[0, 1], [2, 3], [0, 4, 3]]
        lat = {0: lambda x: x, 1: lambda x: 1.0, 2: lambda x: 1.0,
               3: lambda x: x, 4: lambda x: 0.0}
        _, _, cn, _ = solve_wardrop(edges, paths, r, lat)
        _, _, co = solve_social_optimum(edges, paths, r, lat)
        poa_braess.append(cn / co if co > 1e-12 else 1.0)
    
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    ax.plot(rates, poa_pigou, 'b-o', markersize=3, label="Pigou's network")
    ax.plot(rates, poa_braess, 'r-s', markersize=3, label="Braess's network")
    ax.axhline(y=4/3, color='gray', linestyle='--', linewidth=1, label='4/3 bound')
    ax.set_xlabel('Traffic rate $r$', fontsize=12)
    ax.set_ylabel('Price of Anarchy', fontsize=12)
    ax.set_title('PoA as a function of traffic rate', fontsize=13)
    ax.legend(fontsize=11)
    ax.set_ylim(0.95, 1.45)
    plt.tight_layout()
    plt.savefig('fig_poa_vs_rate.png', dpi=150)
    plt.close()
    
    print(f"Pigou max PoA:  {max(poa_pigou):.4f} at r={rates[np.argmax(poa_pigou)]:.2f}")
    print(f"Braess max PoA: {max(poa_braess):.4f} at r={rates[np.argmax(poa_braess)]:.2f}")
    print()
    
    return {'rates': rates.tolist(), 'pigou': poa_pigou, 'braess': poa_braess}


# ============================================================
# EXPERIMENT 5: Polynomial latencies — PoA vs degree
# ============================================================

def experiment_polynomial():
    print("=" * 60)
    print("EXPERIMENT 5: PoA with polynomial latencies ell(x) = x^d")
    print("=" * 60)
    
    degrees = list(range(1, 11))
    poa_theory = []
    poa_empirical = []
    
    for d in degrees:
        edges = [0, 1]
        paths = [[0], [1]]
        r = 1.0
        lat = {0: lambda x: 1.0, 1: (lambda x, d=d: x**d)}
        
        _, _, cn, _ = solve_wardrop(edges, paths, r, lat)
        _, _, co = solve_social_optimum(edges, paths, r, lat)
        
        poa_emp = cn / co
        poa_theo = 1.0 / (1.0 - d * (d + 1)**(-(d + 1)/d))
        
        poa_empirical.append(poa_emp)
        poa_theory.append(poa_theo)
        
        print(f"  d={d:2d}:  PoA_empirical = {poa_emp:.4f},  PoA_theory = {poa_theo:.4f}")
    
    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    ax.plot(degrees, poa_empirical, 'bo-', markersize=6, label='Empirical (Pigou)')
    ax.plot(degrees, poa_theory, 'r--^', markersize=6, label='Theoretical worst case')
    ax.set_xlabel('Polynomial degree $d$', fontsize=12)
    ax.set_ylabel('Price of Anarchy', fontsize=12)
    ax.set_title('PoA for latency functions $\\ell(x) = x^d$', fontsize=13)
    ax.legend(fontsize=11)
    ax.set_xticks(degrees)
    plt.tight_layout()
    plt.savefig('fig_polynomial_poa.png', dpi=150)
    plt.close()
    print()
    
    return {'degrees': degrees, 'empirical': poa_empirical, 'theory': poa_theory}


# ============================================================
# RUN ALL
# ============================================================

if __name__ == '__main__':
    results = {}
    results['pigou'] = experiment_pigou()
    results['braess'] = experiment_braess()
    results['random'] = experiment_random_linear()
    results['rate'] = experiment_poa_vs_rate()
    results['polynomial'] = experiment_polynomial()
    
    with open('results.json', 'w') as f: json.dump(results, f, indent=2, default=str)
    
    print("All experiments complete. Figures saved.")