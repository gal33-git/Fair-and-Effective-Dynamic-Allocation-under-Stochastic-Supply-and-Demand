'''
# --- BER2 (E2) ---
demand_distributions_Ber2 = {
    1: [(4, 0.33), (9, 0.33), (21, 0.33)],
    2: [(4, 0.25), (58, 0.25), (72, 0.25), (91, 0.25)],
    3: [(5, 0.25), (11, 0.50), (12, 0.25)],
    4: [(5, 0.33), (10, 0.33), (20, 0.33)],
    5: [(8, 0.33), (10, 0.33), (20, 0.33)],
    6: [(4, 0.33), (10, 0.33), (19, 0.33)],
    7: [(5, 1.00)],
    8: [(9, 1.00)],
    9: [(31, 0.25), (36, 0.25), (41, 0.25), (42, 0.25)],
    10: [(5, 0.25), (9, 0.25), (12, 0.25), (16, 0.25)],
    11: [(2, 0.25), (4, 0.25), (21, 0.25), (26, 0.25)]
}
supply_distributions_Ber2 = {
    1: [(2, 0.14), (1, 0.14), (4, 0.14), (0, 0.58)],
    2: [(5, 0.25), (0, 0.75)],
    3: [(1, 0.25), (0, 0.75)],
    4: [(1, 0.20), (0, 0.80)],
    5: [(4, 0.25), (0, 0.75)],
    6: [(4, 0.40), (8, 0.20), (0, 0.40)],
    7: [(1, 0.33), (0, 0.67)],
    8: [(3, 0.20), (4, 0.20), (0, 0.60)],
    9: [(28, 0.20), (7, 0.20), (5, 0.20), (4, 0.20), (0, 0.20)],
    10: [(6, 0.25), (11, 0.25), (12, 0.25), (0, 0.25)]
}



# --- BER3 (E6) ---
demand_distributions_Ber3 = {
    1: [(18, 0.25), (19, 0.25), (20, 0.25), (54, 0.25)],
    2: [(6, 0.25), (16, 0.25), (22, 0.25), (33, 0.25)],
    3: [(18, 0.50), (19, 0.50)],
    4: [(10, 0.50), (20, 0.50)],
    5: [(8, 0.25), (10, 0.50), (13, 0.25)],
    6: [(7, 0.33), (10, 0.33), (12, 0.33)],
    7: [(5, 0.67), (7, 0.33)],
    8: [(5, 0.33), (7, 0.67)],
    9: [(5, 0.50), (7, 0.50)],
    10: [(5, 0.33), (7, 0.67)],
    11: [(3, 0.33), (4, 0.33), (6, 0.33)]
}
supply_distributions_Ber3 = {
    1: [(2, 0.33), (1, 0.33), (0, 0.34)],
    2: [(10, 0.50), (0, 0.50)],
    3: [(11, 0.50), (0, 0.50)],
    4: [(1, 0.50), (4, 0.50)],
    5: [(3, 0.50), (5, 0.50)],
    6: [(10, 0.50), (4, 0.50)],
    7: [(4, 0.50), (0, 0.50)],
    8: [(4, 0.50), (8, 0.50)],
    9: [(10, 0.33), (3, 0.33), (24, 0.34)],
    10: [(4, 0.50), (1, 0.50)]
}
'''


import numpy as np
import time
import math
import random
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt  # <--- Added for visualization


# ==============================================================================
# GLOBAL CONFIGURATION
# ==============================================================================
I_total = 80.0
C = 100.0
NUM_SIMULATIONS = 10000
ALPHA_GRID_SIZE = 50
# Iterations of the (concave) 1-D maximization used at inference time to solve
# the online policy step. Each iteration is one vectorized function evaluation.
GOLDEN_ITERS = 25

# ==============================================================================
# DATA: BERLIN INSTANCES (With Precision Normalization)
# ==============================================================================
def norm_d(d):
    return {k: (np.array([x[0] for x in v]), np.array([x[1] for x in v]) / sum(x[1] for x in v)) for k, v in d.items()}

demand_distributions_Ber1 = norm_d({
    1: [(5, 0.40), (7, 0.20), (13, 0.20), (15, 0.20)],
    2: [(4, 0.25), (12, 0.25), (14, 0.25), (20, 0.25)],
    3: [(13, 0.33), (16, 0.33), (55, 0.33)],
    4: [(11, 0.25), (14, 0.25), (15, 0.25), (19, 0.25)],
    5: [(2, 0.33), (6, 0.33), (15, 0.33)],
    6: [(5, 1.00)],
    7: [(4, 0.20), (11, 0.40), (25, 0.20), (26, 0.20)],
    8: [(12, 0.50), (16, 0.50)],
    9: [(10, 1.00)]
})

supply_distributions_Ber1 = norm_d({
    1: [(1, 0.14), (6, 0.14), (0, 0.72)],
    2: [(2, 0.14), (11, 0.14), (12, 0.14), (0, 0.58)],
    3: [(20, 0.14), (5, 0.14), (9, 0.14), (0, 0.58)],
    4: [(0, 0.08), (4, 0.08), (9, 0.08), (11, 0.25), (12, 0.08), (14, 0.08), (27, 0.08), (30, 0.08), (32, 0.08), (34, 0.08)],
    5: [(3, 0.10), (0, 0.90)],
    6: [(1, 0.10), (0, 0.90)],
    7: [(3, 0.10), (0, 0.90)],
    8: [(1, 0.10), (0, 0.90)]
})

# Helper to swap distributions for Disturbed Scenarios
def get_swapped_dist(d_orig, s_orig, swap_map):
    d_new = {k: d_orig[swap_map.get(k, k)] for k in range(1, 10)}
    s_new = {k: s_orig[swap_map.get(k, k)] for k in range(1, 9)}
    return d_new, s_new

d_s36, s_s36 = get_swapped_dist(demand_distributions_Ber1, supply_distributions_Ber1, {3:6, 6:3})
d_s38, s_s38 = get_swapped_dist(demand_distributions_Ber1, supply_distributions_Ber1, {3:8, 8:3})

def get_scenario_data(scenario_name):
    if scenario_name == "Ber1": return demand_distributions_Ber1, supply_distributions_Ber1, 9
    if scenario_name == "Ber1_swap36": return d_s36, s_s36, 9
    if scenario_name == "Ber1_swap38": return d_s38, s_s38, 9
    raise ValueError("Unknown Scenario")

# ==============================================================================
# 1. OPTIMIZED DP TRAINING
# ==============================================================================
def train_fast_dp(K_val, d_dist, s_dist):
    ev_interps = {}
    grid_i = np.unique(np.concatenate((np.linspace(0, 30, 40), np.linspace(31, 100, 15))))
    grid_f = np.linspace(0.0, 1.0, 20)
    II, FF = np.meshgrid(grid_i, grid_f, indexing='ij')
    alphas = np.linspace(0.0, 1.0, ALPHA_GRID_SIZE)

    for k in range(K_val - 1, 0, -1):
        d_vals, d_probs = d_dist[k+1]
        s_vals, s_probs = s_dist.get(k+1, (np.array([0]), np.array([1.0])))
        step_val_grids = []

        for dv in d_vals:
            I_b = II[:, :, np.newaxis]
            F_b = FF[:, :, np.newaxis]
            allocs = np.minimum(I_b, alphas * dv)
            F_n = np.minimum(F_b, (allocs / dv) if dv > 0 else 1.0)
            I_p = I_b - allocs

            v_fut = np.zeros_like(I_p)
            if k == K_val - 1:
                v_fut = F_n
            else:
                for sv, sp in zip(s_vals, s_probs):
                    I_next = np.minimum(C, I_p + sv)
                    v_fut += sp * ev_interps[k+1](np.column_stack((I_next.ravel(), F_n.ravel()))).reshape(I_next.shape)
            step_val_grids.append(np.max(v_fut, axis=2))

        # Collapse to Expected Value for the whole time step
        combined = sum(p * g for p, g in zip(d_probs, step_val_grids))
        ev_interps[k] = RegularGridInterpolator((grid_i, grid_f), combined, bounds_error=False, fill_value=None)
    return ev_interps

# ==============================================================================
# 2. VECTORIZED SIMULATION ENGINE
# ==============================================================================
def golden_section_max(eval_func, lo, hi, n_iter=GOLDEN_ITERS):
    """Vectorized golden-section search for the maximizer of a concave function.

    Used at inference time in place of an alpha-grid sweep. Exploits Claim 3
    (Q is concave in Y_k) to find the optimum in O(log(1/eps)) function
    evaluations rather than O(grid size). Operates per-state on a batch.

    Parameters
    ----------
    eval_func : callable
        Maps an array of probe alphas (same shape as ``lo``) to an array of
        objective values of the same shape.
    lo, hi : np.ndarray
        Per-state lower / upper bounds on alpha.

    Returns
    -------
    best_alpha, best_value : np.ndarray
    """
    phi = (np.sqrt(5.0) - 1.0) / 2.0  # 0.618...
    resphi = 1.0 - phi                # 0.382...

    a = np.asarray(lo, dtype=float).copy()
    b = np.asarray(hi, dtype=float).copy()
    x1 = a + resphi * (b - a)
    x2 = a + phi * (b - a)
    f1 = eval_func(x1)
    f2 = eval_func(x2)

    for _ in range(n_iter):
        mask_right = f1 < f2  # maximizer lies in [x1, b]
        a_next = np.where(mask_right, x1, a)
        b_next = np.where(mask_right, b, x2)
        x1_next = np.where(mask_right, x2, a + resphi * (x2 - a))
        x2_next = np.where(mask_right, x1 + phi * (b - x1), x1)
        x_new = np.where(mask_right, x2_next, x1_next)
        f_new = eval_func(x_new)
        f1_next = np.where(mask_right, f2, f_new)
        f2_next = np.where(mask_right, f_new, f1)
        a, b, x1, x2, f1, f2 = a_next, b_next, x1_next, x2_next, f1_next, f2_next

    best_alpha = np.where(f1 >= f2, x1, x2)
    best_value = np.maximum(f1, f2)
    return best_alpha, best_value


def run_vectorized_sim(policy_type, policy_args, scenario_data, demands, supplies):
    """
    Now takes 'demands' and 'supplies' as inputs instead of generating them.
    """
    d_dist, s_dist, K_val = scenario_data
    num_sims = demands.shape[0]

    I = np.full(num_sims, I_total)
    f_prev = np.ones(num_sims)
    res = {'alloc': np.zeros((num_sims, K_val)), 'fill': np.zeros((num_sims, K_val)), 'coll': np.zeros(num_sims)}

    for k in range(K_val):
        d_k = demands[:, k]

        if policy_type == "PBH":
            exp_d, med_d, std_d, exp_s = policy_args
            if k >= K_val - 1:
                alloc = np.minimum(I, d_k * f_prev)
            else:
                sum_future_s = sum(exp_s[i] for i in range(k + 1, len(exp_s)))
                sum_future_d = sum(exp_d[i] for i in range(k + 1, K_val))
                delta = (med_d[k] - med_d[k+1]) / ((med_d[k] + med_d[k+1]) / 2.0) if (med_d[k] + med_d[k+1]) > 0 else 0
                hat_s = np.minimum(np.divide((exp_d[k] + exp_d[k+1]) * (I + sum_future_s), (exp_d[k] + sum_future_d), out=np.zeros(num_sims), where=(exp_d[k] + sum_future_d)>0), np.minimum(I + exp_s[k], C))
                den_fill = (d_k + exp_d[k+1] + delta * math.sqrt(std_d[k+1]))
                fill_lim = np.divide(hat_s * d_k, den_fill, out=hat_s, where=den_fill>0)
                alloc = np.minimum(I, np.minimum(d_k, np.minimum(f_prev * d_k, fill_lim)))

        else: # RBF
            if k <= K_val - 2:
                # Concavity of Q in Y_k (Claim 3) -> solve the inner max with a
                # 1-D bracketed (golden-section) search instead of a grid sweep.
                # The action variable is alpha in [0, ksi_k]; Claim 6 gives the
                # ksi_k = f_prev cap.
                s_v, s_p = s_dist.get(k+1, (np.array([0]), np.array([1.0])))

                def eval_q(alpha_arr):
                    al = np.minimum(I, alpha_arr * d_k)
                    fn = np.divide(al, d_k, out=np.ones_like(al), where=d_k > 0)
                    fn = np.minimum(f_prev, fn)
                    return sum(
                        p * policy_args[k + 1](
                            np.column_stack((np.minimum(C, I - al + v), fn))
                        )
                        for v, p in zip(s_v, s_p)
                    )

                best_a, _ = golden_section_max(
                    eval_q,
                    np.zeros(num_sims),
                    f_prev.copy(),
                )
                alloc = np.minimum(I, best_a * d_k)
            else:
                alloc = np.minimum(I, f_prev * d_k)

        fill = np.divide(alloc, d_k, out=np.ones_like(alloc), where=d_k > 0)
        f_prev = np.minimum(f_prev, fill)
        res['alloc'][:, k], res['fill'][:, k] = alloc, fill
        
        # Collection logic uses the pre-generated 'supplies'
        s_k = supplies[:, k]
        c_k = np.minimum(s_k, C - (I - alloc))
        I = np.minimum(C, I - alloc + c_k)
        res['coll'] += c_k

    return res

def generate_scenarios(K_val, d_dist, s_dist, num_sims):
    """Generates the random numbers ONCE so both policies see the same world."""
    demands = np.zeros((num_sims, K_val))
    supplies = np.zeros((num_sims, K_val))
    
    for k in range(1, K_val + 1):
        dv, dp = d_dist[k]
        demands[:, k-1] = np.random.choice(dv, size=num_sims, p=dp)
        
        if k < K_val:
            sv, sp = s_dist.get(k, (np.array([0]), np.array([1.0])))
            supplies[:, k-1] = np.random.choice(sv, size=num_sims, p=sp)
            
    return demands, supplies

# ==============================================================================
# 3. RUNNER & REPORTING
# ==============================================================================
def run_analysis_for_scenario(scenario_name):
    np.random.seed(42); random.seed(42)
    d_dist, s_dist, K_val = get_scenario_data(scenario_name)

    # 1. Train
    print(f"[{scenario_name}] Training...")
    ev_interps = train_fast_dp(K_val, d_dist, s_dist)

    # 2. PBH Setup
    exp_d = {k-1: np.sum(v*p) for k, (v, p) in d_dist.items()}
    std_d = {k-1: math.sqrt(np.sum(p*(v-exp_d[k-1])**2)) for k, (v, p) in d_dist.items()}
    med_d = {k-1: v[np.searchsorted(np.cumsum(p), 0.5)] for k, (v, p) in d_dist.items()}
    exp_s = [np.sum(v*p) for k, (v, p) in s_dist.items()]
    pbh_args = (exp_d, med_d, std_d, exp_s)

    # 3. Run Sims
    print(f"[{scenario_name}] Simulating {NUM_SIMULATIONS} iterations...")

    # 3. GENERATE SCENARIOS ONCE
    print(f"[{scenario_name}] Generating {NUM_SIMULATIONS} Common Random Scenarios...")
    demands, supplies = generate_scenarios(K_val, d_dist, s_dist, NUM_SIMULATIONS)

    # 4. Run Sims (Passing the SAME demands/supplies to both)
    p_res = run_vectorized_sim("PBH", pbh_args, (d_dist, s_dist, K_val), demands, supplies)
    r_res = run_vectorized_sim("RBF", ev_interps, (d_dist, s_dist, K_val), demands, supplies)

    # PRINT TABLES 
    print(f"\n{'='*95}\n FINAL RESULTS: {scenario_name}\n{'='*95}")
    print(f"| {'DP':<4} | {'Alloc (PBH)':<18} | {'Alloc (RBF)':<18} | {'Fill (PBH)':<16} | {'Fill (RBF)':<16} |")
    print(f"|{'-'*6}|{'-'*20}|{'-'*20}|{'-'*18}|{'-'*18}|")

    for k in range(K_val):
        print(f"| {k+1:<4} | {np.mean(p_res['alloc'][:,k]):7.2f} ± {np.std(p_res['alloc'][:,k]):7.2f} | "
              f"{np.mean(r_res['alloc'][:,k]):7.2f} ± {np.std(r_res['alloc'][:,k]):7.2f} | "
              f"{np.mean(p_res['fill'][:,k]):<16.4f} | {np.mean(r_res['fill'][:,k]):<16.4f} |")

    p_mfr, r_mfr = np.min(p_res['fill'], axis=1), np.min(r_res['fill'], axis=1)
    print(f"{'-'*95}\nMean MFR (PBH):  {np.mean(p_mfr):.4f}\nMean MFR (RBF): {np.mean(r_mfr):.4f}")
    print(f"Mean Coll (PBH): {np.mean(p_res['coll']):.2f}\nMean Coll (RBF):{np.mean(r_res['coll']):.2f}\n{'='*95}\n")


    # Calculate MFR for every single one of the 10,000 realizations
    pbh_mfr_per_run = np.min(p_res['fill'], axis=1)
    rbf_mfr_per_run = np.min(r_res['fill'], axis=1)

    # Count how many times PBH MFR > RBF MFR
    pbh_wins = np.where(pbh_mfr_per_run > rbf_mfr_per_run)[0]
    num_wins = len(pbh_wins)

    print(f"PBH out-performed RBF-VFA in {num_wins} out of 10,000 scenarios ({num_wins/100:.2f}%)")

    # Create masks for PBH wins
    pbh_win_mask = p_res['fill'].min(axis=1) > r_res['fill'].min(axis=1)

    # Average total supply in PBH-win scenarios vs RBF-win scenarios
    avg_supply_pbh_wins = np.mean(supplies[pbh_win_mask].sum(axis=1))
    avg_supply_rbf_wins = np.mean(supplies[~pbh_win_mask].sum(axis=1))

    std_supply_pbh_wins = np.std(supplies[pbh_win_mask].sum(axis=1))
    std_supply_rbf_wins = np.std(supplies[~pbh_win_mask].sum(axis=1))

    print(f"Avg Total Supply when PBH wins: {avg_supply_pbh_wins:.2f}")
    print(f"Avg Total Supply when RBF-VFA wins: {avg_supply_rbf_wins:.2f}")
    print(f"Std Total Supply when PBH wins: {std_supply_pbh_wins:.2f}")
    print(f"Std Total Supply when RBF-VFA wins: {std_supply_rbf_wins:.2f}")

    # Average total demand in PBH-win scenarios vs rbf-win scenarios
    avg_demand_pbh_wins = np.mean(demands[pbh_win_mask].sum(axis=1))
    avg_demand_rbf_wins = np.mean(demands[~pbh_win_mask].sum(axis=1))

    std_demand_pbh_wins = np.std(demands[pbh_win_mask].sum(axis=1))
    std_demand_rbf_wins = np.std(demands[~pbh_win_mask].sum(axis=1))

    print(f"Avg Total demand when PBH wins: {avg_demand_pbh_wins:.2f}")
    print(f"Avg Total demand when RBF-VFA wins: {avg_demand_rbf_wins:.2f}")
    print(f"Std Total demand when PBH wins: {std_demand_pbh_wins:.2f}")
    print(f"Std Total demand when RBF-VFA wins: {std_demand_rbf_wins:.2f}")
    
    # Masks
    mask_pbh_wins = pbh_win_mask
    mask_rbf_wins = ~pbh_win_mask

    # --- VISUALIZATION CALL (NEW) ---
    print(f"\nGeneratin Archetype Visualization...")
    plot_archetype_profiles(demands, supplies, mask_pbh_wins, mask_rbf_wins)
    

    # ---------------------------------------------------------
    # PART B: EXTRACTING TRACES (For the Examples)
    # ---------------------------------------------------------
    print(f"\n{'='*40} TRACE EXTRACTION {'='*40}")

    def reconstruct_trace(idx, res_obj, dem_arr, sup_arr):
        curr_I = I_total
        print(f"Run Index: {idx}")
        print(f"DP | Dem | Sup | I_start | Alloc | Coll | Spill | FR")
        for k in range(K_val):
            dem = dem_arr[idx, k]
            sup = sup_arr[idx, k] if k < K_val else 0 
            alloc = res_obj['alloc'][idx, k]
            coll = min(sup, C - (curr_I - alloc))
            spill = sup - coll
            fr = alloc / dem if dem > 0 else 1.0
            print(f"{k+1:2d} | {dem:3.0f} | {sup:3.0f} | {curr_I:7.2f} | {alloc:5.2f} | {coll:4.1f} | {spill:5.1f} | {fr:.2f}")
            curr_I = min(C, curr_I - alloc + coll)

    if np.any(mask_pbh_wins):
        margin_pbh = (p_mfr - r_mfr)
        idx_best_pbh = np.argmax(margin_pbh)
        print(f"\n--- EXAMPLE 1: PBH WINS (Index {idx_best_pbh}) ---")
        print("PBH POLICY TRACE:")
        reconstruct_trace(idx_best_pbh, p_res, demands, supplies)
        print("\nRBF POLICY TRACE (for comparison):")
        reconstruct_trace(idx_best_pbh, r_res, demands, supplies)
    
    if np.any(mask_rbf_wins):
        margin_rbf = (r_mfr - p_mfr)
        idx_best_rbf = np.argmax(margin_rbf)
        print(f"\n--- EXAMPLE 2: RBF WINS (Index {idx_best_rbf}) ---")
        print("RBF POLICY TRACE:")
        reconstruct_trace(idx_best_rbf, r_res, demands, supplies)
        print("\nPBH POLICY TRACE (for comparison):")
        reconstruct_trace(idx_best_rbf, p_res, demands, supplies)



# ==============================================================================
# 4. VISUALIZATION: WINNER ARCHETYPES (Added)
# ==============================================================================
def plot_archetype_profiles(demands, supplies, pbh_mask, rbf_mask):
    """
    Generates a visual comparison of the environments where each policy wins.
    """
    K_val = demands.shape[1]
    
    # Structure: [ [PBH_Node1, RBF_Node1], [PBH_Node2, RBF_Node2], ... ]
    dem_data = []
    sup_data = []
    
    for k in range(K_val):
        # Demand at Node k+1
        d_pbh = demands[pbh_mask, k]
        d_rbf = demands[rbf_mask, k]
        dem_data.append([d_pbh, d_rbf])
        
        # Supply at Node k+1 (Note: Supply index corresponds to collection AFTER DP)
        if k < supplies.shape[1]:
            s_pbh = supplies[pbh_mask, k]
            s_rbf = supplies[rbf_mask, k]
            sup_data.append([s_pbh, s_rbf])
        else:
            sup_data.append([[], []]) # No supply at last node usually

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    # --- PLOT 1: DEMAND PROFILES ---
    positions = np.arange(1, K_val + 1)
    
    # Boxplot properties
    # PBH: Light Grey
    box_props_pbh = dict(facecolor='#D3D3D3', color='black') 

    # RBF: Dark Grey
    box_props_rbf = dict(facecolor='#696969', color='black') 

    # Median: Black (Brown looks muddy in greyscale)
    median_props = dict(color='black', linewidth=2.0)
    
    for k in range(K_val):
        # PBH Win Demand
        ax1.boxplot(dem_data[k][0], positions=[positions[k]-0.2], widths=0.35, 
                    patch_artist=True, boxprops=box_props_pbh, medianprops=median_props, showfliers=False)
        # RBF Win Demand
        ax1.boxplot(dem_data[k][1], positions=[positions[k]+0.2], widths=0.35, 
                    patch_artist=True, boxprops=box_props_rbf, medianprops=median_props, showfliers=False)

    #ax1.set_title("Demand Profile", fontsize=20)
    ax1.set_ylabel("Realized Demand Quantity", fontsize=20)
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # Custom Legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#D3D3D3', label='Scenarios where PBH Superior'),
                       Patch(facecolor='#696969', label='Scenarios where RBF-VFA Superior')]
    ax1.legend(handles=legend_elements, loc='upper right',fontsize=20)

    # --- PLOT 2: SUPPLY PROFILES ---
    for k in range(K_val - 1): # Supply usually K-1
        # PBH Win Supply
        ax2.boxplot(sup_data[k][0], positions=[positions[k]-0.2], widths=0.35, 
                    patch_artist=True, boxprops=box_props_pbh, medianprops=median_props, showfliers=False)
        # RBF Win Supply
        ax2.boxplot(sup_data[k][1], positions=[positions[k]+0.2], widths=0.35, 
                    patch_artist=True, boxprops=box_props_rbf, medianprops=median_props, showfliers=False)

    #ax2.set_title("Supply Profile", fontsize=20)
    ax2.set_ylabel("Realized Supply Quantity", fontsize=20)
    ax2.set_xlabel("Node Index (DP/PP)", fontsize=20)
    ax2.set_xticks(positions)
    ax2.set_xticklabels([f"{k}" for k in positions], fontsize=20)
    ax2.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_analysis_for_scenario("Ber1") 

#     for sc in ["Ber1", "Ber1_swap36", "Ber1_swap38"]:
#         run_analysis_for_scenario(sc)
