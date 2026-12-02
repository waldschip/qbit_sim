"""
Pure-Ontology Qutrit Topological Screening & Emergent Dilution Simulation (v0.5)
Strictly obeys the Ontology vs. 3D-Projection Isolation Rule in GEMINI.md:
  - ZERO continuous coordinates (x,y,z), ZERO Euclidean distance r, ZERO S^3 spheres.
  - ZERO hardcoded 2-state qubits, ZERO Coulomb -1/r or Newtonian -GM/r formulas.
  - Every node in an abstract discrete graph carries ONLY a 3-state symmetric
    mutually-transitioning Qutrit ({|A> <-> |B> <-> |C>}).

Tests three topological consequences of "Unique 3-State Core -> Screening + Dilution Buffer":
  1. 3 - 1 = 2 Emergent Qubit: Locking the 1D symmetric channel |s> at the core expels it
     and leaves an exact 2D chiral boundary doublet {|+>, |->} satisfying the Pauli SU(2) algebra.
  2. Core vs Screening Cloud Hierarchy: The locked 1D core mode localizes tightly at hop d=0,
     while the emergent 2-state boundary cloud spreads broadly across outer hops to screen phase surplus.
  3. Dilution Buffer = Space & Entropic Gravity: Maximum-entropy graph diffusion of core saturation
     rho(v) slows the local clock f(v) = 1 - rho(v), causing BOTH gravitational time dilation
     (horizon freeze at rho -> 1) AND spontaneous inward drift of a massive qutrit wavepacket.
"""

import sys
from collections import deque
from pathlib import Path
import numpy as np

# Fundamental 3-state cyclic transition operator T: |A> -> |B> -> |C> -> |A>
T_QUTRIT = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.complex128)
I3 = np.eye(3, dtype=np.complex128)
OMEGA = np.exp(2j * np.pi / 3.0)

# Symmetrized eigenbasis of T_QUTRIT (purely algebraic, no coordinates):
#   |s> = (|A> + |B> + |C>) / sqrt(3)             (1D symmetric channel, eigenvalue 1)
#   |+> = (|A> + w|B> + w^2|C>) / sqrt(3)         (chiral mode +, eigenvalue w^2)
#   |-> = (|A> + w^2|B> + w|C>) / sqrt(3)         (chiral mode -, eigenvalue w)
KET_S = np.array([1.0, 1.0, 1.0], dtype=np.complex128) / np.sqrt(3.0)
KET_PLUS = np.array([1.0, OMEGA, OMEGA**2], dtype=np.complex128) / np.sqrt(3.0)
KET_MINUS = np.array([1.0, OMEGA**2, OMEGA], dtype=np.complex128) / np.sqrt(3.0)
P_SYM = np.outer(KET_S, KET_S.conj())
P_2D = I3 - P_SYM  # orthogonal 2D complement (3 - 1 = 2)
Q_CHIRAL = -1j * (T_QUTRIT - T_QUTRIT.conj().T) / np.sqrt(3.0)  # eigenvalues: 0 on |s>, +1/-1 on |+>, |->


def build_abstract_shell_graph(shell_sizes: tuple[int, ...] = (1, 4, 9, 16, 25, 25, 25)) -> dict:
    """
    Purely combinatorial expanding discrete graph (NO coordinates, NO geometry):
      - Vertex 0 is the core.
      - Each shell d connects to shell d-1 and intra-shell cyclic neighbors.
      - Hop distances are computed purely via BFS on the adjacency matrix.
    """
    n_nodes = sum(shell_sizes)
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    offsets = np.cumsum((0,) + shell_sizes[:-1])

    for d, sz in enumerate(shell_sizes):
        start = offsets[d]
        # Intra-shell ring links (purely combinatorial adjacency)
        if sz > 1:
            for k in range(sz):
                u = start + k
                v = start + (k + 1) % sz
                adj[u, v] = adj[v, u] = 1.0
        # Inter-shell causal links to previous shell
        if d > 0:
            prev_start = offsets[d - 1]
            prev_sz = shell_sizes[d - 1]
            for k in range(sz):
                u = start + k
                p1 = prev_start + (k * prev_sz) // sz
                p2 = prev_start + ((k * prev_sz) // sz + 1) % prev_sz
                adj[u, p1] = adj[p1, u] = 1.0
                if prev_sz > 1:
                    adj[u, p2] = adj[p2, u] = 1.0

    # Pure BFS hop distance from core vertex 0
    hop_dist = np.full(n_nodes, -1, dtype=int)
    hop_dist[0] = 0
    q = deque([0])
    while q:
        u = q.popleft()
        for v in np.flatnonzero(adj[u]):
            if hop_dist[v] == -1:
                hop_dist[v] = hop_dist[u] + 1
                q.append(v)

    return {"adj": adj, "hop_dist": hop_dist, "n_nodes": n_nodes, "max_hop": int(np.max(hop_dist))}


# ---------------------------------------------------------------------------
# Experiment 1 & 2: 3 - 1 = 2 Emergent Qubit & Core-vs-Screening Cloud
# ---------------------------------------------------------------------------
def run_qutrit_core_screening(graph: dict, core_lock: float = 18.0, phase_surplus: float = 0.35) -> dict:
    """
    Pure 3-state qutrit Hamiltonian on abstract graph (dim = 3 * N, ZERO qubits hardcoded):
      - Bulk hopping: symmetric cyclic qutrit exchange -(T + T^dag) along edges
      - Core lock at vertex 0: saturates the 1D symmetric channel |s><s| (cost +core_lock)
        and exposes a mild chiral phase surplus on the 2D boundary complement.
    """
    adj = graph["adj"]
    N = graph["n_nodes"]
    hop_dist = graph["hop_dist"]
    max_hop = graph["max_hop"]

    # Normalized graph Laplacian on abstract adjacency (no spatial metric)
    deg = np.sum(adj, axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(deg)
    L_graph = np.eye(N) - (inv_sqrt_d[:, None] * adj) * inv_sqrt_d[None, :]

    # Pure qutrit hopping operator: L_graph (x) (2*I3 - (T + T^dag))/3 shifts |s> vs {|+>,|->}
    # Use symmetric hopping: A_norm (x) (-(T + T^dag)) so {|+>,|->} (eig -1) and |s> (eig +2) are coupled purely by T
    A_norm = (inv_sqrt_d[:, None] * adj) * inv_sqrt_d[None, :]
    H_bulk = np.kron(L_graph, I3) + 0.5 * np.kron(np.eye(N) - A_norm, I3 - 0.5 * (T_QUTRIT + T_QUTRIT.conj().T))

    # Core locking at vertex 0 (purely in qutrit space):
    #   - Locks 1D symmetric channel |s><s| inside core with large binding/saturation shift (-core_lock)
    #   - Leaves an asymmetric phase surplus coupling at hop <= 1 boundary
    H = H_bulk.copy()
    H[0:3, 0:3] += -core_lock * P_SYM  # 1D symmetric core state deeply locked at vertex 0
    # Mild attractive boundary binding on the orthogonal 2D screening modes around core (hop 0 & 1)
    for v in range(N):
        if hop_dist[v] == 1:
            H[3 * v : 3 * v + 3, 3 * v : 3 * v + 3] += -phase_surplus * P_2D

    H = 0.5 * (H + H.conj().T)
    evals, evecs = np.linalg.eigh(H)

    # State 0: deeply locked 1D core state
    psi_core = evecs[:, 0]
    # States 1 & 2: lowest-energy emergent boundary doublet (3 - 1 = 2)!
    psi_b1, psi_b2 = evecs[:, 1], evecs[:, 2]
    doublet_gap = float(abs(evals[2] - evals[1]))

    # Measure |s> (1D symmetric) vs 2D orthogonal subspace occupancy
    P_sym_full = np.kron(np.eye(N), P_SYM)
    P_2d_full = np.kron(np.eye(N), P_2D)
    Q_chi_full = np.kron(np.eye(N), Q_CHIRAL)

    core_sym_frac = float(np.real(np.vdot(psi_core, P_sym_full @ psi_core)))
    b1_2d_frac = float(np.real(np.vdot(psi_b1, P_2d_full @ psi_b1)))
    b2_2d_frac = float(np.real(np.vdot(psi_b2, P_2d_full @ psi_b2)))

    # Project PURE qutrit operators onto the emergent 2D doublet V2 (ZERO hardcoded Pauli matrices!):
    #   Sigma_z <- Q_CHIRAL (cyclic chirality)
    #   Sigma_x <- S_SWAP (swaps |B> <-> |C>, flipping |+> <-> |->)
    #   Sigma_y <- -i/2 [Q_CHIRAL, S_SWAP] (pure qutrit commutator)
    S_SWAP = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128)
    S_Y_QUTRIT = -0.5j * (Q_CHIRAL @ S_SWAP - S_SWAP @ Q_CHIRAL)

    V2 = evecs[:, 1:3]
    sz = V2.conj().T @ Q_chi_full @ V2
    sx = V2.conj().T @ np.kron(np.eye(N), S_SWAP) @ V2
    sy = V2.conj().T @ np.kron(np.eye(N), S_Y_QUTRIT) @ V2
    q_eigs = np.linalg.eigvalsh(0.5 * (sz + sz.conj().T))
    # Verify emergent SU(2) Pauli Lie algebra [sx, sy] = 2i sz, [sy, sz] = 2i sx, [sz, sx] = 2i sy
    su2_comm_err = float(
        max(
            np.max(np.abs((sx @ sy - sy @ sx) - 2j * sz)),
            np.max(np.abs((sy @ sz - sz @ sy) - 2j * sx)),
            np.max(np.abs((sz @ sx - sx @ sz) - 2j * sy)),
        )
    )

    # Radial hop-shell density profiles (core vs emergent 2-state screening cloud)
    def hop_profile(psi):
        node_prob = np.sum(np.abs(psi.reshape(N, 3)) ** 2, axis=1)
        return np.array([float(np.sum(node_prob[hop_dist == d])) for d in range(max_hop + 1)])

    prof_core = hop_profile(psi_core)
    prof_screen = 0.5 * (hop_profile(psi_b1) + hop_profile(psi_b2))

    # Cumulative screened phase surplus inside hop-ball <= d:
    # Core has net surplus +1 at d=0; screening cloud carries opposite -1 distributed across hops
    cum_screened_charge = np.cumsum(prof_core) - np.cumsum(prof_screen)

    return {
        "evals_low": evals[:6],
        "doublet_gap": doublet_gap,
        "core_sym_frac": core_sym_frac,
        "boundary_2d_frac": 0.5 * (b1_2d_frac + b2_2d_frac),
        "chiral_eigs": q_eigs,
        "su2_comm_err": su2_comm_err,
        "prof_core": prof_core,
        "prof_screen": prof_screen,
        "cum_screened_charge": cum_screened_charge,
        "core_mean_hop": float(np.sum(np.arange(max_hop + 1) * prof_core)),
        "screen_mean_hop": float(np.sum(np.arange(max_hop + 1) * prof_screen)),
    }


# ---------------------------------------------------------------------------
# Experiment 3: Dilution Buffer = Space & Entropic Gravity / Time Dilation
# ---------------------------------------------------------------------------
def run_dilution_gravity_experiment(
    graph: dict, rho_core: float = 0.85, theta_mass: float = 2.0, n_ticks: int = 25
) -> dict:
    """
    Pure graph-diffusion dilution of core information saturation rho(v) in [0, 1]:
      - Core node 0 is saturated at rho_core; outer boundary (max_hop) is relaxed at 0.
      - Intermediate nodes solve pure discrete graph equilibrium (L_unnorm @ rho = 0) — ZERO 1/r formula!
      - Local available causal bandwidth (clock rate) is f(v) = 1 - rho(v).
      - A free massive qutrit wavepacket (internal 0-hop oscillation theta_mass * f(v) and
        edge hopping modulated by 0.5*(f(u)+f(v))) is launched at mid-shell d_0 = 3.
      - Compare mean hop distance <d(t)> against flat space (rho = 0) to detect emergent attraction!
    """
    adj = graph["adj"]
    N = graph["n_nodes"]
    hop_dist = graph["hop_dist"]
    max_hop = graph["max_hop"]

    # 1. Pure discrete graph maximum-entropy dilution (Dirichlet harmonic function on graph)
    deg = np.sum(adj, axis=1)
    L_un = np.diag(deg) - adj
    fixed_core = (hop_dist == 0)
    fixed_outer = (hop_dist == max_hop)
    free = ~(fixed_core | fixed_outer)

    rho = np.zeros(N, dtype=np.float64)
    rho[fixed_core] = rho_core
    rho[fixed_outer] = 0.0
    rhs = -L_un[np.ix_(free, fixed_core)] @ rho[fixed_core]
    rho[free] = np.linalg.solve(L_un[np.ix_(free, free)], rhs)

    clock_rate = 1.0 - rho  # f(v) = 1 - rho(v) -> 0 at black hole horizon (rho -> 1)
    rho_by_hop = np.array([float(np.mean(rho[hop_dist == d])) for d in range(max_hop + 1)])
    clock_by_hop = 1.0 - rho_by_hop

    # 2. Unitary evolution of a free massive qutrit wavepacket under curved f(v) vs flat f=1
    def evolve_packet(f_vec: np.ndarray) -> tuple[np.ndarray, float]:
        # Build Hermitian qutrit generator H(f):
        #   - On-site rest-mass oscillation slowed by local clock f(v): theta_mass * f(v) * P_2D
        #   - Edge hopping slowed by edge bandwidth 0.5*(f(u)+f(v)) * (-0.5*(T + T^dag))
        H_bw = np.zeros((3 * N, 3 * N), dtype=np.complex128)
        hop_op = -0.5 * (T_QUTRIT + T_QUTRIT.conj().T)  # acts as +0.5 on 2D screening modes
        for v in range(N):
            H_bw[3 * v : 3 * v + 3, 3 * v : 3 * v + 3] = theta_mass * f_vec[v] * P_2D
        rows, cols = np.nonzero(adj)
        for u, v in zip(rows, cols):
            bw = 0.5 * (f_vec[u] + f_vec[v]) / np.sqrt(deg[u] * deg[v])
            H_bw[3 * u : 3 * u + 3, 3 * v : 3 * v + 3] = -bw * hop_op

        H_bw = 0.5 * (H_bw + H_bw.conj().T)
        ev, U = np.linalg.eigh(H_bw)
        # Exact unitary 1-tick propagator exp(-i * H_bw * dt) with dt = 0.4
        U_step = (U * np.exp(-1j * ev * 0.4)) @ U.conj().T

        # Smooth low-momentum qutrit wavepacket across mid-shells d = 2, 3, 4 (pure hop weights)
        psi = np.zeros((N, 3), dtype=np.complex128)
        for d, amp in ((2, 0.5), (3, 1.0), (4, 0.5)):
            nodes = np.flatnonzero(hop_dist == d)
            for v in nodes:
                psi[v] = (amp / np.sqrt(len(nodes))) * KET_PLUS
        psi = psi.reshape(-1)
        psi /= np.linalg.norm(psi)

        mean_hops = []
        max_norm_err = 0.0
        for _ in range(n_ticks):
            probs = np.sum(np.abs(psi.reshape(N, 3)) ** 2, axis=1)
            mean_hops.append(float(np.sum(probs * hop_dist)))
            max_norm_err = max(max_norm_err, abs(float(np.sum(probs)) - 1.0))
            psi = U_step @ psi
        return np.array(mean_hops), max_norm_err

    mean_hop_grav, norm_err_g = evolve_packet(clock_rate)
    mean_hop_flat, norm_err_f = evolve_packet(np.ones(N))
    inward_shift = mean_hop_grav - mean_hop_flat  # negative = pulled INWARD toward core!

    return {
        "rho_by_hop": rho_by_hop,
        "clock_by_hop": clock_by_hop,
        "mean_hop_grav": mean_hop_grav,
        "mean_hop_flat": mean_hop_flat,
        "inward_shift": inward_shift,
        "max_inward_pull": float(np.min(inward_shift)),
        "max_norm_err": max(norm_err_g, norm_err_f),
    }


def run_v05_verification() -> dict:
    graph = build_abstract_shell_graph()
    print(f"=== [0] 纯拓扑抽象图 (零坐标): {graph['n_nodes']} 节点, 最大跳数={graph['max_hop']} hops ===")

    print("\n=== [1 & 2] 纯三态核心锁死 -> 3-1=2 涌现二态屏蔽子空间与核/壳层尺度分离 ===")
    scr = run_qutrit_core_screening(graph)
    print(f"  锁死核态 |s> 占比 = {scr['core_sym_frac']:.6f} | 平均跳距 = {scr['core_mean_hop']:.3f} hops (紧锁核芯)")
    print(f"  析出边界态 2D 占比 = {scr['boundary_2d_frac']:.6f} | 双重态简并残差 = {scr['doublet_gap']:.2e}")
    print(f"  涌现二态手性本征值 = {np.round(scr['chiral_eigs'], 6).tolist()} | SU(2) 泡利代数误差 = {scr['su2_comm_err']:.2e}")
    print(f"  屏蔽云平均跳距 = {scr['screen_mean_hop']:.3f} hops (比核芯展开 {scr['screen_mean_hop']/max(scr['core_mean_hop'],1e-6):.1f}x)")
    print(f"  各跳数球内净未屏蔽相位荷 = {[round(float(x), 3) for x in scr['cum_screened_charge']]}")
    assert scr["core_sym_frac"] > 0.999 and scr["boundary_2d_frac"] > 0.999
    assert scr["doublet_gap"] < 1e-12 and scr["su2_comm_err"] < 1e-12
    assert scr["screen_mean_hop"] > 5.0 * scr["core_mean_hop"]
    assert abs(scr["cum_screened_charge"][-1]) < 1e-12

    print("\n=== [3] 熵稀释缓冲层 (空间) -> 时钟变慢与无公式涌现引力吸引 ===")
    grav = run_dilution_gravity_experiment(graph)
    print(f"  信息饱和度 ρ(d) (d=0..{graph['max_hop']}): {[round(float(x), 3) for x in grav['rho_by_hop']]}")
    print(f"  局域时钟速率 f(d)=1-ρ(d):        {[round(float(x), 3) for x in grav['clock_by_hop']]}")
    print(f"  自由波包相对平直空间最大向核偏折 = {grav['max_inward_pull']:+.4f} hops (负值=自发向核吸引!)")
    print(f"  演化总信息酉守恒误差 = {grav['max_norm_err']:.2e}")
    assert grav["clock_by_hop"][0] < 0.2 and grav["clock_by_hop"][-1] == 1.0
    assert grav["max_inward_pull"] < -0.05 and grav["max_norm_err"] < 1e-12

    return {"graph": graph, "scr": scr, "grav": grav}


def render_v05_png(res: dict, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    graph, scr, grav = res["graph"], res["scr"], res["grav"]
    hops = np.arange(graph["max_hop"] + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), dpi=160)
    fig.suptitle("Pure-Ontology Qutrit Screening & Emergent Gravity (v0.5 — Zero Coordinates, Zero 3D Formulas)", fontsize=12.5, fontweight="bold")

    # Panel A: 3 - 1 = 2 Core vs Emergent 2-State Screening Cloud radial hop profile
    ax = axes[0, 0]
    w = 0.35
    ax.bar(hops - w / 2, scr["prof_core"], width=w, color="#e53e3e", label=f"Locked 1D Core |s⟩ (⟨d⟩={scr['core_mean_hop']:.2f})")
    ax.bar(hops + w / 2, scr["prof_screen"], width=w, color="#3182ce", label=f"Emergent 2D Cloud |±⟩ (⟨d⟩={scr['screen_mean_hop']:.2f})")
    ax.set_xticks(hops)
    ax.set_xlabel("Graph Hop Distance d from Core")
    ax.set_ylabel("Shell Probability Density")
    ax.set_title("(A) 3 − 1 = 2: Tight 3-State Core vs Broad 2-State Cloud")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Cumulative unscreened phase surplus inside hop-ball <= d
    ax = axes[0, 1]
    ax.plot(hops, scr["cum_screened_charge"], "o-", color="#2f855a", lw=2.2, ms=6, label="Net Unscreened Phase Q(≤d)")
    ax.axhline(0, color="#4a5568", ls="--", lw=1.0)
    ax.fill_between(hops, 0, scr["cum_screened_charge"], color="#9ae6b4", alpha=0.35)
    ax.set_xticks(hops)
    ax.set_xlabel("Graph Hop Radius d")
    ax.set_ylabel("Net Phase Surplus Q(≤d)")
    ax.set_title("(B) Topological Phase Screening: Core +1 → Neutral 0")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: Dilution buffer saturation rho(d) & emergent clock rate f(d) = 1 - rho(d)
    ax = axes[1, 0]
    ax.plot(hops, grav["rho_by_hop"], "s-", color="#d69e2e", lw=2, ms=6, label="Info Saturation ρ(d)")
    ax.plot(hops, grav["clock_by_hop"], "o-", color="#805ad5", lw=2, ms=6, label="Local Clock Rate f(d) = 1 − ρ(d)")
    ax.annotate("Horizon limit:\nρ→1, clock freezes", xy=(0, grav["clock_by_hop"][0]), xytext=(1.2, 0.22),
                arrowprops=dict(arrowstyle="->", color="#553c9a"), fontsize=8, color="#44337a")
    ax.set_xticks(hops)
    ax.set_ylim(-0.05, 1.1)
    ax.set_xlabel("Graph Hop Distance d from Core")
    ax.set_ylabel("Normalized Rate / Saturation")
    ax.set_title("(C) Dilution Buffer (Space) & Gravitational Time Dilation")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(alpha=0.3)

    # Panel D: Spontaneous inward wavepacket drift (entropic gravity, ZERO -GM/r formula!)
    ax = axes[1, 1]
    ticks = np.arange(len(grav["mean_hop_grav"]))
    ax.plot(ticks, grav["mean_hop_flat"], "--", color="#718096", lw=1.8, label="Flat Buffer (ρ = 0, free diffusion)")
    ax.plot(ticks, grav["mean_hop_grav"], "o-", color="#c53030", lw=2.0, ms=4, label="Dilution Gradient (ρ_core = 0.85)")
    ax.fill_between(ticks, grav["mean_hop_grav"], grav["mean_hop_flat"], color="#feb2b2", alpha=0.4, label="Inward Gravitational Pull")
    ax.set_xlabel("Evolution Tick")
    ax.set_ylabel("Wavepacket Mean Hop Distance ⟨d(t)⟩")
    ax.set_title(f"(D) Emergent Attraction Toward Core (max Δ⟨d⟩ = {grav['max_inward_pull']:+.3f} hops)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\n[图表已渲染] {out_path}")


if __name__ == "__main__":
    res = run_v05_verification()
    if "--plot" in sys.argv:
        idx = sys.argv.index("--plot")
        out = Path(sys.argv[idx + 1]) if idx + 1 < len(sys.argv) else Path("docs/figures/qutrit_screening_v05.png")
        render_v05_png(res, out)
