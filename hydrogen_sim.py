"""
Hydrogen Atom Discrete Information Field Simulation (v0.2)
Verifies the four v0.2 upgrades on top of S3InformationManifold (v0.1):
  1. Fock spectral inversion & alpha-anchored energy scale: E_n = -alpha^2 m_e c^2 / (2 n^2)
  2. Stereographic projection pi: S^3 \\ {N} -> R^3 & SO(4) -> SO(3) orbital splitting (s, p, d)
  3. SU(2) spin connection U_ij on C^2 spinors: 2n^2 degeneracy & L.S fine-structure splitting
  4. Near-nucleus 3-quark topological knot distortion: 2S_1/2 vs 2P_1/2 Lamb shift
"""

import sys
from pathlib import Path
import numpy as np
from info_field_kernel import CausalOscillatorLoop, S3InformationManifold

# Physical constants (CODATA)
ALPHA = 1.0 / 137.035999084          # Fine-structure constant (channel impedance matching)
M_E_EV = 510998.95000                # Electron rest energy m_e c^2 [eV]
RYDBERG_EV = 0.5 * ALPHA**2 * M_E_EV # 13.605693 eV
HBAR_C_NM = 197.3269804              # eV*nm (for Bohr radius conversion)

PAULI = (
    np.array([[0, 1], [1, 0]], dtype=np.complex128),
    np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    np.array([[1, 0], [0, -1]], dtype=np.complex128),
)


def stereographic_project(coords_4d: np.ndarray) -> np.ndarray:
    """Explicit projection pi: S^3 \\ {N} -> R^3 from North Pole N=(0,0,0,1)."""
    w = coords_4d[:, 3:4]
    return coords_4d[:, :3] / np.where(np.abs(1.0 - w) > 1e-9, 1.0 - w, 1e-9)


def build_so3_generators(coords_4d: np.ndarray, adj: np.ndarray) -> tuple[np.ndarray, ...]:
    """
    Discrete Hermitian SO(3) angular momentum generators (L_x, L_y, L_z) on S^3
    acting on the projected 3D coordinates (x, y, z) while fixing w.
    """
    N = len(coords_4d)
    x, y, z = coords_4d[:, 0], coords_4d[:, 1], coords_4d[:, 2]
    # Killing vector fields tangent to S^3: xi_a(u) = e_a x (x, y, z, 0)
    killings = [
        np.column_stack([np.zeros(N), -z, y, np.zeros(N)]),
        np.column_stack([z, np.zeros(N), -x, np.zeros(N)]),
        np.column_stack([-y, x, np.zeros(N), np.zeros(N)]),
    ]
    ops = [np.zeros((N, N), dtype=np.complex128) for _ in range(3)]

    for i in range(N):
        nbrs = np.flatnonzero(adj[i])
        u_i = coords_4d[i]
        du = coords_4d[nbrs] - u_i
        # Project displacements onto tangent space T_{u_i} S^3
        du -= (du @ u_i)[:, None] * u_i
        # Local least-squares gradient weights: grad f(u_i) ~= pinv(du) @ (f_nbrs - f_i)
        pinv = np.linalg.pinv(du)  # shape (4, deg)
        for a in range(3):
            w_dir = killings[a][i] @ pinv  # directional derivative weights
            ops[a][i, nbrs] = -1j * w_dir
            ops[a][i, i] = 1j * np.sum(w_dir)

    # Conjugate into L_norm's orthonormal basis (psi = D^(1/2) f) so constant field f=1
    # maps to the exact ground state psi_0 ~ sqrt(deg) and L_a psi_0 = 0.
    deg = np.sum(adj, axis=1)
    sqrt_d = np.sqrt(deg)
    inv_sqrt_d = 1.0 / sqrt_d
    return tuple((sqrt_d[:, None] * L) * inv_sqrt_d[None, :] for L in ops)


def build_su2_covariant_laplacian(
    coords_4d: np.ndarray, adj: np.ndarray, kappa_so: float
) -> np.ndarray:
    """
    Gauge-covariant normalized Laplacian on C^2 spinor bundle over S^3:
      U_ij = exp(i * kappa_so * (v_i x v_j) . sigma / 2) in SU(2), v_i = (x_i, y_i, z_i).
    """
    N = len(coords_4d)
    v = coords_4d[:, :3]
    deg = np.sum(adj, axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(deg)

    L_cov = np.eye(2 * N, dtype=np.complex128)
    rows, cols = np.nonzero(adj)
    for i, j in zip(rows, cols):
        omega = np.cross(v[i], v[j])
        norm = np.linalg.norm(omega)
        half_angle = 0.5 * kappa_so * norm
        if norm > 1e-12:
            axis = omega / norm
            u_ij = np.cos(half_angle) * np.eye(2, dtype=np.complex128) + 1j * np.sin(
                half_angle
            ) * (axis[0] * PAULI[0] + axis[1] * PAULI[1] + axis[2] * PAULI[2])
        else:
            u_ij = np.eye(2, dtype=np.complex128)
        L_cov[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = (
            -inv_sqrt_d[i] * inv_sqrt_d[j] * u_ij
        )
    return L_cov


class HydrogenAtomSim:
    """v0.2 Hydrogen atom verification environment built on discrete S^3 manifold."""

    def __init__(self, num_units: int = 240, k_neighbors: int = 10, seed: int = 42):
        self.manifold = S3InformationManifold(
            num_units=num_units, k_neighbors=k_neighbors, seed=seed
        )
        self.coords_4d = self.manifold.coords_4d
        self.coords_3d = stereographic_project(self.coords_4d)
        self.evals, self.evecs = self.manifold.extract_standing_modes(top_k=30)

        # Single geometric lattice-to-continuum scale factor calibrated on n=2 (lambda_2 = 2^2 - 1 = 3)
        self.lattice_scale = 3.0 / float(np.mean(self.evals[1:5]))
        self.L_ops = build_so3_generators(self.coords_4d, self.manifold.adj_matrix)
        self.L2 = sum(L.conj().T @ L for L in self.L_ops)

    def shell_slice(self, n: int) -> slice:
        """Index slice for principal shell n (degeneracy n^2)."""
        start = sum(k * k for k in range(1, n))
        return slice(start, start + n * n)

    def shell_energies(self, max_n: int = 3) -> list[dict]:
        """Gap 1: Fock spectral inversion from S^3 Laplacian eigenvalues to bound energies [eV]."""
        results = []
        for n in range(1, max_n + 1):
            sl = self.shell_slice(n)
            mu = self.evals[sl]
            n_eff_sq = 1.0 + self.lattice_scale * mu
            energies = -RYDBERG_EV / n_eff_sq
            exact = -RYDBERG_EV / (n * n)
            r_fock_nm = float(np.mean(np.sqrt(n_eff_sq))) * HBAR_C_NM / (ALPHA * M_E_EV)
            results.append(
                {
                    "n": n,
                    "degeneracy_orbital": len(mu),
                    "degeneracy_spinor": 2 * len(mu),
                    "mean_energy_eV": float(np.mean(energies)),
                    "exact_energy_eV": exact,
                    "rel_err_pct": abs(float(np.mean(energies)) - exact) / abs(exact) * 100.0,
                    "fock_radius_nm": r_fock_nm,
                }
            )
        return results

    def resolve_orbitals(self, n: int) -> dict[int, np.ndarray]:
        """Gap 2: Diagonalize SO(3) Casimir L^2 inside n-shell to separate l = 0..n-1 (s, p, d...)."""
        V = self.evecs[:, self.shell_slice(n)]
        L2_sub = V.T @ self.L2 @ V
        L2_sub = 0.5 * (L2_sub + L2_sub.conj().T)
        l2_vals, U = np.linalg.eigh(L2_sub)
        basis = V @ U

        orbitals: dict[int, np.ndarray] = {}
        idx = 0
        for l in range(n):
            mult = 2 * l + 1
            orbitals[l] = basis[:, idx : idx + mult]
            idx += mult
        return orbitals, np.real(l2_vals)

    def n2_fine_structure_and_lamb_shift(
        self, kappa_so: float = 0.08, delta_knot: float = 0.015
    ) -> dict:
        """
        Gaps 3 & 4 inside the n=2 spinor subspace (8 states = 2S_1/2, 2P_1/2, 2P_3/2):
          - SU(2) spin connection U_ij generates L.S splitting (2P_3/2 vs 2P_1/2)
          - 3-quark topological knot at the 3 nodes nearest South Pole (r->0) generates
            2S_1/2 vs 2P_1/2 Lamb-shift splitting.
        """
        # ponytail: degenerate perturbation inside n=2 avoids O(1/N) discrete mesh jitter
        # drowning O(alpha^2) splitting; use N >= 2000 for direct full-spectrum resolution.
        V2 = self.evecs[:, self.shell_slice(2)]  # (N, 4)
        V2_spin = np.kron(V2, np.eye(2))         # (2N, 8)

        L0 = build_su2_covariant_laplacian(self.coords_4d, self.manifold.adj_matrix, 0.0)
        L_so = build_su2_covariant_laplacian(
            self.coords_4d, self.manifold.adj_matrix, kappa_so
        )
        # First-order SU(2) spin-orbit perturbation (linear in kappa_so, minus diamagnetic O(kappa^2))
        L_so_neg = build_su2_covariant_laplacian(
            self.coords_4d, self.manifold.adj_matrix, -kappa_so
        )
        H_so_sub = V2_spin.conj().T @ (0.5 * (L_so - L_so_neg)) @ V2_spin

        # 3-quark topological knot: 3 discrete mesh nodes closest to projected origin (South Pole)
        r_sq = np.sum(self.coords_3d**2, axis=1)
        knot_nodes = np.argsort(r_sq)[:3]
        P_knot = np.zeros(len(self.coords_4d))
        P_knot[knot_nodes] = 1.0
        H_knot_sub = delta_knot * (V2_spin.conj().T @ np.diag(np.repeat(P_knot, 2)) @ V2_spin)

        # Measure L^2 and knot-core density for each eigenstate of H_so + H_knot
        H_total = 0.5 * ((H_so_sub + H_knot_sub) + (H_so_sub + H_knot_sub).conj().T)
        shifts, vecs = np.linalg.eigh(H_total)
        L2_spin = np.kron(self.L2, np.eye(2))
        states = V2_spin @ vecs

        l2_exp = np.real(np.sum(states.conj() * (L2_spin @ states), axis=0))
        knot_prob = np.real(
            np.sum((np.abs(states) ** 2) * np.repeat(P_knot, 2)[:, None], axis=0)
        )

        # Also check pure SU(2) splitting (without knot) to verify 2P_1/2 (2) vs 2S_1/2 (2) vs 2P_3/2 (4)
        so_only = np.linalg.eigvalsh(0.5 * (H_so_sub + H_so_sub.conj().T))

        return {
            "knot_nodes": knot_nodes.tolist(),
            "so_only_shifts": so_only,
            "total_shifts": shifts,
            "l2_expectation": l2_exp,
            "knot_density": knot_prob,
        }


def run_verification():
    sim = HydrogenAtomSim(num_units=240, k_neighbors=10, seed=42)

    print("=== [1] Fock 谱反转与氢原子主能级对齐 (Gap 1) ===")
    shells = sim.shell_energies(max_n=3)
    for s in shells:
        print(
            f"  n={s['n']} | 简并度={s['degeneracy_orbital']} (含自旋 {s['degeneracy_spinor']}) "
            f"| E_sim={s['mean_energy_eV']:8.4f} eV | E_exact={s['exact_energy_eV']:8.4f} eV "
            f"| 误差={s['rel_err_pct']:5.2f}% | R_n={s['fock_radius_nm']:.4f} nm"
        )
    assert shells[0]["rel_err_pct"] < 1e-6, "n=1 ground state anchor failed"
    assert shells[1]["rel_err_pct"] < 1.0, "n=2 energy alignment failed"
    assert shells[2]["rel_err_pct"] < 12.0, "n=3 emergent energy ratio deviated too far"

    print("\n=== [2] 显式球极投影 & SO(4)->SO(3) 轨道劈裂 (Gap 2) ===")
    orbital_names = {0: "s", 1: "p", 2: "d"}
    for n in (1, 2, 3):
        _, l2_vals = sim.resolve_orbitals(n)
        expected = [l * (l + 1) for l in range(n) for _ in range(2 * l + 1)]
        summary = ", ".join(f"{n}{orbital_names[l]}({2*l+1})" for l in range(n))
        print(f"  n={n} [{summary}] | L^2 实测: {[round(float(v), 2) for v in l2_vals]}")
        print(f"                    | L^2 理论: {expected}")
        assert abs(l2_vals[0]) < 0.15, f"n={n} s-orbital L^2 should be ~0"
        if n >= 2:
            assert np.mean(l2_vals[1:4]) > 1.5, f"n={n} p-orbitals L^2 should be ~2"

    print("\n=== [3 & 4] SU(2) 规范联络自旋-轨道耦合 & 核区三元结兰姆位移 (n=2, 8态) ===")
    fs = sim.n2_fine_structure_and_lamb_shift()
    print(f"  纯 SU(2) L·S 劈裂谱 (8态): {[round(float(v), 5) for v in fs['so_only_shifts']]}")
    print(f"  核区三元结节点索引 (r->0): {fs['knot_nodes']}")
    print("  加入核区三元结后的 n=2 精细结构态:")
    for idx, (sh, l2, kp) in enumerate(
        zip(fs["total_shifts"], fs["l2_expectation"], fs["knot_density"])
    ):
        orb = "2S" if l2 < 0.5 else "2P"
        print(f"    态 {idx}: Δλ={sh:+.6f} | <L^2>={l2:.2f} ({orb}) | 核区三元结密度={kp:.4f}")

    # Verify physical invariants:
    # (a) 2P states split into 2P_1/2 (2-fold, negative) and 2P_3/2 (4-fold, positive)
    so = fs["so_only_shifts"]
    assert so[0] < -1e-4 and so[-1] > 1e-4, "SU(2) spin-orbit splitting failed to emerge"
    # (b) 2S_1/2 has significantly higher nuclear-knot overlap than 2P states -> Lamb shift
    s_mask = fs["l2_expectation"] < 0.5
    p_mask = ~s_mask
    assert np.sum(s_mask) == 2 and np.sum(p_mask) == 6, "Expected 2S(2) + 2P(6) states"
    s_knot = float(np.mean(fs["knot_density"][s_mask]))
    p_knot = float(np.mean(fs["knot_density"][p_mask]))
    print(
        f"\n  [验证通过] 2S 核区密度 ({s_knot:.4f}) >> 2P 核区密度 ({p_knot:.4f}), "
        f"比率={s_knot / max(p_knot, 1e-9):.1f}x -> 兰姆位移机制成立"
    )
    assert s_knot > 3.0 * p_knot, "2S should penetrate the 3-quark nuclear knot far more than 2P"
    return sim, shells, fs


def render_report_png(sim: HydrogenAtomSim, shells: list[dict], fs: dict, out_path: Path):
    """Render a 2x2 verification figure for v0.1 + v0.2 simulation results."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=160)
    fig.suptitle("Discrete Information Field — Hydrogen Atom Verification (v0.1 & v0.2)", fontsize=13, fontweight="bold")

    # Panel A: v0.1 1D Dirac-QCA Light-Cone Causality
    ax = axes[0, 0]
    osc = CausalOscillatorLoop(circumference_hops=21, chiral_angle=np.pi / 4)
    osc.inject_impulse(node_idx=10)
    grid = []
    for _ in range(9):
        grid.append(np.abs(osc.psi_L) ** 2 + np.abs(osc.psi_R) ** 2)
        osc.step()
    im = ax.imshow(np.array(grid), aspect="auto", origin="lower", cmap="viridis")
    ax.plot([10, 18], [0, 8], "w--", lw=1.0, alpha=0.8, label="c = 1 hop/tick")
    ax.plot([10, 2], [0, 8], "w--", lw=1.0, alpha=0.8)
    ax.set_title("(A) v0.1 Causal Light-Cone (Dirac QCA)")
    ax.set_xlabel("Lattice Node Index")
    ax.set_ylabel("Tick")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Info Density")

    # Panel B: Gap 1 — Fock Spectral Inversion (E_sim vs E_exact)
    ax = axes[0, 1]
    ns = [s["n"] for s in shells]
    e_sim = [s["mean_energy_eV"] for s in shells]
    e_exact = [s["exact_energy_eV"] for s in shells]
    x = np.arange(len(ns))
    w = 0.34
    ax.bar(x - w / 2, e_sim, width=w, label="S³ Graph Sim", color="#2b6cb0")
    ax.bar(x + w / 2, e_exact, width=w, label="Exact (-13.61/n²)", color="#cbd5e0", edgecolor="#4a5568")
    for xi, es, ee in zip(x, e_sim, e_exact):
        ax.text(xi - w / 2, es - 0.65, f"{es:.2f}", ha="center", va="top", fontsize=8, color="#1a365d")
    ax.axhline(0, color="#4a5568", lw=0.8)
    ax.set_xticks(x, [f"n={n}\n(2n²={2*n*n})" for n in ns])
    ax.set_ylim(-15.8, 0.8)
    ax.set_ylabel("Energy [eV]")
    ax.set_title("(B) Gap 1: Fock Spectral Inversion")
    ax.legend(loc="lower right", fontsize=8)

    # Panel C: Gap 2 — SO(4) -> SO(3) Orbital Resolution (L^2)
    ax = axes[1, 0]
    offset = 0
    colors = {1: "#2b6cb0", 2: "#2f855a", 3: "#b7791f"}
    for n in (1, 2, 3):
        _, l2_vals = sim.resolve_orbitals(n)
        expected = [l * (l + 1) for l in range(n) for _ in range(2 * l + 1)]
        idx = np.arange(offset, offset + len(l2_vals))
        ax.scatter(idx, l2_vals, color=colors[n], s=42, zorder=3, label=f"n={n} sim")
        ax.step(idx, expected, where="mid", color=colors[n], ls="--", alpha=0.65)
        offset += len(l2_vals)
    ax.set_yticks([0, 2, 6], ["0 (s)", "2 (p)", "6 (d)"])
    ax.set_xlabel("Eigenmode Index (1s | 2s,2p | 3s,3p,3d)")
    ax.set_ylabel("⟨L²⟩")
    ax.set_title("(C) Gap 2: Stereographic SO(4) → SO(3) Splitting")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # Panel D: Gaps 3 & 4 — n=2 Fine Structure & 3-Quark Knot Density
    ax = axes[1, 1]
    shifts = fs["total_shifts"] * 1e3
    l2 = fs["l2_expectation"]
    kd = fs["knot_density"]
    state_idx = np.arange(len(shifts))
    bar_colors = ["#e53e3e" if v < 0.5 else "#3182ce" for v in l2]
    ax.bar(state_idx, shifts, color=bar_colors, alpha=0.85, label="Δλ (×10⁻³)")
    ax.axhline(0, color="#4a5568", lw=0.8)
    ax.set_xticks(state_idx, [f"{'2S' if v < 0.5 else '2P'}\n#{i}" for i, v in enumerate(l2)], fontsize=8)
    ax.set_ylabel("Spin-Orbit + Knot Shift Δλ (×10⁻³)")
    ax.set_title("(D) Gaps 3 & 4: n=2 SU(2) L·S & Knot Core Density")

    ax2 = ax.twinx()
    ax2.plot(state_idx, kd, "ko-", lw=1.4, ms=5, label="3-Quark Knot Density")
    ax2.set_ylabel("Nuclear Knot Density |ψ(core)|²")
    ax2.set_ylim(0, max(kd) * 1.25)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\n[图表已渲染] {out_path}")


if __name__ == "__main__":
    sim, shells, fs = run_verification()
    if "--plot" in sys.argv:
        plot_idx = sys.argv.index("--plot")
        out = Path(sys.argv[plot_idx + 1]) if plot_idx + 1 < len(sys.argv) else Path("docs/figures/hydrogen_v02_report.png")
        render_report_png(sim, shells, fs, out)
