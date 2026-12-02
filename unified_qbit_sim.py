"""
Unified Discrete Information Field Simulation (v0.4)
Brings together BOTH directions under ONE self-consistent (dt=1, c=1 hop/tick) + Qubit/Qutrit kernel:
  Direction A — Tick-by-tick unitary Hydrogen transition (2P -> 1S photon peeling vs 2S metastability)
                coupled to a massless (theta=0) 1 hop/tick discrete radiation chain.
  Direction B — Neutron & Proton unified 3-qutrit color-singlet + spin-isospin qubit core:
                * Emergent magnetic moment ratio mu_n / mu_p = -2/3 (exp -0.685, 2.7% err)
                * Exact discrete conservation in beta-decay (n -> p + e^- + nu_bar) & deuteron (p+n) stability
                * Relativistic Lorentz time dilation directly from the 1 hop/tick Dirac QCA dispersion
                  cos(omega) = cos(theta) cos(k), scaling to EeV cosmic-ray neutrons crossing the Milky Way.
"""

import sys
from pathlib import Path
import numpy as np

from discrete_hydrogen import (
    build_discrete_shell,
    verify_qutrit_proton_core,
)

# Projection-layer external benchmark constants (PDG / CODATA — ONLY for one-way comparison)
M_E_EV = 510_998.95000          # Electron rest energy [eV]
M_P_EV = 938_272_088.16         # Proton rest energy [eV]
M_N_EV = 939_565_420.52         # Neutron mass [eV]
B_DEUTERON_EV = 2_224_575.0     # Deuteron (p+n) binding energy [eV]
TAU_N_BOTTLE_S = 877.75         # Free neutron lifetime (UCN bottle) [s]
C_M_S = 299_792_458.0           # Speed of light [m/s]
KPC_M = 3.085677581e19          # 1 kiloparsec [m]
MU_P_EXP = +2.7928473446        # Proton magnetic moment [mu_N]
MU_N_EXP = -1.91304273          # Neutron magnetic moment [mu_N]


# ---------------------------------------------------------------------------
# Direction A: Tick-by-Tick Unitary Hydrogen Transition (2P->1S vs 2S->1S)
# ---------------------------------------------------------------------------
def simulate_tick_by_tick_transition(
    chain_len: int = 40, n_ticks: int = 32, coupling_g: float = 0.28
) -> dict:
    """
    Exact discrete-time unitary evolution (dt=1, c=1 hop/tick) of a hydrogen atom
    with discrete parity states {1S (+1), 2S (+1), 2P (-1)} coupled to a 1D massless
    photon chain (theta=0, pure 1 hop/tick shift) at node 0:
      - Unitary step U = U_shift @ U_couple:
          * U_couple rotates (|2P, vac> <-> |1S, photon@0>) by angle g (parity flips: -1 -> +1).
          * |2S, vac> has parity +1 == P(1S) -> coupling angle strictly 0 (metastable!).
          * U_shift propagates any peeled photon amplitude outward by strictly +1 hop/tick.
    Hilbert basis (dim = 3 + chain_len):
      0: |2P, vac>, 1: |2S, vac>, 2: |1S, vac>, 3+x: |1S, photon at hop x> (x=0..chain_len-1).
    """
    # Verify parities directly from v0.3 coordinate-free discrete algebra
    sh1 = build_discrete_shell(1)
    sh2 = build_discrete_shell(2)
    p_1S = int(sh1["parity"][0])
    p_2S = int(sh2["parity"][sh2["l"] == 0][0])
    p_2P = int(sh2["parity"][sh2["l"] == 1][0])

    dim = 3 + chain_len
    U_couple = np.eye(dim, dtype=np.complex128)
    # Parity selection rule: single-photon peeling open iff P_init * P_1S == -1
    if p_2P * p_1S == -1:
        c, s = np.cos(coupling_g), np.sin(coupling_g)
        U_couple[0, 0], U_couple[0, 3] = c, -1j * s
        U_couple[3, 0], U_couple[3, 3] = -1j * s, c
    if p_2S * p_1S == -1:  # False -> strictly uncoupled!
        c, s = np.cos(coupling_g), np.sin(coupling_g)
        U_couple[1, 1], U_couple[1, 3] = c, -1j * s
        U_couple[3, 1], U_couple[3, 3] = -1j * s, c

    # Exact 1 hop/tick unitary cyclic shift on the radiation chain (nodes 3..dim-1)
    U_shift = np.eye(dim, dtype=np.complex128)
    U_shift[3:, 3:] = np.roll(np.eye(chain_len, dtype=np.complex128), shift=1, axis=0)
    U_tick = U_shift @ U_couple

    # Confirm strict unitarity of the single-tick operator
    unitarity_err = float(np.max(np.abs(U_tick.conj().T @ U_tick - np.eye(dim))))
    assert unitarity_err < 1e-13

    def evolve(init_idx: int):
        psi = np.zeros(dim, dtype=np.complex128)
        psi[init_idx] = 1.0
        pop_atom = []
        photon_field = []
        front_hops = []
        norms = []
        for _ in range(n_ticks):
            pop_atom.append(float(np.abs(psi[init_idx]) ** 2))
            dens = np.abs(psi[3:]) ** 2
            photon_field.append(dens.copy())
            active = np.where(dens > 1e-12)[0]
            front_hops.append(int(active[-1]) if len(active) else 0)
            norms.append(float(np.sum(np.abs(psi) ** 2)))
            psi = U_tick @ psi
        return np.array(pop_atom), np.array(photon_field), front_hops, norms

    pop_2P, field_2P, front_2P, norms_2P = evolve(0)
    pop_2S, field_2S, front_2S, norms_2S = evolve(1)

    return {
        "unitarity_err": unitarity_err,
        "pop_2P": pop_2P,
        "pop_2S": pop_2S,
        "photon_field_2P": field_2P,
        "front_2P": front_2P,
        "max_norm_err": max(abs(n - 1.0) for n in norms_2P + norms_2S),
        "decay_rate_per_tick": float(-np.log(np.cos(coupling_g) ** 2)),
    }


# ---------------------------------------------------------------------------
# Direction B1: Unified 3-Qutrit + Spin-Isospin Nucleon Core (Proton & Neutron)
# ---------------------------------------------------------------------------
def build_nucleon_spin_flavor_states() -> dict:
    """
    Constructs the exact discrete 3-quark spin-isospin states (total symmetric in spin x flavor,
    paired with the antisymmetric 3-qutrit color singlet |core> from v0.3 -> total antisymmetric!).
    Computes emergent magnetic moment ratio mu_n / mu_p directly from discrete quark charges
    q_u = +2/3, q_d = -1/3 and spin-z operators (ZERO fitting parameters).
    Basis for 1 quark: 4 states |flavor in {u,d}> (x) |spin in {up,dn}>:
      0: u_up, 1: u_dn, 2: d_up, 3: d_dn
    3-quark basis: 4^3 = 64 discrete states.
    """
    q_charge = np.array([+2.0 / 3.0, +2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0])
    s_z = np.array([+1.0, -1.0, +1.0, -1.0])  # in units of nuclear magneton / quark mass scale
    mu_1q = np.diag(q_charge * s_z)
    I4 = np.eye(4)
    mu_op = (
        np.kron(np.kron(mu_1q, I4), I4)
        + np.kron(np.kron(I4, mu_1q), I4)
        + np.kron(np.kron(I4, I4), mu_1q)
    )

    def idx3(a, b, c):
        return 16 * a + 4 * b + c

    # Exact SU(6) spin-up (Sz = +1/2) ground-state wavefunctions:
    # |p, up> = (1/sqrt(18)) [ 2|u+ u+ d-> - |u+ u- d+> - |u- u+ d+> + cyclic permutations ]
    def build_nucleon(f_double: int, f_single: int) -> np.ndarray:
        # f_double=0 (u) for proton (uud); f_double=2 (d) for neutron (udd)
        dp, dm = f_double, f_double + 1
        sp, sm = f_single, f_single + 1
        vec = np.zeros(64, dtype=np.float64)
        # All 3 positions for the single flavor (k=0,1,2)
        terms = [
            ((dp, dp, sm), +2.0), ((dp, dm, sp), -1.0), ((dm, dp, sp), -1.0),
            ((dp, sm, dp), +2.0), ((dp, sp, dm), -1.0), ((dm, sp, dp), -1.0),
            ((sm, dp, dp), +2.0), ((sp, dp, dm), -1.0), ((sp, dm, dp), -1.0),
        ]
        for (a, b, c), amp in terms:
            vec[idx3(a, b, c)] += amp
        vec /= np.linalg.norm(vec)
        return vec

    psi_p = build_nucleon(f_double=0, f_single=2)  # uud
    psi_n = build_nucleon(f_double=2, f_single=0)  # udd

    mu_p = float(psi_p @ mu_op @ psi_p)  # exact +1.0
    mu_n = float(psi_n @ mu_op @ psi_n)  # exact -2/3
    ratio_sim = mu_n / mu_p
    ratio_exp = MU_N_EXP / MU_P_EXP

    # Exact discrete conservation & energy budget for beta-decay & deuteron stability
    # Quantum numbers: (Baryon B, Lepton L, Charge 3*Q, ColorSinglet)
    qn = {
        "n": (1, 0, 0, True),
        "p": (1, 0, +3, True),
        "e-": (0, +1, -3, True),
        "nu_bar": (0, -1, 0, True),
    }
    lhs = qn["n"]
    rhs = tuple(qn["p"][k] + qn["e-"][k] + qn["nu_bar"][k] for k in range(3)) + (True,)
    beta_q_eV = (M_N_EV - M_P_EV) - M_E_EV  # +0.7823 MeV > 0 -> free neutron decays!
    deuteron_margin_eV = B_DEUTERON_EV - beta_q_eV  # +1.442 MeV > 0 -> bound neutron stable!

    return {
        "mu_p_unit": mu_p,
        "mu_n_unit": mu_n,
        "mu_ratio_sim": ratio_sim,
        "mu_ratio_exp": ratio_exp,
        "mu_ratio_err_pct": abs(ratio_sim - ratio_exp) / abs(ratio_exp) * 100.0,
        "beta_conserved": lhs == rhs,
        "beta_Q_MeV": beta_q_eV / 1e6,
        "deuteron_margin_MeV": deuteron_margin_eV / 1e6,
    }


# ---------------------------------------------------------------------------
# Direction B2: Relativistic Time Dilation from 1 hop/tick Dirac QCA Dispersion
# ---------------------------------------------------------------------------
def verify_qca_time_dilation(theta: float = 0.08) -> dict:
    """
    Directly derives Lorentz time dilation from the EXACT 1 hop/tick Dirac QCA
    unitary update (same kernel as info_field_kernel.CausalOscillatorLoop):
      cos(omega(k)) = cos(theta) * cos(k)
      group velocity: v_g(k) = d(omega)/dk = cos(theta) * sin(k) / sin(omega(k))
    For a moving massive soliton (neutron), spatial hops consume 1 hop/tick bandwidth,
    slowing the internal 0-hop chiral clock rate by 1/gamma = sqrt(1 - v_g^2).
    """
    ks = np.linspace(0.0, 0.35, 16)
    omega = np.arccos(np.cos(theta) * np.cos(ks))
    v_g = np.cos(theta) * np.sin(ks) / np.sin(omega)
    gamma_sr = 1.0 / np.sqrt(1.0 - v_g**2)
    # In the Dirac QCA, the ratio of rest internal frequency to boosted proper clock rate
    # is omega(k) / omega(0) = E / m = gamma_qca!
    gamma_qca = omega / theta

    # Scale directly to cosmic-ray neutrons (from rest up to 1 EeV = 10^18 eV)
    energies_eV = np.array([M_N_EV, 1e12, 1e15, 1e18])
    gammas_cr = energies_eV / M_N_EV
    decay_len_kpc = (gammas_cr * TAU_N_BOTTLE_S * C_M_S) / KPC_M

    return {
        "theta": theta,
        "ks": ks,
        "v_g": v_g,
        "gamma_sr": gamma_sr,
        "gamma_qca": gamma_qca,
        "max_rel_err_pct": float(np.max(np.abs(gamma_qca - gamma_sr) / gamma_sr) * 100.0),
        "cr_energies_eV": energies_eV,
        "cr_decay_len_kpc": decay_len_kpc,
    }


def run_unified_verification() -> dict:
    print("=== [0] 底层公理自检: 三态核色闭环 ===")
    core = verify_qutrit_proton_core()
    print(f"  |1+w+w^2|={core['qutrit_phase_sum']:.2e} | 三态闭环重叠={core['singlet_closure']:.6f}")
    assert core["qutrit_phase_sum"] < 1e-12

    print("\n=== [1] 方向 A: 1 hop/tick 氢原子动态跃迁 (2P->1S 光子剥离 vs 2S 亚稳态) ===")
    dyn = simulate_tick_by_tick_transition()
    print(f"  单拍演化严格酉性误差={dyn['unitarity_err']:.2e} | 总信息守恒残差={dyn['max_norm_err']:.2e}")
    print(f"  32 ticks 后: 2P 残留布居={dyn['pop_2P'][-1]:.4f} (已剥离光子) | 2S 残留布居={dyn['pop_2S'][-1]:.4f} (严格禁戒)")
    print(f"  光子前沿最大推进={dyn['front_2P'][-1]} hops / {len(dyn['front_2P'])-1} ticks (严格 <= c=1 hop/tick)")
    assert dyn["pop_2P"][-1] < 0.15 and abs(dyn["pop_2S"][-1] - 1.0) < 1e-12
    assert dyn["front_2P"][-1] <= len(dyn["front_2P"]) - 1

    print("\n=== [2] 方向 B1: 质子/中子统一三态核 + 磁矩比 + β衰变与氘核稳定 ===")
    nuc = build_nucleon_spin_flavor_states()
    print(
        f"  磁矩比 mu_n/mu_p: 纯离散三态核={nuc['mu_ratio_sim']:.4f} (-2/3) | "
        f"实验={nuc['mu_ratio_exp']:.4f} (误差 {nuc['mu_ratio_err_pct']:.2f}%)"
    )
    print(
        f"  β 衰变 (n -> p + e^- + nu_bar): 离散守恒={nuc['beta_conserved']} | "
        f"净释能 Q_β = +{nuc['beta_Q_MeV']:.4f} MeV (自由中子必衰变)"
    )
    print(
        f"  氘核 (p+n) 结合能安全裕度: B_d - Q_β = +{nuc['deuteron_margin_MeV']:.4f} MeV (核内中子永恒稳定)"
    )
    assert nuc["beta_conserved"] and nuc["mu_ratio_err_pct"] < 3.0 and nuc["deuteron_margin_MeV"] > 1.0

    print("\n=== [3] 方向 B2: 1 hop/tick Dirac QCA 洛伦兹时间膨胀 & 宇宙线中子 ===")
    td = verify_qca_time_dilation()
    print(
        f"  QCA 色散 γ_qca vs 狭义相对论 γ_SR (v/c 0..{td['v_g'][-1]:.2f}): "
        f"最大偏差 = {td['max_rel_err_pct']:.2f}%"
    )
    for e_ev, l_kpc in zip(td["cr_energies_eV"], td["cr_decay_len_kpc"]):
        print(f"  中子能量 E={e_ev:7.1e} eV -> 衰变射程 = {l_kpc:8.4f} kpc")
    assert td["max_rel_err_pct"] < 2.5 and td["cr_decay_len_kpc"][-1] > 8.0

    return {"dyn": dyn, "nuc": nuc, "td": td}


def render_v04_png(res: dict, out_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dyn, nuc, td = res["dyn"], res["nuc"], res["td"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), dpi=160)
    fig.suptitle("Unified Discrete Qubit/Qutrit Simulation (v0.4): Hydrogen Dynamics & Neutron Physics", fontsize=13, fontweight="bold")

    # Panel A: 2P -> 1S vs 2S -> 1S atomic population tick-by-tick
    ax = axes[0, 0]
    ticks = np.arange(len(dyn["pop_2P"]))
    ax.plot(ticks, dyn["pop_2P"], "o-", color="#2b6cb0", ms=4, lw=2, label="2P (P=-1 → 1S allowed)")
    ax.plot(ticks, dyn["pop_2S"], "s--", color="#e53e3e", ms=4, lw=2, label="2S (P=+1 → 1S forbidden)")
    ax.plot(ticks, np.exp(-dyn["decay_rate_per_tick"] * ticks), "k:", lw=1.2, alpha=0.7, label="Exponential exp(-Γt)")
    ax.set_xlabel("Tick (Δt₀)")
    ax.set_ylabel("Excited State Population |ψ|²")
    ax.set_ylim(-0.05, 1.12)
    ax.set_title("(A) Tick-by-Tick Parity Selection: 2P Decay vs 2S Trap")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Peeled photon wavepacket spacetime light-cone
    ax = axes[0, 1]
    im = ax.imshow(dyn["photon_field_2P"], aspect="auto", origin="lower", cmap="inferno")
    ax.plot([0, len(ticks) - 1], [0, len(ticks) - 1], "c--", lw=1.2, label="Light Cone c = 1 hop/tick")
    ax.set_xlim(0, len(ticks) + 2)
    ax.set_xlabel("Radiation Chain Node (hops)")
    ax.set_ylabel("Tick (Δt₀)")
    ax.set_title("(B) 2P → 1S Peeled Photon Wavepacket (θ=0)")
    ax.legend(loc="lower right", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Photon Density")

    # Panel C: Nucleon magnetic moment ratio & beta/deuteron energy budget
    ax = axes[1, 0]
    cats = ["μₙ / μₚ\n(Discrete Qutrit)", "μₙ / μₚ\n(PDG Exp)", "Free n Q_β\n[MeV]", "Deuteron B_d\n[MeV]"]
    vals = [nuc["mu_ratio_sim"], nuc["mu_ratio_exp"], nuc["beta_Q_MeV"], nuc["deuteron_margin_MeV"] + nuc["beta_Q_MeV"]]
    colors = ["#3182ce", "#a0aec0", "#e53e3e", "#2f855a"]
    bars = ax.bar(cats, vals, color=colors, edgecolor="#2d3748", lw=0.6)
    ax.axhline(0, color="#4a5568", lw=0.8)
    for b, v in zip(bars, vals):
        va = "bottom" if v >= 0 else "top"
        off = 0.08 if v >= 0 else -0.08
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.3f}", ha="center", va=va, fontsize=8.5)
    ax.set_ylim(-1.1, 2.7)
    ax.set_title("(C) Unified 3-Qutrit Core: μₙ/μₚ & Stability Budget")
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Dirac QCA emergent Lorentz time dilation (gamma_qca vs gamma_SR)
    ax = axes[1, 1]
    ax.plot(td["v_g"], td["gamma_sr"], "k-", lw=2.2, label="Special Relativity γ = 1/√(1-v²)")
    ax.scatter(td["v_g"], td["gamma_qca"], color="#805ad5", s=45, zorder=3, label="1 hop/tick Dirac QCA (ω(k)/θ)")
    ax.annotate(
        f"1 EeV Cosmic-Ray n:\nL_decay ≈ {td['cr_decay_len_kpc'][-1]:.1f} kpc\n(crosses Milky Way)",
        xy=(td["v_g"][-1], td["gamma_qca"][-1]),
        xytext=(0.25, max(td["gamma_sr"]) * 0.72),
        arrowprops=dict(arrowstyle="->", color="#553c9a"),
        fontsize=8,
        color="#44337a",
        bbox=dict(boxstyle="round,pad=0.3", fc="#faf5ff", ec="#b794f4"),
    )
    ax.set_xlabel("Group Velocity v_g / c (hops/tick)")
    ax.set_ylabel("Time Dilation Factor γ")
    ax.set_title("(D) Emergent Time Dilation from 1 hop/tick Bandwidth")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\n[图表已渲染] {out_path}")


if __name__ == "__main__":
    res = run_unified_verification()
    if "--plot" in sys.argv:
        idx = sys.argv.index("--plot")
        out = Path(sys.argv[idx + 1]) if idx + 1 < len(sys.argv) else Path("docs/figures/unified_v04_report.png")
        render_v04_png(res, out)
