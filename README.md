# `qbit_sim` — Reconstructing the Origin of Time & Matter from Discrete Information Units

[English](#english) | [中文](#中文)

---

## English

> **An AI-Agent-assisted first-principles physics experiment: reconstructing the origin of time, 3D space, mass, hydrogen spectra, nucleons, and macroscopic fields from scratch using purely discrete information-unit axioms — exploring a potential entry point toward a Grand Unified Theory.**

### Why This Project Exists

Most of modern physics — from classical field theory to 3D quantum mechanics — describes **how high-dimensional discrete information projects onto 3D space**, rather than the underlying information units themselves.

In `qbit_sim`, we collaborate iteratively with AI agents to strip away continuous coordinates, pre-existing spacetime containers, and empirical 3D formulas, and ask a radical question:

> **If the universe at its bottom layer consists ONLY of symmetrically transitioning discrete quantum states updating at a strict causal limit (`1 hop / tick`), can time, 3D space, gravity, electromagnetism, atoms, and nucleons emerge spontaneously?**

### Core Axioms (Zero Continuous Spacetime)

1. **Time as Bidirectional Information Exchange**: Time is not an external clock; it is the discrete unitary update tick (`1 tick`) of causal information exchange. No exchange ⇒ no time (black hole horizon freeze). `1 tick` and `1 hop` carry no absolute meters/seconds — different reference frames and saturation regimes observe different projected lengths (time dilation, curvature, Lorentz contraction).
2. **Unique 3-State Information Core (`Qutrit: {A ↔ B ↔ C}`)**: No privileged static "0" state; neutrality emerges purely from dynamic cyclic phase closure (`1 + ω + ω² = 0`, `ω = e^{i2π/3}`).
3. **`3 - 1 = 2` Emergent Screening (`Qubit: {|L⟩ ↔ |R⟩}`)**: When a saturated 3-state core locks 1 symmetric channel and leaks unclosed phase surplus (gauge anomaly), its orthogonal complement necessarily expels a topologically protected 2D chiral boundary screening mode (electrons / neutrinos).
4. **Space, Mass & Macroscopic Fields as Information Screening**:
   - **Mass vs. Space**: Two sides of the same `1 tick` propagation capacity — internal self-locking produces mass, outward exchange produces space. Proton, neutron star, and black hole share the same `1 tick` load-saturation collapse across different channel hierarchies.
   - **Minimum Total Unscreened Information Cost**: High-dimensional topology arranges itself purely to maximize screening and minimize unscreened information cost (macroscopic projection: Principle of Least Action $\delta S = 0$, uniquely selecting **$D = 3$**).
5. **Strict Ontology vs. 3D-Projection Isolation**: Kernel simulations forbid sneaking in continuous coordinates `(x, y, z)`, `-1/r`, `-GM/r`, or CODATA empirical fitting formulas.

### Verified Milestones (`v0.1` – `v0.6`)

| Version | Script | What Was Verified |
| :---: | :--- | :--- |
| **v0.1** | `info_field_kernel.py` | Strict `1 hop/tick` Dirac-QCA light cone, unitarity (`1.000000`), integer harmonic locking, and `1, 4, 9` ($n^2$) degeneracy on a potential-free $S^3$ graph |
| **v0.2** | `hydrogen_sim.py` | Leak-free dimensionless $S^3$ projection invariants: $E_n/E_1 \approx 1/n^2$, $SO(4)\to SO(3)$ ($1s/2s/2p/3s/3p/3d$), $SU(2)$ Landé ratio `-1.999`, and `28.4×` $2S/2P$ core overlap |
| **v0.3** | `discrete_hydrogen.py` | Coordinate-free pure discrete algebra (zero 3D formulas/CODATA): $1+\omega+\omega^2=0$ core closure, exact $2n^2$ & $\langle L^2\rangle$ (`<1e-14`), exact `-2.000` $\langle\mathbf{L}\cdot\mathbf{S}\rangle$, `3:1` hyperfine $\mathbf{I}\cdot\mathbf{S}$, and parity selection (`2P→1S` open vs `2S→1S` forbidden) |
| **v0.4** | `unified_qbit_sim.py` | Unified `1 hop/tick` dynamics: $2P\to 1S$ causal photon peeling vs $2S$ trap; proton/neutron magnetic moment ratio `-2/3` (`2.67%` vs PDG), $\beta$-decay & deuteron stability; emergent Lorentz time dilation $\gamma_{\text{qca}} \approx \gamma_{\text{SR}}$ (`1 EeV` cosmic-ray neutron crosses `9.08 kpc`) |
| **v0.5** | `qutrit_screening_sim.py` | Pure-ontology 105-node qutrit graph (zero hardcoded qubits/coordinates): `3-1=2` emergent 2D doublet satisfying full $SU(2)$ Pauli Lie algebra (`4.0e-15`), `7641×` screening cloud expansion, and formula-free emergent gravitational attraction (`-0.502 hops`) from local clock slowdown $f(d)=1-\rho(d)$ |
| **v0.6** | `core_collapse_sim.py` | Unified `1 tick` collapse spectrum (space → proton → neutron star → black hole horizon freeze `0.0000`), emergent electron inertia ($m_{\text{eff}} > 0$, never-stationary $\langle J^2\rangle > 0$) with **zero hardcoded $m_e$**, and global minimum of unscreened information cost selecting **$D = 3$** |
| **v0.7** | `free_lepton_stability_sim.py` | Complete 8-state matter/antimatter 3-qutrit core stability evaluation (exact $J=3/2$ repulsion vs $J=1/2$ stable $p^+/\bar{p}^-$), universal CPT-invariant free $e^-/e^+$ mass from global vacuum-buffer condensate $\varepsilon_{\text{vac}}$ (detached from any core, $\langle J^2\rangle=1.0$), and conjugate H vs $\bar{\text{H}}$ capture |

![v0.6 Pure-Ontology Core Collapse, Emergent Inertia & D=3 Minimum](docs/figures/core_collapse_v06.png)

### Quickstart

Requires Python 3.11+, `numpy`, and `matplotlib` (only for `--plot`):

```bash
python3 info_field_kernel.py
python3 hydrogen_sim.py --plot docs/figures/hydrogen_v02_report.png
python3 discrete_hydrogen.py --plot docs/figures/hydrogen_v03_discrete.png
python3 unified_qbit_sim.py --plot docs/figures/unified_v04_report.png
python3 qutrit_screening_sim.py --plot docs/figures/qutrit_screening_v05.png
python3 core_collapse_sim.py --plot docs/figures/core_collapse_v06.png
python3 free_lepton_stability_sim.py --plot docs/figures/free_lepton_stability_v07.png
```

Full experiment logs and figures: [`docs/experiment_report.md`](docs/experiment_report.md).

### Open Fundamental Questions

1. **Three lepton generations ($e, \mu, \tau$)**: Deriving the discrete self-oscillation modes of the `3-1=2` screening soliton (and testing ordinary H vs. muonic hydrogen $\mu^- p$ scaling from pure ontology).
2. **Cross-channel saturation hierarchy ($10^{39}$)**: Bridging internal 3-state strong-channel saturation (proton) and external space-buffer horizon collapse (neutron star → black hole).
3. **Origin of dimensionless constants ($\alpha \approx 1/137$, $\varepsilon_{\text{vac}}$)**: Testing whether fine-structure coupling and vacuum-buffer condensate emerge as graph invariants.

---

## 中文

> **一项借助 AI Agent 从零出发的第一性原理物理探索：仅基于高维离散信息元假设，重构时间本源、三维空间、质量、氢原子、核子与宏观场力——尝试叩开大统一理论的入口。**

### 项目初衷

人类现有的大部分物理公式（从经典场论到三维量子力学），本质上描述的是**高维离散信息到三维空间的投影方法**，而非信息元本身的本体规则。

在 `qbit_sim` 中，我们与 AI Agent 持续迭代协作，剥离连续坐标、预设时空容器与经验三维公式，从零追问一个根本问题：

> **如果宇宙最底层只有按严格因果上限（`1 hop / tick`）局域更新的等价互迁离散量子态，时间、三维空间、引力、电磁力、原子能级与核子物理，能否全部自发涌现？**

### 核心公理（零连续时空）

1. **时间即双向信息交换**：时间不是外部绝对钟表，而是离散信息元完成局域酉更新的因果节拍（`1 tick`）；无交互即无时间（黑洞视界冻结）。本体中 `1 tick` / `1 hop` 无绝对“米/秒”尺标，不同参考系与饱和度下观测到的投影长度各不相同（由此涌现引力时间膨胀、空间弯曲与狭义相对论尺缩钟慢）。
2. **唯一三态信息核心（Qutrit：`{A ↔ B ↔ C}`）**：无特权静态“0 态”；所谓中性仅源于三态闭环迁移的动态相位抵消（`1 + ω + ω² = 0`）。
3. **`3 - 1 = 2` 伴生二态屏蔽（Qubit：`{|L⟩ ↔ |R⟩}`）**：高密度三态核心锁死 1 维对称通道并泄露未闭合相位盈余（规范反常）时，其正交补空间必然析出受拓扑保护的 2 维手性边界屏蔽态（电子、中微子等轻子孤子）。
4. **空间、质量与宏观场均为信息屏蔽/稀释层**：
   - **质量与空间共生**：同源于 `1 tick` 因果传播能力的“内锁（质量）”与“外展（空间）”。质子、中子星与黑洞遵循同一 `1 tick` 负荷饱和塌缩机制（处于不同通道层级）。
   - **总未屏蔽信息代价最小排布**：高维网络不关心投影尺寸，仅按“信息屏蔽最充分 + 总信息代价最小”自发排布（低维投影即为最小作用量原理 $\delta S = 0$，并唯一选出 **$D = 3$** 维空间）。
5. **本体层与三维投影层严格隔离铁律**：本体仿真内核严禁偷渡连续坐标 `(x, y, z)`、`-1/r`、`-GM/r` 或 CODATA 经验拟合公式。

### 已验证仿真里程碑（`v0.1` – `v0.6`）

- **v0.1** [`info_field_kernel.py`](info_field_kernel.py)：`1 hop/tick` 狄拉克 QCA 严格光锥、酉守恒（`1.000000`）、整数谐波锁定及无势阱 $S^3$ 的 `1, 4, 9` 简并簇。
- **v0.2** [`hydrogen_sim.py`](hydrogen_sim.py)：去经验泄露的无量纲 $S^3$ 投影不变量（$E_n/E_1 \approx 1/n^2$、$1s/2s/2p/3s/3p/3d$ 轨道分化、$SU(2)$ `-1.999` 兰德比、$2S/2P$ 核区密度比 `28.4x`）。
- **v0.3** [`discrete_hydrogen.py`](discrete_hydrogen.py)：无连续坐标、零经验公式的纯离散代数（三态核相位闭合、精确 $2n^2$ 与 $\langle L^2\rangle$ 残差 `<1e-14`、精确 `-2.000` $\langle\mathbf{L}\cdot\mathbf{S}\rangle$、`3:1` 超精细 $\mathbf{I}\cdot\mathbf{S}$、$2P\to 1S$ 允许 vs $2S\to 1S$ 禁戒）。
- **v0.4** [`unified_qbit_sim.py`](unified_qbit_sim.py)：同一 `1 hop/tick` 演化下统一氢原子动态跃迁（$2P\to 1S$ 光子光锥剥离 vs $2S$ 亚稳态）与中子物理（零参数磁矩比 `-2/3`、$\beta$ 衰变与氘核稳定、Dirac QCA 涌现洛伦兹时间膨胀与 `1 EeV` 宇宙线中子 `9.08 kpc` 射程）。
- **v0.5** [`qutrit_screening_sim.py`](qutrit_screening_sim.py)：105 节点纯三态抽象图（零坐标、零硬编码 Qubit、零引力公式）：锁核自发析出满足完整 $SU(2)$ 泡利代数的 2D 屏蔽态（误差 `4.0e-15`）、屏蔽云展开 `7641x`，并由局域时钟变慢 $f(d)=1-\rho(d)$ 自发涌现向核引力吸引（`-0.502 hops`）。
- **v0.6** [`core_collapse_sim.py`](core_collapse_sim.py)：单一负荷饱和度 $\eta$ 打通空空间→质子→中子星→黑洞视界（单拍外泄归零 `0.0000`）；严格无质量环路上零硬编码 $m_e$ 涌现永不静止屏蔽态惯性（$\langle J^2\rangle > 0, m_{\text{eff}} > 0$）；总未屏蔽信息代价在 **$D = 3$** 取得全局唯一极小值。
- **v0.7** [`free_lepton_stability_sim.py`](free_lepton_stability_sim.py)：正/反物质 8 种三态核组合稳定性纯离散评估（$J=3/2$ 强排斥 vs $J=1/2$ 永恒稳态 $p^+/\bar{p}^-$），全局背景缓冲凝聚 $\varepsilon_{\text{vac}}$ 导出脱离核的自由 $e^-/e^+$ 普适 CPT 恒定质量（$\langle J^2\rangle=1.0$），以及氢/反氢共轭捕获。

### 快速运行

```bash
python3 info_field_kernel.py
python3 hydrogen_sim.py --plot docs/figures/hydrogen_v02_report.png
python3 discrete_hydrogen.py --plot docs/figures/hydrogen_v03_discrete.png
python3 unified_qbit_sim.py --plot docs/figures/unified_v04_report.png
python3 qutrit_screening_sim.py --plot docs/figures/qutrit_screening_v05.png
python3 core_collapse_sim.py --plot docs/figures/core_collapse_v06.png
python3 free_lepton_stability_sim.py --plot docs/figures/free_lepton_stability_v07.png
```

完整实验记录与图表见 [`docs/experiment_report.md`](docs/experiment_report.md)，全局公理与研究脉络见 [`GEMINI.md`](GEMINI.md)。

### 核心未解基础问题（下一阶段攻关）

1. **轻子三代离散模态（$e, \mu, \tau$）**：从唯一三态核心导出伴生屏蔽孤子的三代自折返模态（并在纯本体层检验普通氢 vs 缪子氢标度）。
2. **跨通道饱和层级鸿沟（$10^{39}$）**：定量打通质子内部三态强作用饱和塌缩与中子星/黑洞外部空间缓冲视界塌缩之间的尺度桥梁。
3. **无量纲常数起源（$\alpha \approx 1/137$、$\varepsilon_{\text{vac}}$）**：检验精细结构常数与全局背景缓冲凝聚能否作为图拓扑不变量自发涌现。
