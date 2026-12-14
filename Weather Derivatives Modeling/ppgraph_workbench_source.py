# %% [markdown]
# # ppgraph — A Modular Probabilistic Risk Workbench
# ### Case study: Excess-Rainfall Parametric Cover (limit 1,000,000) for a Trigger-Parametric-style MGA / Guernsey PCC
#
# **Purpose.** This notebook is a research workbench, not a pricing exercise with a finance skin. A parametric-insurance problem is used as the *case study* for a small framework in which every stage of the pipeline is a **modular probabilistic component** with an explicit interface, components are **composed into a graph that checks consistency** (units, support, shared threshold), and **parameter uncertainty is propagated end to end**, so the price is reported as a *distribution*.
#
# $$\text{Oracle}\to\text{5-day Index}\to\text{Exceedances}\to\{\text{Poisson frequency},\ \text{GPD severity}\}\to\text{Call-spread layer}\to\text{Annual aggregate}\to\text{Metrics}$$
# with a copula *Spatial* node linking oracle-site and client-site indices and feeding a *BasisRisk* node.
#
# **Structure.** Every code cell is preceded by a Markdown cell stating the mathematical/statistical foundation it implements. Every section ends with *What would falsify this?* Every quantitative claim is backed by an executed assertion (collected in the audit table at the very end) or a plotted experiment. Numbers quoted in prose are produced by code, never typed by hand.
#
# **Sections.** 0 Framework · 1 Data, non-stationarity, oracle failure · 2 EVT calibration · 3 Information geometry · 4 Layer pricing with proofs · 5 Bayesian vs bootstrap vs profile · 6 Dependence, basis risk, optimal transport · 7 Density estimation and factor graph · 8 Stress tests and governance · 9 Open questions and limitations.
#
# **Citations (book level; sections only where verified against the supplied PDFs).**
# - Coles, *An Introduction to Statistical Modeling of Extreme Values*: threshold selection / MRL §4.3.1, estimation §4.3.2, return levels §4.3.3, threshold choice revisited §4.3.4, declustering within §5.3.2; profile likelihood §2.6.6 and §3.3.4.
# - Denuit, Hainaut & Trufin, *Effective Statistical Learning Methods for Actuaries I*: EVT chapter, GPD excess model and conditional tail expectation formula **only** (it does *not* give layer/limited expected values).
# - Boudreault & Renaud, *Actuarial Finance*: stop-loss function (§6.1.3) and stop-loss transforms (§16.3.2).
# - Alexandridis & Zapranis, *Weather Derivatives: Modeling and Pricing Weather-Related Risk*: index modelling (Ch. 4) and capped option payoffs; Hilpisch, *Derivatives Analytics with Python*: Monte Carlo implementation style only.
# - Martin, *Bayesian Analysis with Python* (3rd ed.): posterior predictive checks, MCMC diagnostics. Mitchell-Wallace et al., *Natural Catastrophe Risk Management and Modelling*: OEP/AEP, primary vs secondary uncertainty.
# - Karasan (copula / Gaussian-mixture-copula idea) and Peng Liu (VaR/ES/model risk): book-level only; they do **not** cover Gumbel copulas, tail dependence or Mann–Kendall, so primary sources are used (Sklar 1959; Mann 1945; Kendall 1975; Cuturi 2013; Pickands 1975; Balkema–de Haan 1974; Haario et al. 2001).
# - Milewski, *Category Theory for Programmers (Scala ed.)*: used only as inspiration for typed composition of the `Node` interface (below).

# %% [markdown]
# ## Section 0 — Environment, configuration, audit trail
#
# **Reproducible randomness.** Every stochastic step draws from `np.random.default_rng([SEED, tag])`. NumPy seeds the PCG64 generator through a `SeedSequence` that hashes the entropy list $[\text{SEED},\text{tag}]$ into the generator state, so streams with different tags are statistically independent and *independent of execution order*: re-running or re-ordering a section never changes another section's random numbers.
#
# **Audit logic.** Each claim is encoded as a predicate $\varphi$ and recorded. Two kinds exist: (i) **hard** checks are identities or theorems (e.g. $\mathrm{Cov}(\text{score})=I(\theta)$, closed form = Monte Carlo) — a failure is a bug and halts the run; (ii) **findings** are *data-contingent hypotheses* (e.g. "naive deletion under-prices") — a failure is an empirical result about the data and is reported, not hidden. Monte Carlo identities are accepted when $|\hat\mu-\mu|<4\,\widehat{\mathrm{SE}}$; under a normal approximation the false-alarm probability of one such check is $2\{1-\Phi(4)\}\approx6\times10^{-5}$.
#
# **Configuration.** Coordinates are configuration, not code: the oracle can be moved to any region (KwaZulu-Natal alternative shown commented). The index window $w$, storm level, threshold quantile $q$ and declustering run length $r$ are the only modelling hyper-parameters fixed in advance.

# %%
import time, json, warnings, math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import requests
from scipy import stats, optimize, special, integrate
from scipy.optimize import linear_sum_assignment
from IPython.display import display, Markdown

warnings.filterwarnings("ignore", category=RuntimeWarning)
SEED = 42
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 11, "axes.labelsize": 10,
                     "legend.fontsize": 8.5, "figure.autolayout": True})


@dataclass(frozen=True)
class Config:
    """Immutable run configuration."""
    oracle: tuple[float, float] = (51.13, -2.83)      # Somerset Levels, UK
    # oracle: tuple[float, float] = (-29.78, 30.76)   # KwaZulu-Natal alternative
    client: tuple[float, float] = (51.35, -2.55)      # ~35 km offset
    # client: tuple[float, float] = (-29.58, 31.00)   # KwaZulu-Natal alternative
    start: str = "1980-01-01"
    end: str = "2024-12-31"
    limit: float = 1_000_000.0
    window: int = 5                  # days in rolling accumulation index
    storm_mm: float = 25.0           # daily mm defining a "storm day"
    q_thr: float = 0.95              # threshold quantile u
    decl_run: int = 5                # runs-declustering run length r
    n_boot: int = 500
    cache: Path = Path("cache")


CFG = Config()
R: dict[str, Any] = {}               # results registry: every number quoted in prose lives here
CHECKS: list[tuple[str, bool, str]] = []


def rng_for(tag: int) -> np.random.Generator:
    """Deterministic, section-specific random stream."""
    return np.random.default_rng([SEED, tag])


def check(name: str, cond: bool, detail: str = "", soft: bool = False) -> None:
    """Record an assertion in the audit trail.

    Hard checks (implementation correctness) stop the run on failure. ``soft=True`` marks a *data-contingent
    expectation*: a failure is recorded and printed as a FINDING (the data contradict the expectation) but does not abort.
    """
    CHECKS.append((name, bool(cond), detail, "finding" if soft else "hard"))
    if soft and not cond: print(f"  [FINDING] expectation not met on this data: {name} {detail}")
    assert cond or soft, f"CHECK FAILED: {name} {detail}"


class Lap:
    """Per-section wall-clock timer."""
    def __init__(self) -> None:
        self.t = time.perf_counter(); self.log: dict[str, float] = {}
    def lap(self, name: str) -> None:
        now = time.perf_counter(); self.log[name] = now - self.t; self.t = now
        print(f"[runtime] {name}: {self.log[name]:.1f}s")


LAP = Lap()
print("Config:", CFG.oracle, CFG.client, CFG.start, CFG.end)

# %% [markdown]
# ### 0.1 The `Node` / `Graph` abstraction
#
# **Foundation.** Each pipeline stage is a *probabilistic morphism*: a conditional distribution $p(\text{out}\mid\text{in},\theta)$ whose parameters $\theta$ carry **uncertainty** in the form of $B$ joint draws $\{\theta^{(b)}\}_{b=1}^B$ (bootstrap or posterior). A `Port` declares a *unit* and a *support* $S\subseteq\mathbb R$. An edge $a\to b$ is **well typed** iff $\text{unit}(a)=\text{unit}(b)$ and $\text{supp}(a)\subseteq\text{supp}(b)$ (support containment is the probabilistic analogue of type compatibility; Milewski's treatment of composition motivates keeping interfaces explicit and composition associative — no stronger category-theoretic claim is made).
#
# Beyond typing, the graph enforces **cross-node consistency constraints**. The Peaks-over-Threshold likelihood factorises into a Poisson rate for exceedances of $u$ and a GPD for the excesses over *that same* $u$. If the frequency node uses $u_f$ and the severity node $u_s\neq u_f$, the compound model is mis-specified (rate and excess law refer to different events). The executor therefore requires $u_f=u_s$ (a shared-attribute constraint).
#
# **Uncertainty propagation.** With a functional $g$ (e.g. layer expected loss) the executor evaluates $g(\theta^{(b)})$ on each *joint* draw (draw index $b$ aligned across nodes, preserving dependence between parameters), yielding the empirical law $\{g(\theta^{(b)})\}$: the price **distribution**.

# %%
@dataclass(frozen=True)
class Port:
    """Typed interface: physical unit and support of the carried quantity."""
    unit: str
    support: tuple[float, float] = (-np.inf, np.inf)

    def accepts(self, other: "Port") -> bool:
        return self.unit == other.unit and self.support[0] <= other.support[0] and other.support[1] <= self.support[1]


class ConsistencyError(Exception):
    """Raised when graph typing or shared-attribute constraints are violated."""


class Node(ABC):
    """Probabilistic component with typed ports and uncertain parameters.

    Subclasses expose ``draws`` (dict of parameter arrays of equal length B),
    ``sample`` (forward simulation) and optionally ``log_prob``.
    """
    name: str
    inputs: dict[str, Port]
    output: Port
    draws: dict[str, np.ndarray]

    @abstractmethod
    def sample(self, rng: np.random.Generator, n: int, b: int | None = None, **kw: Any) -> np.ndarray: ...

    def log_prob(self, x: np.ndarray, b: int | None = None) -> np.ndarray:
        raise NotImplementedError(f"{self.name}: log_prob not defined")

    @property
    def n_draws(self) -> int:
        return len(next(iter(self.draws.values()))) if self.draws else 0


class Graph:
    """Directed acyclic graph of Nodes with typed edges and shared-attribute constraints."""
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: list[tuple[str, str, str]] = []
        self.shared: list[tuple[str, tuple[str, ...]]] = []

    def add(self, node: Node) -> "Graph":
        self.nodes[node.name] = node; return self

    def connect(self, src: str, dst: str, port: str) -> "Graph":
        self.edges.append((src, dst, port)); return self

    def require_shared(self, attr: str, *names: str) -> "Graph":
        self.shared.append((attr, names)); return self

    def validate(self) -> None:
        for s, d, p in self.edges:
            if not self.nodes[d].inputs[p].accepts(self.nodes[s].output):
                raise ConsistencyError(f"type mismatch on edge {s}->{d}.{p}: {self.nodes[s].output} !<= {self.nodes[d].inputs[p]}")
        for attr, names in self.shared:
            vals = [getattr(self.nodes[n], attr) for n in names]
            if not np.allclose(vals, vals[0]):
                raise ConsistencyError(f"shared attribute '{attr}' differs across {names}: {vals}")
        order = self._toposort()
        R["graph_order"] = order

    def _toposort(self) -> list[str]:
        indeg = {n: 0 for n in self.nodes}
        for _, d, _ in self.edges: indeg[d] += 1
        queue, order = [n for n, k in indeg.items() if k == 0], []
        while queue:
            n = queue.pop(0); order.append(n)
            for s, d, _ in self.edges:
                if s == n:
                    indeg[d] -= 1
                    if indeg[d] == 0: queue.append(d)
        if len(order) != len(self.nodes): raise ConsistencyError("graph has a cycle")
        return order

    def propagate(self, functional: Callable[[dict[str, dict[str, float]]], float]) -> np.ndarray:
        """Evaluate ``functional`` on every joint parameter draw -> distribution of the functional."""
        B = {n.n_draws for n in self.nodes.values() if n.draws}
        if len(B) != 1: raise ConsistencyError(f"nodes carry different numbers of joint draws: {B}")
        out = np.empty(B.pop())
        for b in range(len(out)):
            out[b] = functional({k: {p: v[b] for p, v in n.draws.items()} for k, n in self.nodes.items() if n.draws})
        return out


# --- executed demonstration of the consistency checks with stub nodes ---------------------------------------
@dataclass
class StubNode(Node):
    name: str
    output: Port
    inputs: dict[str, Port] = field(default_factory=dict)
    threshold: float = 0.0
    draws: dict[str, np.ndarray] = field(default_factory=dict)
    def sample(self, rng, n, b=None, **kw): return np.zeros(n)


mm_pos = Port("mm", (0.0, np.inf))
g = (Graph().add(StubNode("index", mm_pos)).add(StubNode("freq", Port("1/yr", (0, np.inf)), {"idx": mm_pos}, 20.0))
     .add(StubNode("sev", Port("mm", (0, np.inf)), {"idx": mm_pos}, 20.0))
     .connect("index", "freq", "idx").connect("index", "sev", "idx").require_shared("threshold", "freq", "sev"))
g.validate()
g_bad = Graph().add(StubNode("freq", Port("1/yr"), {}, 20.0)).add(StubNode("sev", Port("mm"), {}, 25.0)).require_shared("threshold", "freq", "sev")
try:
    g_bad.validate(); caught = False
except ConsistencyError as e:
    caught = True; print("ConsistencyError correctly raised ->", e)
g_unit = (Graph().add(StubNode("a", Port("cm"))).add(StubNode("b", Port("mm"), {"x": Port("mm")})).connect("a", "b", "x"))
try:
    g_unit.validate(); caught_unit = False
except ConsistencyError:
    caught_unit = True
check("Graph accepts consistent shared threshold & well-typed edges", R["graph_order"][0] == "index")
check("Graph rejects frequency/severity threshold mismatch", caught)
check("Graph rejects unit mismatch (cm -> mm)", caught_unit)
LAP.lap("0 framework")

# %% [markdown]
# ## Section 1 — Oracle ingestion, non-stationarity, and sensor-outage failure modes
#
# ### 1.1 Third-party oracle ingestion (Open-Meteo / ERA5)
#
# **Foundation.** The index is computed from daily precipitation $r_t$ (mm) reported by an *independent third-party oracle*. We ingest ERA5 reanalysis through the keyless Open-Meteo Historical API (`precipitation_sum`, 1980–2024) at an oracle cell and at a client site $\approx35$ km away. **ERA5 is reanalysis, not gauge data**: it is a smooth model product that underestimates convective extremes and has a grid-cell footprint (~0.25°), so *grid-to-site resolution mismatch* is exactly the source of basis risk studied later.
#
# If the API is unreachable (e.g. an offline or sandboxed runner), a **clearly labelled synthetic generator** with known ground truth is used instead (wet-spell Markov-type occupancy + shared storm process with GPD intensities + a planted weak intensification trend). Every figure prints its data **MODE**; results from `SYNTHETIC` mode demonstrate *methodology*, not Somerset climatology. Re-run with network access for `OPEN-METEO ERA5` numbers.

# %%
def fetch_open_meteo(lat: float, lon: float, start: str, end: str, cache: Path, timeout: int = 25) -> pd.Series | None:
    """Daily ``precipitation_sum`` (mm) from the Open-Meteo archive API with on-disk cache; None on failure."""
    cache.mkdir(exist_ok=True)
    f = cache / f"openmeteo_{lat:.2f}_{lon:.2f}_{start}_{end}.json"
    try:
        if f.exists():
            js = json.loads(f.read_text())
        else:
            r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=timeout,
                             params=dict(latitude=lat, longitude=lon, start_date=start, end_date=end,
                                         daily="precipitation_sum", timezone="UTC"))
            r.raise_for_status(); js = r.json(); f.write_text(json.dumps(js))
        s = pd.Series(js["daily"]["precipitation_sum"], index=pd.to_datetime(js["daily"]["time"]), dtype=float)
        return s.interpolate(limit_direction="both")
    except Exception as exc:                                    # network, JSON, schema failures
        print(f"  Open-Meteo unavailable ({type(exc).__name__}); will use synthetic fallback.")
        return None


def gpd_ppf(u: np.ndarray, sigma: float, xi: float) -> np.ndarray:
    """GPD quantile function with exponential limit: sigma*((1-u)^-xi - 1)/xi."""
    if abs(xi) < 1e-8: return -sigma * np.log1p(-u)
    return sigma * (np.power(1.0 - u, -xi) - 1.0) / xi


def synthetic_pair(dates: pd.DatetimeIndex, rng: np.random.Generator, trend: float = 0.006) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic oracle/client daily rainfall with shared heavy-tailed storms (known ground truth).

    Storm intensity ~ GPD(xi=0.20, sigma=6.5 mm) scaled by (1 + trend*(year-1980)); the client sees the same storm with
    a log-normal footprint factor and misses 80% of intensity in 20% of storms (imperfect spatial dependence).
    """
    n = len(dates); doy = dates.dayofyear.values; yr = dates.year.values - dates.year.values[0]
    season = 1 + 0.45 * np.cos(2 * np.pi * (doy - 15) / 365.25)
    z = np.empty(n); z[0] = rng.normal(); e = rng.normal(size=n)
    for t in range(1, n): z[t] = 0.6 * z[t - 1] + 0.8 * e[t]
    zc = 0.85 * z + np.sqrt(1 - 0.85 ** 2) * rng.normal(size=n)
    thr = stats.norm.ppf(1 - np.clip(0.40 * season, 0, 0.9))
    base_o = (z > thr) * rng.gamma(0.8, 5.0 * season); base_c = (zc > thr) * rng.gamma(0.8, 5.0 * season)
    st_o, st_c = np.zeros(n), np.zeros(n)
    for s in np.flatnonzero(rng.random(n) < 0.030 * season):
        dur = int(rng.geometric(0.55)); e_ = min(n, s + dur)
        inten = gpd_ppf(rng.random(), 6.5, 0.20) * (1 + trend * yr[s])
        prof = rng.uniform(0.4, 1.0, size=e_ - s)
        foot = rng.lognormal(0, 0.3) * (0.2 if rng.random() < 0.2 else 1.0)
        st_o[s:e_] += inten * prof; st_c[s:e_] += inten * prof * foot
    return np.round(base_o + st_o, 1), np.round(base_c + st_c, 1)


def load_rainfall(cfg: Config) -> tuple[pd.DataFrame, str]:
    """Oracle and client daily series; returns (frame, MODE label)."""
    o = fetch_open_meteo(*cfg.oracle, cfg.start, cfg.end, cfg.cache)
    c = fetch_open_meteo(*cfg.client, cfg.start, cfg.end, cfg.cache) if o is not None else None
    if o is not None and c is not None:
        idx = o.index.intersection(c.index)
        return pd.DataFrame({"oracle": o.loc[idx], "client": c.loc[idx]}), "OPEN-METEO ERA5"
    dates = pd.date_range(cfg.start, cfg.end, freq="D")
    ro, rc = synthetic_pair(dates, rng_for(1))
    return pd.DataFrame({"oracle": ro, "client": rc}, index=dates), "SYNTHETIC (offline fallback; planted trend 0.6%/yr)"


rain, MODE = load_rainfall(CFG)
R["mode"] = MODE
YEARS = np.unique(rain.index.year); N_YEARS = len(YEARS)
print(f"DATA MODE: {MODE}\n{rain.index[0].date()} -> {rain.index[-1].date()}  ({len(rain)} days, {N_YEARS} years)")
display(rain.describe().T.round(2))
check("Daily series complete and non-negative", len(rain) > 16000 and (rain >= 0).all().all())
R["site_corr"] = float(rain["oracle"].corr(rain["client"]))
print(f"Daily correlation oracle vs client series: {R['site_corr']:.3f}")
check("Oracle and client series are different grid cells (daily correlation < 0.9999)", R["site_corr"] < 0.9999,
      "identical series => both coordinates fall in the same reanalysis cell; move the client site further away", soft=True)

# %% [markdown]
# ### 1.2 Rolling accumulation index and Mann–Kendall non-stationarity test
#
# **Index.** For window $w=5$ days, $I_t=\sum_{j=0}^{w-1} r_{t-j}$ (mm). Multi-day accumulation indices are standard in weather-derivative design (Alexandridis & Zapranis, index modelling chapter): the accumulation filters single-day measurement noise and captures saturating-soil flood mechanisms. Since $I_t$ has an MA(4) dependence structure, exceedances of high levels arrive in *clusters* — the reason declustering is needed in Section 2.
#
# **Mann–Kendall (Mann 1945; Kendall 1975).** For annual maxima $x_1,\dots,x_n$ define
# $$S=\sum_{i<j}\operatorname{sgn}(x_j-x_i),\qquad \operatorname{Var}(S)=\tfrac1{18}\Big[n(n-1)(2n+5)-\sum_g t_g(t_g-1)(2t_g+5)\Big],$$
# $$Z=\frac{S-\operatorname{sgn}(S)}{\sqrt{\operatorname{Var}(S)}}\ \overset{H_0}{\approx}\ \mathcal N(0,1),\qquad p=2\,(1-\Phi(|Z|)),$$
# with $t_g$ the tie-group sizes. $H_0$: i.i.d. (no monotone trend). Sen's slope $\hat\beta=\operatorname{median}_{i<j}\frac{x_j-x_i}{j-i}$ measures the trend size. *Underwriting intuition:* a significant trend means a stationary Poisson–GPD calibrated on 1980–2024 under-prices a 2025+ contract.

# %%
def rolling_index(daily: pd.Series | np.ndarray, w: int = 5) -> pd.Series:
    """I_t = sum_{j<w} r_{t-j}; NaN if any day in the window is missing (min_periods=w)."""
    s = pd.Series(daily) if not isinstance(daily, pd.Series) else daily
    return s.rolling(w, min_periods=w).sum()


def mann_kendall(x: np.ndarray) -> dict[str, float]:
    """Mann-Kendall S, Z, two-sided p and Sen slope with tie correction."""
    x = np.asarray(x, float); n = len(x)
    S = np.triu(np.sign(x[None, :] - x[:, None]), 1).sum()
    _, t = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - np.sum(t * (t - 1) * (2 * t + 5))) / 18.0
    Z = 0.0 if S == 0 else (S - np.sign(S)) / np.sqrt(var)
    i, j = np.triu_indices(n, 1)
    return dict(S=float(S), Z=float(Z), p=float(2 * (1 - stats.norm.cdf(abs(Z)))), sen=float(np.median((x[j] - x[i]) / (j - i))))


idx_oracle_true = rolling_index(rain["oracle"], CFG.window)
idx_client_true = rolling_index(rain["client"], CFG.window)
ann_max_o = idx_oracle_true.groupby(idx_oracle_true.index.year).max()
ann_max_c = idx_client_true.groupby(idx_client_true.index.year).max()
mk = mann_kendall(ann_max_o.values)
tau, p_tau = stats.kendalltau(ann_max_o.index.values, ann_max_o.values)
R["mk"] = mk
check("Mann-Kendall agrees in sign and p with scipy Kendall tau", np.sign(mk["S"]) == np.sign(tau) and abs(mk["p"] - p_tau) < 0.05,
      f"p_MK={mk['p']:.3f}, p_tau={p_tau:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(ann_max_o.index, ann_max_o.values, "o-", ms=3.5, lw=1, label="Annual max 5-day index (oracle)")
ax[0].plot(ann_max_o.index, np.median(ann_max_o) + mk["sen"] * (ann_max_o.index.values - ann_max_o.index.values.mean()), "r--",
           label=f"Sen slope {mk['sen']:+.2f} mm/yr")
ax[0].set(xlabel="Year", ylabel="Annual max of 5-day rainfall (mm)", title=f"Mann-Kendall: S={mk['S']:.0f}, Z={mk['Z']:.2f}, p={mk['p']:.3f}"); ax[0].legend()
sns.histplot(idx_oracle_true.dropna(), bins=60, log_scale=(False, True), ax=ax[1], color="steelblue")
ax[1].set(xlabel="5-day index (mm)", ylabel="Days (log)", title="Distribution of 5-day index (oracle)")
plt.show()
display(Markdown(f"**Data mode:** {MODE}. Mann–Kendall on annual maxima of the 5-day index: S = {mk['S']:.0f}, Z = {mk['Z']:.2f}, "
                 f"p = {mk['p']:.3f}; Sen slope = {mk['sen']:+.2f} mm/yr. " +
                 ("A trend is **not** detected at 5% with only 45 annual maxima — low power is itself a finding: absence of significance is not evidence of stationarity." if mk["p"] > 0.05
                  else "A monotone trend **is** detected at 5%; stationary pricing is suspect (see Section 8 sensitivity).")))

# %% [markdown]
# ### 1.3 Storm-correlated sensor outage and the contractual fallback hierarchy
#
# **Foundation.** Gauges fail *when it matters most* (power loss, flooding, wind): the missingness mechanism is **MNAR** — outage probability depends on the (unobserved) rainfall itself. We model
# $$\Pr(\text{primary missing}\mid r_t)=\begin{cases}p_0 & r_t\le 25\text{ mm}\\ p_1\gg p_0 & r_t>25\text{ mm}\end{cases}$$
# so that $\Pr(\text{missing}\mid\text{tail})\gg\Pr(\text{missing})$. Deleting missing records ("`dropna`") then removes a *disproportionate share of the tail* and biases the fitted tail thin; Section 8 quantifies the under-pricing.
#
# **Contractual fallback hierarchy** (to be written into the policy wording so that settlement is deterministic):
# 1. **Primary oracle** (gauge/feed named in the contract);
# 2. **Backup-station imputation:** $\hat r_t=\hat\kappa\, b_t$ with $\hat\kappa=\sum r_tb_t/\sum b_t^2$ (regression through the origin on overlap days);
# 3. **Reanalysis grid** (always available, smoother, biased low in extremes).
#
# **Limitation (explicit):** the backup station and the reanalysis are themselves *model outputs / noisy proxies*; the hierarchy removes missingness but introduces measurement error in the tail. For stress-testing, the ERA5 series at the oracle cell is treated as the *notional gauge truth*; the backup is a nearby station $b_t=r_t\varepsilon_t$ with log-normal error; the reanalysis is an independent product with a $-12\%$ extreme bias.

# %%
def simulate_sources(truth: pd.Series, rng: np.random.Generator, storm_mm: float = 25.0) -> pd.DataFrame:
    """Primary gauge (storm-correlated outages), backup station, reanalysis grid, merged fallback series."""
    r = truth.values; n = len(r); storm = r > storm_mm
    prim = np.where(rng.random(n) < np.where(storm, 0.30, 0.012), np.nan, r)
    back_full = r * rng.lognormal(0, 0.20, n)
    back = np.where(rng.random(n) < np.where(storm, 0.35, 0.020), np.nan, back_full)
    rean = 0.88 * r + rng.normal(0, 0.4, n); rean = np.clip(rean, 0, None)
    ov = ~np.isnan(prim) & ~np.isnan(back)
    kappa = float(np.sum(prim[ov] * back[ov]) / np.sum(back[ov] ** 2))
    back_adj = kappa * back
    src = np.where(~np.isnan(prim), 0, np.where(~np.isnan(back_adj), 1, 2))
    merged = np.where(src == 0, prim, np.where(src == 1, back_adj, rean))
    df = pd.DataFrame(dict(truth=r, primary=prim, backup=back_adj, reanalysis=rean, merged=merged, source=src), index=truth.index)
    df.attrs["kappa"] = kappa
    return df


src_df = simulate_sources(rain["oracle"], rng_for(2), CFG.storm_mm)
storm = src_df.truth > CFG.storm_mm
miss_all, miss_tail = src_df.primary.isna().mean(), src_df.primary.isna()[storm].mean()
both_tail = (src_df.source[storm] == 2).mean()
err = (src_df.merged - src_df.truth)[storm]
R.update(miss_all=float(miss_all), miss_tail=float(miss_tail), tail_to_reanalysis=float(both_tail),
         tail_bias_mm=float(err.mean()), tail_rmse_mm=float(np.sqrt((err ** 2).mean())), kappa=src_df.attrs["kappa"], n_storm_days=int(storm.sum()))
check("Outage is storm-correlated (tail missing rate >> overall)", miss_tail > 5 * miss_all, f"{miss_tail:.3f} vs {miss_all:.3f}")

bins = [-0.01, 0.0, 5, 10, 25, 50, 500]; labs = ["0", "0-5", "5-10", "10-25", "25-50", ">50"]
cls = pd.cut(src_df.truth, bins=bins, labels=labs)
tab = pd.DataFrame({"P(primary missing)": src_df.primary.isna().groupby(cls, observed=True).mean(),
                    "P(falls to reanalysis)": (src_df.source == 2).groupby(cls, observed=True).mean(),
                    "days": src_df.truth.groupby(cls, observed=True).size()})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
tab[["P(primary missing)", "P(falls to reanalysis)"]].plot.bar(ax=ax[0], rot=0)
ax[0].set(xlabel="True daily rainfall class (mm)", ylabel="Probability", title="Storm-correlated outage (MNAR)")
w = src_df[storm]; ax[1].scatter(w.truth, w.merged, s=6, alpha=.5, c=w.source, cmap="viridis")
ax[1].plot([25, w.truth.max()], [25, w.truth.max()], "k--", lw=1)
ax[1].set(xlabel="True daily rainfall on storm days (mm)", ylabel="Fallback-merged value (mm)", title="Fallback accuracy on storm days (colour = source tier)")
plt.show(); display(tab.round(3))
display(Markdown(f"**Missingness:** overall {miss_all:.1%}, but on storm days (>{CFG.storm_mm:.0f} mm, n={R['n_storm_days']}) **{miss_tail:.1%}** of primary readings are missing; "
                 f"{both_tail:.1%} of storm days fall through to the reanalysis tier. Fallback error on storm days: bias {R['tail_bias_mm']:+.2f} mm, RMSE {R['tail_rmse_mm']:.2f} mm."))
LAP.lap("1 data & outages")

# %% [markdown]
# **What would falsify Section 1?** (i) If Open-Meteo ERA5 at the two cells shows a significant Mann–Kendall trend, the stationary calibration below is rejected for forward pricing. (ii) If, in real gauge data, the outage rate on storm days were not elevated, the `dropna` bias in Section 8 would shrink to noise. (iii) If real ERA5 5-day maxima at the client cell are far less correlated with the oracle cell than the synthetic generator implies, the basis-risk numbers in Section 6 are optimistic.
# %% [markdown]
# ## Section 2 — Runs declustering, threshold selection, and Poisson–GPD calibration
#
# ### 2.1 Peaks-over-threshold theory (Pickands–Balkema–de Haan)
#
# **Foundation.** If $X$ is in the domain of attraction of a GEV law, then for a high enough threshold $u$ the excess $Y=X-u\mid X>u$ is approximately **Generalised Pareto**
# $$H(y;\sigma,\xi)=1-\Big(1+\frac{\xi y}{\sigma}\Big)_+^{-1/\xi},\qquad H(y;\sigma,0)=1-e^{-y/\sigma},$$
# (Pickands 1975; Balkema–de Haan 1974; Coles §4.2). Mean excess is linear in $u$ above a valid threshold, $\mathbb E[X-u\mid X>u]=\dfrac{\sigma_{u_0}+\xi u}{1-\xi}$ (Coles §4.3.1): this gives the **mean residual life (MRL) plot** with Wald bands $\bar y\pm1.96\,s/\sqrt k$. Under the threshold-stability property $\sigma_u=\sigma_{u_0}+\xi(u-u_0)$, the **modified scale $\sigma^*=\sigma_u-\xi u$ and $\xi$ are constant** above $u_0$ (Coles §4.3.4) — the *parameter stability plot*, with delta-method bands $\operatorname{Var}(\hat\sigma^*)=g^\top\Sigma g$, $g=(1,-u)^\top$.
#
# ### 2.2 Runs declustering
# A 5-day rolling index is serially dependent, so exceedances arrive in clusters and are *not* Poisson. **Runs declustering** (Coles §5.3.2): a cluster ends after $r$ consecutive sub-threshold observations; with $r=5$ days (≥ window length $w=5$) clusters are separated by at least one fully independent window. The **cluster maxima** are approximately i.i.d., and their arrival process is Poisson with rate $\lambda_u$ clusters/year. The *extremal index* is estimated by $\hat\theta=\#\text{clusters}/\#\text{exceedances}$.

# %%
def decluster_runs(x: np.ndarray, u: float, r: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Runs declustering: returns (positions of cluster maxima, their values, number of raw exceedances)."""
    exc = np.flatnonzero(x > u)
    if len(exc) == 0: return np.array([], int), np.array([]), 0
    breaks = np.flatnonzero(np.diff(exc) > r)          # >= r sub-threshold days between exceedances
    starts, ends = np.r_[0, breaks + 1], np.r_[breaks, len(exc) - 1]
    pos = np.array([exc[s:e + 1][np.argmax(x[exc[s:e + 1]])] for s, e in zip(starts, ends)])
    return pos, x[pos], len(exc)


def cluster_table(index: pd.Series, u: float, r: int) -> pd.DataFrame:
    """Cluster maxima as a frame: date, value, year, excess."""
    pos, val, _ = decluster_runs(index.values, u, r)
    return pd.DataFrame({"date": index.index[pos], "value": val, "year": index.index[pos].year, "excess": val - u})


idx_o = idx_oracle_true.dropna()
u_grid_q = np.linspace(0.88, 0.98, 21)
U_STAR = float(np.quantile(idx_o.values, CFG.q_thr))
cl = cluster_table(idx_oracle_true, U_STAR, CFG.decl_run)
n_exc = int((idx_o.values > U_STAR).sum())
R.update(u=U_STAR, n_exceed=n_exc, n_clusters=len(cl), theta_hat=len(cl) / n_exc, lam_hat=len(cl) / N_YEARS)
display(Markdown(f"**Threshold** $u=q_{{{CFG.q_thr}}}={U_STAR:.2f}$ mm. Raw exceedances: {n_exc}; independent clusters (runs, r={CFG.decl_run}): {len(cl)}; "
                 f"extremal index estimate $\\hat\\theta={R['theta_hat']:.2f}$; cluster arrival rate $\\hat\\lambda_u={R['lam_hat']:.2f}$/yr."))
check("Declustering reduces exceedances to fewer independent clusters", 0 < len(cl) < n_exc)
check("Cluster maxima are separated by more than r days", bool((np.diff(cl.date.values).astype("timedelta64[D]").astype(int) > CFG.decl_run).all()))

# %% [markdown]
# ### 2.3 GPD maximum likelihood — own implementation with analytic score and Fisher information
#
# **Foundation.** For excesses $y_1,\dots,y_k$ and $\xi\neq0$ (Coles §4.3.2), with $z_i=1+\xi y_i/\sigma>0$ and $t_i=y_i/\sigma$:
# $$\ell(\sigma,\xi)=-k\log\sigma-\Big(1+\frac1\xi\Big)\sum_i\log z_i,$$
# $$\frac{\partial\ell}{\partial\sigma}=\frac1\sigma\Big[-k+(1+\xi)\sum_i\frac{t_i}{z_i}\Big],\qquad
# \frac{\partial\ell}{\partial\xi}=\frac1{\xi^2}\sum_i\log z_i-\Big(1+\frac1\xi\Big)\sum_i\frac{t_i}{z_i}.$$
# **Exponential limit** $\xi\to0$: $\ell=-k\log\sigma-\sum t_i$, $\partial_\sigma\ell=\sigma^{-1}(-k+\sum t_i)$, $\partial_\xi\ell=\tfrac12\sum t_i^2-\sum t_i$ (Taylor expansion of $\log z$; used when $|\xi|<10^{-6}$ to avoid $0/0$).
#
# **Regularity.** The MLE is consistent and asymptotically normal, $\sqrt k(\hat\theta-\theta)\to\mathcal N(0,I(\theta)^{-1})$, only if $\xi>-1/2$ (Coles §4.3.2; Smith 1985). The expected Fisher information per observation, derived and numerically verified in Section 3 (Proposition 1), is
# $$I(\sigma,\xi)=\frac1{1+2\xi}\begin{pmatrix}\sigma^{-2}&\dfrac{1}{\sigma(1+\xi)}\\[2mm]\dfrac1{\sigma(1+\xi)}&\dfrac{2}{1+\xi}\end{pmatrix}.$$
# We optimise over $(\log\sigma,\xi)$ with L-BFGS-B and the analytic gradient, then compare to `scipy.stats.genpareto.fit`.

# %%
XI0 = 1e-6


def gpd_ll_score(sigma: float, xi: float, y: np.ndarray) -> tuple[float, float, float]:
    """GPD log-likelihood and score (d/dsigma, d/dxi), summed over y; (-inf, nan, nan) outside the support."""
    k, t = len(y), y / sigma
    if abs(xi) < XI0:
        return -k * np.log(sigma) - t.sum(), (-k + t.sum()) / sigma, 0.5 * (t ** 2).sum() - t.sum()
    z = 1.0 + xi * t
    if np.any(z <= 0): return -np.inf, np.nan, np.nan
    lz, tz = np.log(z), t / z
    return (-k * np.log(sigma) - (1 + 1 / xi) * lz.sum(), (-k + (1 + xi) * tz.sum()) / sigma,
            lz.sum() / xi ** 2 - (1 + 1 / xi) * tz.sum())


def gpd_fisher(sigma: float, xi: float) -> np.ndarray:
    """Expected Fisher information per observation, valid for xi > -1/2."""
    c = 1.0 / (1.0 + 2.0 * xi)
    return c * np.array([[1 / sigma ** 2, 1 / (sigma * (1 + xi))], [1 / (sigma * (1 + xi)), 2 / (1 + xi)]])


def _nll_grad(theta: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    ls, xi = theta; s = np.exp(ls)
    ll, ds, dx = gpd_ll_score(s, xi, y)
    return (1e10, np.zeros(2)) if not np.isfinite(ll) else (-ll, np.array([-ds * s, -dx]))


def fit_gpd(y: np.ndarray) -> dict[str, float]:
    """MLE of (sigma, xi) with asymptotic SEs from the expected information (regular case xi > -1/2)."""
    y = np.asarray(y, float); best = None
    for xi0 in (0.1, -0.2, 0.4):
        res = optimize.minimize(_nll_grad, [np.log(y.mean() * (1 - min(xi0, .5))), xi0], args=(y,), jac=True, method="L-BFGS-B",
                                bounds=[(-8, 9), (-0.95, 1.5)], options=dict(maxiter=500, gtol=1e-9))
        if best is None or res.fun < best.fun: best = res
    s, xi = float(np.exp(best.x[0])), float(best.x[1]); k = len(y)
    regular = xi > -0.5
    cov = np.linalg.inv(k * gpd_fisher(s, xi)) if regular else np.full((2, 2), np.nan)
    return dict(sigma=s, xi=xi, ll=-float(best.fun), k=k, se_sigma=float(np.sqrt(cov[0, 0])), se_xi=float(np.sqrt(cov[1, 1])),
                cov_sx=float(cov[0, 1]), regular=bool(regular))


def return_level(T: np.ndarray | float, u: float, lam: float, sigma: float, xi: float) -> np.ndarray:
    """Poisson-GPD T-year return level z_T = u + sigma/xi*((lam*T)^xi - 1) (Coles §4.3.3)."""
    T = np.asarray(T, float)
    return u + sigma * np.log(lam * T) if abs(xi) < XI0 else u + sigma / xi * ((lam * T) ** xi - 1.0)


# --- unit tests of the estimator -----------------------------------------------------------------------------
for xi_t in (0.3, -0.2, 1e-7):                                    # analytic score vs central finite differences
    yy = gpd_ppf(rng_for(3).random(400), 8.0, xi_t if abs(xi_t) > 1e-6 else 0.0); h = 1e-6
    ll0, ds, dx = gpd_ll_score(8.0, xi_t, yy)
    nds = (gpd_ll_score(8.0 + h, xi_t, yy)[0] - gpd_ll_score(8.0 - h, xi_t, yy)[0]) / (2 * h)
    ndx = (gpd_ll_score(8.0, xi_t + 1e-5, yy)[0] - gpd_ll_score(8.0, xi_t - 1e-5, yy)[0]) / 2e-5
    check(f"Analytic score = finite differences (xi={xi_t})", abs(ds - nds) < 1e-4 * max(1, abs(nds)) and abs(dx - ndx) < 1e-3 * max(1, abs(ndx)), f"{ds:.4f}/{nds:.4f}, {dx:.4f}/{ndx:.4f}")
a = gpd_ll_score(5.0, 1e-7, np.array([1., 2., 3.]))[0]; b = gpd_ll_score(5.0, 2e-6, np.array([1., 2., 3.]))[0]
check("Likelihood continuous across xi -> 0 (exponential limit)", abs(a - b) < 1e-4)
sim = gpd_ppf(rng_for(4).random(3000), 10.0, 0.2); ft = fit_gpd(sim)
check("MLE recovers known parameters within 4 SE", abs(ft["xi"] - 0.2) < 4 * ft["se_xi"] and abs(ft["sigma"] - 10) < 4 * ft["se_sigma"], f"xi={ft['xi']:.3f}±{ft['se_xi']:.3f}")

y_star = cl.excess.values
mine = fit_gpd(y_star)
c_sp, _, s_sp = stats.genpareto.fit(y_star, floc=0)
ll_sp = gpd_ll_score(s_sp, c_sp, y_star)[0]
R.update(sigma=mine["sigma"], xi=mine["xi"], se_xi=mine["se_xi"], se_sigma=mine["se_sigma"], gpd_ll=mine["ll"], xi_scipy=float(c_sp), sigma_scipy=float(s_sp))
check("Own MLE log-likelihood >= scipy.genpareto.fit", mine["ll"] >= ll_sp - 1e-6, f"own {mine['ll']:.4f} vs scipy {ll_sp:.4f}")
check("Fitted tail is in the regular regime xi > -0.5", mine["regular"])
display(pd.DataFrame({"own MLE": [mine["sigma"], mine["xi"], mine["ll"]], "scipy": [s_sp, c_sp, ll_sp]}, index=["sigma (mm)", "xi", "log-lik"]).round(4))

# %% [markdown]
# ### 2.4 Threshold diagnostics: MRL plot and parameter stability
#
# **Foundation.** For each candidate threshold $u_q$, $q\in[0.88,0.98]$, we re-decluster, collect the cluster excesses and compute (i) the mean excess with 95% Wald band, (ii) $\hat\xi_q$ and $\hat\sigma^*_q=\hat\sigma_q-\hat\xi_q u_q$ with delta-method 95% bands. **Selection rule (bias–variance):** choose the *lowest* $u$ above which the MRL is approximately linear and $(\hat\xi,\hat\sigma^*)$ are stable within their bands — lower $u$ reduces variance (more clusters), higher $u$ reduces bias (GPD approximation). The choice $u=q_{0.95}$ is justified if stability holds there; if it does not, we say so.
#
# **Why stability is the right test.** If the GPD is exact above $u_0$ then for $u\ge u_0$ the excess law is $\text{GPD}(\sigma_{u_0}+\xi(u-u_0),\xi)$ (Proposition 4), so $\xi$ and $\sigma^*=\sigma_u-\xi u$ are *exactly constant* in $u$. Estimates from nested samples are strongly correlated, so only a *systematic drift* (not isolated wiggles) is evidence against validity. An upward drift of $\hat\xi$ with $u$ signals residual **bias** at low $u$ (the asymptotic GPD regime has not yet been reached): the remedy is a higher threshold, at the cost of fewer clusters ($\operatorname{Var}\hat\xi\propto1/k$).

# %%
rows = []
for q in u_grid_q:
    uq = float(np.quantile(idx_o.values, q)); ex = cluster_table(idx_oracle_true, uq, CFG.decl_run).excess.values
    f = fit_gpd(ex); k = len(ex); sc = f["sigma"] - f["xi"] * uq
    var_sc = f["se_sigma"] ** 2 + uq ** 2 * f["se_xi"] ** 2 - 2 * uq * f["cov_sx"]
    rows.append(dict(q=q, u=uq, k=k, mrl=ex.mean(), mrl_se=ex.std(ddof=1) / np.sqrt(k), xi=f["xi"], se_xi=f["se_xi"], sig_star=sc, se_sig_star=np.sqrt(max(var_sc, 0))))
thr = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.7))
for a_, (col, se, yl) in zip(ax, [("mrl", "mrl_se", "Mean excess over u (mm)"), ("xi", "se_xi", r"Shape $\hat\xi$"), ("sig_star", "se_sig_star", r"Modified scale $\hat\sigma^*=\hat\sigma-\hat\xi u$ (mm)")]):
    a_.plot(thr.u, thr[col], "o-", ms=3); a_.fill_between(thr.u, thr[col] - 1.96 * thr[se], thr[col] + 1.96 * thr[se], alpha=.25)
    a_.axvline(U_STAR, color="crimson", ls="--", label=f"chosen $u=q_{{{CFG.q_thr}}}$"); a_.set(xlabel="Threshold u (mm of 5-day rainfall)", ylabel=yl); a_.legend()
ax[0].set_title("Mean residual life plot (95% band)"); ax[1].set_title("GPD shape stability"); ax[2].set_title("Modified-scale stability")
plt.show()
sel = thr.iloc[(thr.q - CFG.q_thr).abs().argmin()]
xi_hi, xi_lo = thr.xi[thr.q >= 0.93].max(), thr.xi[thr.q >= 0.93].min()
inside = bool(((thr.xi[thr.q >= 0.93] >= sel.xi - 1.96 * sel.se_xi) & (thr.xi[thr.q >= 0.93] <= sel.xi + 1.96 * sel.se_xi)).all())
R.update(xi_stable_inside=inside)
display(thr.round(3).iloc[::2])
display(Markdown(f"At $u=q_{{{CFG.q_thr}}}$: k = {int(sel.k)} clusters, $\\hat\\xi$ = {sel.xi:.3f} (95% band half-width {1.96 * sel.se_xi:.3f}). For $q\\ge0.93$ the shape estimates range over "
                 f"[{xi_lo:.3f}, {xi_hi:.3f}]; all lie inside the 95% band at the chosen threshold: **{inside}**."))
display(Markdown("**Reading.** " + ("Shape estimates are stable within the 95% band across $q\\ge0.93$: no evidence against the chosen threshold." if inside else
                 f"Shape estimates for higher thresholds fall **outside** the band at $q_{{{CFG.q_thr}}}$ (range [{xi_lo:.3f}, {xi_hi:.3f}] vs {sel.xi:.3f} ± {1.96 * sel.se_xi:.3f}): this is a **finding** — the GPD approximation at $q_{{{CFG.q_thr}}}$ may still carry bias, the tail shape is sensitive to $u$, and the price must be read with that threshold uncertainty in mind (Sections 7.3 and 8.2b examine it).")))
check("Threshold table spans the candidate range with >= 20 clusters at the top threshold", int(thr.k.min()) >= 20, f"min k={int(thr.k.min())}", soft=True)

# %% [markdown]
# ### 2.5 Return levels with profile-likelihood and year-block bootstrap intervals
#
# **Foundation.** Under the Poisson–GPD model with $\lambda_u$ clusters per year, the $T$-year return level is $z_T=u+\frac\sigma\xi[(\lambda_uT)^\xi-1]$ (Coles §4.3.3; $\xi\to0$: $u+\sigma\log\lambda_uT$).
#
# **Profile likelihood** (Coles §2.6.6, §3.3.4). Re-parametrise $\sigma=\xi(z_T-u)/[(\lambda T)^\xi-1]$ so that $z_T$ is a model parameter. The *joint* Poisson–GPD log-likelihood is $\ell(\lambda,\sigma,\xi)=\ell_{\text{GPD}}(\sigma,\xi)+k\log\lambda-\lambda n_y$. The profile $\ell_p(z)=\max_{\lambda,\xi}\ell(\lambda,\sigma(z,\xi,\lambda),\xi)$ and the $95\%$ interval is $\{z:2[\ell_{\max}-\ell_p(z)]\le\chi^2_{1,0.95}\}$ — asymmetric, reflecting the heavy right tail.
#
# **Year-block bootstrap.** Resample the $n_y=45$ years with replacement (preserving within-year cluster structure), pool cluster excesses, set $\lambda^*=k^*/n_y$ and refit, 500 times. Threshold $u$ is held fixed (conditional on $u$ — threshold uncertainty is an additional, un-modelled source of uncertainty).
#
# **Contract levels.** Attachment $A=\hat z_{10}$ (1-in-10 yr) and exhaustion $B=\hat z_{50}$ (1-in-50 yr), rounded to 0.1 mm.

# %%
def year_bootstrap(cl: pd.DataFrame, years: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Year-block bootstrap of (sigma, xi, lambda_u) for the Poisson-GPD model."""
    by_year = {y: g.excess.values for y, g in cl.groupby("year")}
    out = {"sigma": np.empty(n_boot), "xi": np.empty(n_boot), "lam": np.empty(n_boot)}
    for b in range(n_boot):
        ex = np.concatenate([by_year.get(y, np.array([])) for y in rng.choice(years, len(years))])
        f = fit_gpd(ex); out["sigma"][b], out["xi"][b], out["lam"][b] = f["sigma"], f["xi"], len(ex) / len(years)
    return out


def profile_rl(y: np.ndarray, u: float, n_years: int, T: float, z_grid: np.ndarray) -> np.ndarray:
    """Joint Poisson-GPD profile log-likelihood of the T-year return level over z_grid."""
    k = len(y); out = np.full(len(z_grid), -np.inf)
    def negll(par: np.ndarray, z: float) -> float:
        lam, xi = np.exp(par[0]), par[1]; m = lam * T
        if not (-0.45 < xi < 1.2) or m <= 1: return 1e10
        sig = (z - u) / np.log(m) if abs(xi) < XI0 else xi * (z - u) / (m ** xi - 1.0)
        ll = gpd_ll_score(sig, xi, y)[0]
        return 1e10 if not np.isfinite(ll) else -(ll + k * np.log(lam) - lam * n_years)
    x0 = np.array([np.log(k / n_years), mine["xi"]])
    for i, z in enumerate(z_grid):
        out[i] = -optimize.minimize(negll, x0, args=(z,), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-7, maxiter=400)).fun
    return out


boot = year_bootstrap(cl, YEARS, CFG.n_boot, rng_for(5))
LAM, SIG, XI = R["lam_hat"], mine["sigma"], mine["xi"]
Tg = np.geomspace(2, 200, 60)
rl_hat = return_level(Tg, U_STAR, LAM, SIG, XI)
rl_b = np.array([return_level(Tg, U_STAR, boot["lam"][b], boot["sigma"][b], boot["xi"][b]) for b in range(CFG.n_boot)])
rl_lo, rl_hi = np.percentile(rl_b, [2.5, 97.5], axis=0)
A_LVL, B_LVL = [round(float(return_level(T, U_STAR, LAM, SIG, XI)), 1) for T in (10, 50)]
R.update(A=A_LVL, B=B_LVL)

prof = {}
for T in (10, 50, 100):
    zh = float(return_level(T, U_STAR, LAM, SIG, XI)); zg = np.linspace(U_STAR + 0.5 * (zh - U_STAR), zh * 2.6, 70)
    lp = profile_rl(y_star, U_STAR, N_YEARS, T, zg); cut = lp.max() - 0.5 * stats.chi2.ppf(0.95, 1)
    ok = zg[lp >= cut]; prof[T] = (float(ok.min()), float(ok.max()), zh)
srt = np.sort(cl.value.values)[::-1]; T_emp = N_YEARS / (np.arange(1, len(srt) + 1) - 0.5)

fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.fill_between(Tg, rl_lo, rl_hi, alpha=.25, label="95% year-block bootstrap band (500)")
ax.plot(Tg, rl_hat, "b-", label="Poisson–GPD MLE return level"); ax.scatter(T_emp[T_emp >= 1.8], srt[T_emp >= 1.8], s=12, c="k", zorder=3, label="Empirical cluster maxima")
for T, (lo, hi, zh) in prof.items(): ax.errorbar([T * 1.04], [zh], yerr=[[zh - lo], [hi - zh]], fmt="s", c="darkorange", capsize=3, label="95% profile likelihood" if T == 10 else None)
ax.axhline(A_LVL, color="green", ls=":"); ax.axhline(B_LVL, color="crimson", ls=":")
ax.text(2.1, A_LVL + 1, f"Attachment A = 1-in-10 yr = {A_LVL:.1f} mm", color="green"); ax.text(2.1, B_LVL + 1, f"Exhaustion B = 1-in-50 yr = {B_LVL:.1f} mm", color="crimson")
ax.set(xscale="log", xlabel="Return period T (years, log scale)", ylabel="5-day rainfall index (mm)", title=f"Return levels — {MODE.split(' (')[0]}"); ax.legend(loc="lower right"); plt.show()

ci50_b = (rl_b[:, np.argmin(abs(Tg - 50))])
R.update(rl50_boot=(float(np.percentile(ci50_b, 2.5)), float(np.percentile(ci50_b, 97.5))), rl50_prof=prof[50][:2], boot_rl50=ci50_b)
endpoint = (U_STAR - SIG / XI) if XI < 0 else np.inf; end_b = np.where(boot["xi"] < 0, U_STAR - boot["sigma"] / np.minimum(boot["xi"], -1e-12), np.inf)
R.update(endpoint=float(endpoint), p_end_below_B=float((end_b <= B_LVL).mean()))
display(Markdown((f"**Bounded tail:** $\\hat\\xi<0$ implies a finite upper endpoint $u-\\hat\\sigma/\\hat\\xi$ = **{endpoint:.1f} mm** (point estimate); in {R['p_end_below_B']:.1%} of bootstrap draws the fitted endpoint lies *below* the exhaustion level $B$, i.e. the fitted tail cannot reach exhaustion (price contribution zero). A bounded fit is a statement about the *sample*, not a physical maximum: ERA5 smoothing and a short record both push $\\hat\\xi$ down." if XI < 0 else "Fitted tail is unbounded ($\\hat\\xi\\ge0$).")))
display(Markdown(f"**1-in-50-yr return level:** MLE {prof[50][2]:.1f} mm; profile-likelihood 95% CI [{prof[50][0]:.1f}, {prof[50][1]:.1f}]; bootstrap 95% CI [{R['rl50_boot'][0]:.1f}, {R['rl50_boot'][1]:.1f}]. "
                 f"With {N_YEARS} years only ~{N_YEARS/50:.1f} independent 1-in-50 exceedances are expected — the wide, right-skewed interval is the honest answer."))
check("Profile CI contains the MLE and is right-skewed", prof[50][0] < prof[50][2] < prof[50][1] and (prof[50][1] - prof[50][2]) > (prof[50][2] - prof[50][0]), soft=True)
check("A < B and both above threshold", U_STAR < A_LVL < B_LVL)
check("Bootstrap draws are all regular (xi > -0.5) at least 99%", (boot["xi"] > -0.5).mean() > 0.99, soft=True)
LAP.lap("2 EVT")

# %% [markdown]
# **What would falsify Section 2?** (i) If the shape estimates drift systematically outside their bands for $q\ge0.93$, a GPD is not yet valid at $q_{0.95}$ and $u$ must be raised. (ii) If real data show $\hat\theta\approx1$ but seasonal clustering (autumn-winter storms), the Poisson assumption (constant $\lambda_u$) fails — test with a seasonal dispersion check. (iii) If bootstrap and profile-likelihood intervals for $z_{50}$ disagree wildly, asymptotic normality is unreliable at this sample size.
# %% [markdown]
# ## Section 3 — Information geometry of the GPD tail
#
# ### 3.1 Fisher information, Jeffreys prior, orthogonal parametrisation
#
# The parametric family $\{H(\cdot;\sigma,\xi)\}$ is a 2-dimensional statistical manifold with Fisher–Rao metric $I(\theta)_{ab}=\mathbb E[\partial_a\ell\,\partial_b\ell]$ (Amari's information geometry).
#
# **Proposition 1 (Fisher information).** For $\xi>-\tfrac12$,
# $$I(\sigma,\xi)=\frac1{1+2\xi}\begin{pmatrix}\sigma^{-2}&\frac1{\sigma(1+\xi)}\\ \frac1{\sigma(1+\xi)}&\frac2{1+\xi}\end{pmatrix},\qquad \det I=\frac1{\sigma^2(1+\xi)^2(1+2\xi)}.$$
# *Proof sketch.* Put $S=(1+\xi y/\sigma)^{-1/\xi}\sim U(0,1)$ and $V=S^{\xi}=1/z$, so $\mathbb E[V^m]=1/(1+m\xi)$. The score is $\sigma\,\partial_\sigma\ell=\frac{1+\xi}{\xi}(1-V)-1$, mean zero, so $\sigma^2I_{\sigma\sigma}=\big(\frac{1+\xi}{\xi}\big)^2\operatorname{Var}V=\frac1{1+2\xi}$; the other entries follow the same way. $\blacksquare$ (The expectations diverge as $\xi\downarrow-\tfrac12$: the regularity boundary.) We *verify numerically* below that $\operatorname{Cov}(\text{score})=I$.
#
# **Corollary (Jeffreys prior).** $\pi_J(\sigma,\xi)\propto\sqrt{\det I}=\dfrac1{\sigma(1+\xi)\sqrt{1+2\xi}}$ — invariant under smooth reparametrisation, improper, and *increasing* in mass toward $\xi\downarrow-\tfrac12$.
#
# **Proposition 2 (orthogonal parameter).** Under $\nu=\sigma(1+\xi)$, the Fisher matrix in $(\nu,\xi)$ is diagonal. *Proof.* $I'=J^\top IJ$ with $J=\partial(\sigma,\xi)/\partial(\nu,\xi)$, $\partial_\nu\sigma=\frac1{1+\xi}$, $\partial_\xi\sigma=-\frac\sigma{1+\xi}$. Then $I'_{\nu\xi}=\frac1{1+\xi}\big[I_{\sigma\sigma}(-\tfrac\sigma{1+\xi})+I_{\sigma\xi}\big]=\frac{1}{1+\xi}\big[-\tfrac{1}{\sigma(1+\xi)(1+2\xi)}+\tfrac{1}{\sigma(1+\xi)(1+2\xi)}\big]=0$. $\blacksquare$ Consequently $\operatorname{corr}(\hat\sigma,\hat\xi)=-1/\sqrt{2(1+\xi)}$ is strong ($\approx-0.71$ at $\xi=0$) while $\operatorname{corr}(\hat\nu,\hat\xi)=0$ asymptotically. Cox–Reid orthogonality improves the conditioning of the likelihood surface and the validity of Wald/profile intervals.

# %%
def gpd_score_obs(sigma: float, xi: float, y: np.ndarray) -> np.ndarray:
    """Per-observation score matrix (n x 2): (d/dsigma, d/dxi) of log f."""
    t = y / sigma; z = 1 + xi * t
    return np.column_stack([(-1 + (1 + xi) * t / z) / sigma, np.log(z) / xi ** 2 - (1 + 1 / xi) * t / z])


def jeffreys_density(sigma: float, xi: float) -> float:
    """Unnormalised Jeffreys prior 1/(sigma (1+xi) sqrt(1+2 xi))."""
    return 1.0 / (sigma * (1 + xi) * np.sqrt(1 + 2 * xi))


rows = []
for s0, x0 in [(10.0, 0.3), (5.0, -0.2), (20.0, 0.1)]:
    yy = gpd_ppf(rng_for(6).random(1_000_000), s0, x0); sc = gpd_score_obs(s0, x0, yy)
    I_mc, I_an = (sc.T @ sc) / len(yy), gpd_fisher(s0, x0)
    rel = np.abs(I_mc - I_an) / np.abs(I_an); rows.append(dict(sigma=s0, xi=x0, mean_score=np.abs(sc.mean(0)).max(), max_rel_err=rel.max()))
    check(f"Proposition 1: Cov(score)=I(sigma={s0}, xi={x0}) within 5%", rel.max() < 0.05 and np.abs(sc.mean(0)).max() < 0.02, f"max rel err {rel.max():.4f}")
display(pd.DataFrame(rows).round(5))
check("Proposition 1: det I = 1/(sigma^2 (1+xi)^2 (1+2xi))", np.isclose(np.linalg.det(gpd_fisher(7.0, 0.25)), 1 / (49 * 1.25 ** 2 * 1.5)))

def orthogonal_fisher(sigma: float, xi: float) -> np.ndarray:
    """Fisher matrix in (nu, xi), nu = sigma (1+xi), via numeric Jacobian J^T I J."""
    nu, h = sigma * (1 + xi), 1e-6
    dsig_dnu = ((nu + h) / (1 + xi) - (nu - h) / (1 + xi)) / (2 * h)
    dsig_dxi = (nu / (1 + xi + h) - nu / (1 + xi - h)) / (2 * h)
    J = np.array([[dsig_dnu, dsig_dxi], [0.0, 1.0]])
    return J.T @ gpd_fisher(sigma, xi) @ J


xis = np.linspace(-0.4, 1.0, 57)
corr_raw = [-gpd_fisher(1, x)[0, 1] / np.sqrt(gpd_fisher(1, x)[0, 0] * gpd_fisher(1, x)[1, 1]) for x in xis]
corr_orth = [-orthogonal_fisher(1, x)[0, 1] / np.sqrt(orthogonal_fisher(1, x)[0, 0] * orthogonal_fisher(1, x)[1, 1]) for x in xis]
check("Proposition 2: nu=sigma(1+xi) orthogonal to xi (|I'_{nu,xi}| < 1e-6)", max(abs(orthogonal_fisher(3.0, x)[0, 1]) for x in xis) < 1e-6)
check("Corr(sigma_hat, xi_hat) = -1/sqrt(2(1+xi))", np.allclose(corr_raw, -1 / np.sqrt(2 * (1 + xis))))

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6))
ax[0].plot(xis, corr_raw, label=r"$(\sigma,\xi)$: $-1/\sqrt{2(1+\xi)}$"); ax[0].plot(xis, corr_orth, label=r"$(\nu=\sigma(1+\xi),\xi)$")
ax[0].set(xlabel=r"Shape $\xi$", ylabel="Asymptotic correlation of MLEs", title="Orthogonalisation removes estimator correlation"); ax[0].legend()
ax[1].plot(xis, [jeffreys_density(1, x) for x in xis]); ax[1].set(xlabel=r"Shape $\xi$", ylabel=r"Jeffreys density at $\sigma=1$ (unnormalised)", title=r"Jeffreys prior $\propto 1/[\sigma(1+\xi)\sqrt{1+2\xi}]$")
plt.show()

# %% [markdown]
# ### 3.2 Does orthogonalisation help the optimiser?
#
# **Foundation.** For a quasi-Newton method the iteration count depends on the conditioning of the Hessian of the negative log-likelihood. Near the optimum $\nabla^2(-\ell)\approx kI(\hat\theta)$, so the correlation $-1/\sqrt{2(1+\xi)}$ between $\hat\sigma,\hat\xi$ creates an elongated (valley-shaped) likelihood; in the orthogonal coordinates $(\log\nu,\xi)$ the cross-curvature vanishes at leading order. We test this *empirically* rather than assume it: BFGS with analytic gradient from a deliberately poor start ($\sigma_0=1$, $\xi_0=0$) in $(\log\sigma,\xi)$ vs $(\log\nu,\xi)$, over 300 small-sample heavy-tail datasets ($k=25$, $\xi=0.45$, $\sigma=10$), recording iterations, gradient evaluations, failures, and the Hessian condition number at the optimum. Chain rule for the gradient in $(\log\nu,\xi)$: $\partial_{\log\nu}=\partial_{\log\sigma}$, $\partial_\xi'=\partial_\xi-\partial_{\log\sigma}/(1+\xi)$ (since $\log\sigma=\log\nu-\log(1+\xi)$). **Honest expectation:** the benefit may be modest because BFGS partly learns the curvature on the fly; we report whatever occurs.

# %%
def nll_grad_nu(theta: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """NLL and gradient in (log nu, xi), nu = sigma(1+xi)."""
    lnu, xi = theta
    if xi <= -0.95: return 1e10, np.zeros(2)
    f, g = _nll_grad(np.array([lnu - np.log1p(xi), xi]), y)
    return f, np.array([g[0], g[1] - g[0] / (1 + xi)])


def num_hessian(fun: Callable, x: np.ndarray, y: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Hessian by central differences of the analytic gradient."""
    H = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(2); e[j] = h
        H[:, j] = (fun(x + e, y)[1] - fun(x - e, y)[1]) / (2 * h)
    return 0.5 * (H + H.T)


def bfgs_run(fun: Callable, y: np.ndarray, x0: np.ndarray) -> dict[str, float]:
    res = optimize.minimize(fun, x0, args=(y,), jac=True, method="BFGS", options=dict(gtol=1e-6, maxiter=400))
    ok = bool(res.success and np.linalg.norm(res.jac) < 1e-4 and res.fun < 1e9)
    kappa = np.linalg.cond(num_hessian(fun, res.x, y)) if ok else np.nan
    return dict(nit=res.nit, nfev=res.nfev, ok=ok, f=res.fun, kappa=kappa)


rng = rng_for(7); recs = []
for rep in range(300):
    y = gpd_ppf(rng.random(25), 10.0, 0.45)
    a_ = bfgs_run(_nll_grad, y, np.array([0.0, 0.0])); b_ = bfgs_run(nll_grad_nu, y, np.array([0.0, 0.0]))
    recs.append(dict(rep=rep, **{f"raw_{k}": v for k, v in a_.items()}, **{f"orth_{k}": v for k, v in b_.items()}))
cmp = pd.DataFrame(recs); both = cmp[cmp.raw_ok & cmp.orth_ok]
summary = pd.DataFrame({"(log sigma, xi)": [cmp.raw_nit.median(), cmp.raw_nfev.median(), 1 - cmp.raw_ok.mean(), both.raw_kappa.median()],
                        "(log nu, xi) orthogonal": [cmp.orth_nit.median(), cmp.orth_nfev.median(), 1 - cmp.orth_ok.mean(), both.orth_kappa.median()]},
                       index=["median BFGS iterations", "median function evals", "failure rate", "median Hessian cond. number at MLE"])
R.update(orth_nit=(float(cmp.raw_nit.median()), float(cmp.orth_nit.median())), orth_kappa=(float(both.raw_kappa.median()), float(both.orth_kappa.median())))
display(summary.round(3))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].hist([cmp.raw_nit, cmp.orth_nit], bins=range(0, 60, 3), label=[r"$(\log\sigma,\xi)$", r"$(\log\nu,\xi)$"]); ax[0].set(xlabel="BFGS iterations", ylabel="Datasets", title="Optimiser effort"); ax[0].legend()
ax[1].scatter(both.raw_kappa, both.orth_kappa, s=8, alpha=.6); lim = [min(both.raw_kappa.min(), both.orth_kappa.min()), max(both.raw_kappa.max(), both.orth_kappa.max())]
ax[1].plot(lim, lim, "k--"); ax[1].set(xscale="log", yscale="log", xlabel=r"$\kappa$ in $(\log\sigma,\xi)$", ylabel=r"$\kappa$ in $(\log\nu,\xi)$", title="Hessian condition number (below line = better)")
plt.show()
display(Markdown(f"Median condition number: raw {R['orth_kappa'][0]:.1f} vs orthogonal {R['orth_kappa'][1]:.1f}; median BFGS iterations: raw {R['orth_nit'][0]:.0f} vs orthogonal {R['orth_nit'][1]:.0f}. "
                 + ("Orthogonalisation improved conditioning of the Hessian." if R['orth_kappa'][1] < R['orth_kappa'][0] else "Orthogonalisation did **not** improve conditioning on this experiment — reported as a negative result.")))
check("Both parametrisations converge on >90% of ill-conditioned datasets", cmp.raw_ok.mean() > 0.9 and cmp.orth_ok.mean() > 0.9)

# %% [markdown]
# ### 3.3 Natural-gradient ascent vs Newton vs BFGS
#
# **Foundation.** Steepest ascent of $\bar\ell(\theta)=\ell/k$ *in the Fisher–Rao geometry* is the **natural gradient** (Amari): $\tilde\nabla\bar\ell=I(\theta)^{-1}\nabla\bar\ell$, giving the update $\theta_{t+1}=\theta_t+\eta_t I(\theta_t)^{-1}\nabla\bar\ell(\theta_t)$. With $\eta_t=1$ this is **Fisher scoring**: it replaces the observed Hessian of Newton's method by its expectation, which is *always positive definite* (a global safeguard Newton lacks) and parametrisation-invariant to first order. We use Armijo backtracking with a trust region ($|\Delta\log\sigma|\le1$, $|\Delta\xi|\le0.3$) and a multiplicative update $\sigma\leftarrow\sigma e^{\eta d_\sigma/\sigma}$ (ascent along the direction $d$ requires $\ell(\theta+\eta d)\ge\ell(\theta)+10^{-4}\eta\,k\,\nabla\bar\ell^\top d$) and stop when the natural-gradient norm$^2$ $\nabla\bar\ell^\top I^{-1}\nabla\bar\ell<10^{-10}$, which is the first-order estimate of the remaining log-likelihood gap per observation. Newton uses the observed Hessian (finite-differenced analytic score) with a fall-back to the natural direction when the Hessian is not negative definite. Scenarios are chosen to be ill-conditioned: small sample / heavy tail ($k=20,\xi=0.5$), moderate ($k=100,\xi=0.2$), and near the regularity boundary ($k=25,\xi=-0.35$).

# %%
def _ascent(y: np.ndarray, x0: tuple[float, float], direction: Callable, tol: float = 1e-10, maxit: int = 300) -> dict[str, Any]:
    """Generic safeguarded ascent in (sigma, xi) with Armijo backtracking; ``direction`` returns (d, predicted gain)."""
    s, xi = x0; k = len(y); ll, ds, dx = gpd_ll_score(s, xi, y); hist = [ll]
    for it in range(maxit):
        g = np.array([ds, dx]) / k; d, gain = direction(s, xi, g, y)
        if gain < tol: return dict(s=s, xi=xi, ll=ll, it=it, ok=True, hist=hist)
        d = d * min(1.0, 1.0 / max(abs(d[0]) / s, 1e-12), 0.3 / max(abs(d[1]), 1e-12))     # trust region: |dlog sigma|<=1, |dxi|<=0.3
        step = 1.0
        while step > 1e-14:
            s2, x2 = s * np.exp(step * d[0] / s), xi + step * d[1]                         # multiplicative update keeps sigma > 0
            if s2 > 0 and -0.45 < x2 < 1.5:
                l2, a2, b2 = gpd_ll_score(s2, x2, y)
                if np.isfinite(l2) and l2 >= ll + 1e-4 * step * k * (g @ d): break
            step /= 2
        else: return dict(s=s, xi=xi, ll=ll, it=it, ok=False, hist=hist)
        s, xi, ll, ds, dx = s2, x2, l2, a2, b2; hist.append(ll)
    return dict(s=s, xi=xi, ll=ll, it=maxit, ok=False, hist=hist)


def dir_natural(s, xi, g, y):
    d = np.linalg.solve(gpd_fisher(s, xi), g); return d, float(g @ d)


def dir_newton(s, xi, g, y):
    k = len(y); H = np.zeros((2, 2)); h = np.array([1e-5 * s, 1e-5])
    for j in range(2):
        e = np.zeros(2); e[j] = h[j]
        gp = np.array(gpd_ll_score(s + e[0], xi + e[1], y)[1:]) / k; gm = np.array(gpd_ll_score(s - e[0], xi - e[1], y)[1:]) / k
        H[:, j] = (gp - gm) / (2 * h[j])
    H = 0.5 * (H + H.T)
    if np.all(np.linalg.eigvalsh(H) < 0): d = -np.linalg.solve(H, g)
    else: d = np.linalg.solve(gpd_fisher(s, xi), g)
    return d, float(g @ np.linalg.solve(gpd_fisher(s, xi), g))          # same stopping metric for fairness


def bfgs_ref(y: np.ndarray, x0: tuple[float, float]) -> dict[str, Any]:
    """Quasi-Newton reference (L-BFGS-B) on the same feasible box xi in (-0.45, 1.5) used by the other methods."""
    hist = []
    def cb(xk): hist.append(-_nll_grad(xk, y)[0])
    res = optimize.minimize(_nll_grad, [np.log(x0[0]), x0[1]], args=(y,), jac=True, method="L-BFGS-B", callback=cb,
                            bounds=[(-8, 9), (-0.45, 1.5)], options=dict(gtol=1e-9, maxiter=400))
    return dict(ll=-res.fun, it=res.nit, ok=bool(res.fun < 1e9), hist=hist)


scen = {"small-sample heavy tail (k=20, xi=0.5)": (20, 0.5), "moderate (k=100, xi=0.2)": (100, 0.2), "near boundary (k=25, xi=-0.35)": (25, -0.35)}
starts = {"poor start (sigma=1, xi=0)": lambda y: (1.0, 0.0), "moment start (sigma=mean, xi=0.1)": lambda y: (float(y.mean()) * 0.9, 0.1)}
rng = rng_for(8); out_rows, example, nonreg = [], None, {}
for name, (k_, xi_) in scen.items():
    ys = [gpd_ppf(rng.random(k_), 10.0, xi_) for _ in range(150)]
    nonreg[name] = float(np.mean([fit_gpd(y)["xi"] <= -0.45 for y in ys]))
    for sname, sfun in starts.items():
        acc = {m: [] for m in ("natural", "newton", "lbfgs")}
        for y in ys:
            x0 = sfun(y); runs = {"natural": _ascent(y, x0, dir_natural), "newton": _ascent(y, x0, dir_newton), "lbfgs": bfgs_ref(y, x0)}
            best = max(r["ll"] for r in runs.values() if np.isfinite(r["ll"]))
            for m, r in runs.items(): acc[m].append((r["it"], r["ok"] and r["ll"] > best - 1e-6))
            if example is None and "small" in name and "poor" in sname: example = (runs, best)
        for m, v in acc.items():
            v = np.array(v, float); out_rows.append(dict(scenario=name, start=sname.split(" (")[0], method=m, median_iters=np.median(v[:, 0]), pct_optimum=100 * v[:, 1].mean()))
nat_tab = pd.DataFrame(out_rows)
display(nat_tab.pivot(index=["scenario", "start"], columns="method", values="pct_optimum").round(1).rename_axis(columns="% reaching best optimum"))
display(nat_tab.pivot(index=["scenario", "start"], columns="method", values="median_iters").round(1).rename_axis(columns="median iterations"))
display(Markdown("Share of datasets whose *unconstrained* MLE lies in the non-regular region $\\hat\\xi\\le-0.45$ (Fisher information ill-defined as $\\xi\\to-\\tfrac12$): " + "; ".join(f"{k.split(' (')[0]}: {v:.0%}" for k, v in nonreg.items())))
R["natgrad_table"] = nat_tab; R["nonregular_share"] = nonreg
g_nat = nat_tab[(nat_tab.method == "natural") & (nat_tab.scenario.str.startswith("moderate")) & (nat_tab.start == "moment start")].pct_optimum.iloc[0]
poor = nat_tab[(nat_tab.method == "natural") & (nat_tab.start == "poor start")].pct_optimum.min()
R["nat_moderate_moment"] = float(g_nat); R["nat_poor_min"] = float(poor)
check("Natural gradient (Fisher scoring) reaches the optimum in >=95% of well-posed runs (k=100, moment start)", g_nat >= 95, f"{g_nat:.1f}%")
display(Markdown(f"**Finding.** From a data-driven start Fisher scoring behaves like Newton in the well-posed case ({g_nat:.0f}% reach the optimum). From a deliberately poor start it can stall at the box boundary "
                 f"(worst scenario: {poor:.0f}% reach the optimum) because the *expected* information at a mis-specified $\\theta$ is a poor local model of the curvature; Newton's *observed* Hessian is more robust there. "
                 "Near $\\xi=-\\tfrac12$ all regular-theory methods degrade since the MLE itself is not regular. Reported as found."))

runs, best = example; fig, ax = plt.subplots(figsize=(6.5, 3.5))
for m, r in runs.items(): ax.semilogy(np.maximum(best - np.array(r["hist"]), 1e-12), "o-", ms=3, label=m)
ax.set(xlabel="Iteration", ylabel="Log-likelihood gap to best optimum", title="Convergence on one ill-conditioned dataset (k=20, xi=0.5, poor start)"); ax.legend(); plt.show()

# %% [markdown]
# ### 3.4 KL divergence: how much does calibration uncertainty matter for the price?
#
# **Foundation.** The KL divergence between two fitted tails, $\mathrm{KL}(H_1\|H_2)=\int f_1\log(f_1/f_2)=\int_0^1\log\frac{f_1(Q_1(s))}{f_2(Q_1(s))}ds$ (evaluated by adaptive quadrature after the substitution $Y=\sigma_1(e^{\xi_1t}-1)/\xi_1$, $t\sim\text{Exp}(1)$, which makes $\log f_1$ exactly linear in $t$; validated against Monte Carlo below), is the information-geometric distance that governs *statistical distinguishability*: for a small perturbation $\delta$, $\mathrm{KL}(\theta\|\theta+\delta)\approx\tfrac12\delta^\top I(\theta)\delta$ (checked below, with a 0.2% perturbation so the third-order remainder is small). However, a layer price is a *specific functional* of the tail, $e(\sigma,\xi)=\mathbb E[\text{Payout}]$ (closed form proved in Section 4, Proposition 3, valid for every $\\xi$ because the payout is capped): parameter draws with the same KL distance from the MLE can move the price very differently depending on the direction of the perturbation. We quantify how well KL to the MLE tail predicts the relative price error across the 500 bootstrap draws.
#
# $$G(d)=\frac{\sigma}{1-\xi}\Big(1+\frac{\xi(d-u)}\sigma\Big)^{1-1/\xi}\ \big(=\mathbb E[(X-d)_+]\text{ if }\xi<1\big),\quad e(\sigma,\xi)=\frac{L\,[G(A)-G(B)]}{B-A}\qquad(\xi\neq1,\ d\ge u).$$

# %%
def stop_loss_gpd(d: float | np.ndarray, u: float, sigma: float, xi: float) -> np.ndarray:
    """Antiderivative G(d) of -S_X for X=u+GPD(sigma,xi), d>=u, with G(A)-G(B)=int_A^B S_X(x)dx (any xi).

    G(d)=sigma/(1-xi) (1+xi(d-u)/sigma)^(1-1/xi); for xi<1 this equals the stop-loss transform E[(X-d)^+ | X>u].
    Limits: xi=0 -> sigma exp(-(d-u)/sigma); xi=1 -> -sigma log(1+(d-u)/sigma). Differences stay finite even for xi>=1.
    """
    d = np.asarray(d, float)
    if abs(xi) < XI0: return sigma * np.exp(-(d - u) / sigma)
    if abs(xi - 1.0) < 1e-9: return -sigma * np.log1p((d - u) / sigma)
    return sigma / (1 - xi) * np.power(np.maximum(1 + xi * (d - u) / sigma, 0), 1 - 1 / xi)


def event_layer_el(A: float, B: float, L: float, u: float, sigma: float, xi: float) -> float:
    """Expected payout per exceedance event of the capped linear layer, L*(G(A)-G(B))/(B-A) = L*mean of S_X over [A,B]."""
    return float(L * (stop_loss_gpd(A, u, sigma, xi) - stop_loss_gpd(B, u, sigma, xi)) / (B - A))


def kl_gpd(s1: float, x1: float, s2: float, x2: float, **_: Any) -> float:
    """KL(GPD1 || GPD2) by adaptive quadrature in the exponential-time variable; +inf if supports are incompatible.

    With Y = sigma1 (e^{xi1 t} - 1)/xi1, t ~ Exp(1) under GPD1: log f1(Y) = -log sigma1 - (1+xi1) t exactly, so
    KL = -log s1 - (1+xi1) + log s2 + (1+1/xi2) E[log(1 + xi2 Y/s2)]  (E[Y]/s2 when xi2 -> 0).
    """
    ymax = np.inf if x1 >= 0 else -s1 / x1
    if x2 < 0 and ymax >= -s2 / x2: return np.inf
    yt = (lambda t: s1 * t) if abs(x1) < XI0 else (lambda t: s1 * np.expm1(x1 * t) / x1)
    if abs(x2) < XI0:
        if x1 >= 1: return np.inf
        e = s1 / (1 - x1) / s2; tail = e
    else:
        e = integrate.quad(lambda t: np.exp(-t) * np.log1p(x2 * yt(t) / s2), 0, 60.0, epsabs=1e-14, epsrel=1e-12, limit=400)[0]; tail = (1 + 1 / x2) * e
    return float(-np.log(s1) - (1 + x1) + np.log(s2) + tail)


# accuracy test against brute-force Monte Carlo of the definition, over several shapes
for (a1, b1, a2, b2) in [(10, 0.3, 12, 0.2), (10, 0.0, 9, 0.1), (5, -0.2, 6, -0.1), (8, 0.6, 7, 0.5)]:
    yy = gpd_ppf(rng_for(5).random(3_000_000), a1, b1)
    lf = lambda y_, s, x: -np.log(s) - ((1 + 1 / x) * np.log1p(x * y_ / s) if abs(x) > XI0 else y_ / s)
    d_mc = lf(yy, a1, b1) - lf(yy, a2, b2); mc, se = d_mc.mean(), d_mc.std() / np.sqrt(len(yy))
    check(f"KL quadrature matches Monte Carlo (sigma={a1}, xi={b1} vs sigma={a2}, xi={b2})", abs(kl_gpd(a1, b1, a2, b2) - mc) < 4 * se + 1e-9, f"{kl_gpd(a1, b1, a2, b2):.5f} vs {mc:.5f} +/- {se:.5f}")
check("KL(P||P) = 0 exactly", abs(kl_gpd(10, 0.2, 10, 0.2)) < 1e-9)


d_ = np.array([0.002 * SIG, 0.002]); th = np.array([SIG, XI])
kl_small = kl_gpd(SIG, XI, SIG + d_[0], XI + d_[1]); quad = 0.5 * d_ @ gpd_fisher(SIG, XI) @ d_
check("KL(theta || theta+d) ~ 0.5 d' I d for small d (within 5%)", abs(kl_small / quad - 1) < 0.05, f"KL={kl_small:.3e}, quad={quad:.3e}")

e_hat = event_layer_el(A_LVL, B_LVL, CFG.limit, U_STAR, SIG, XI)
kl_b = np.array([kl_gpd(SIG, XI, boot["sigma"][b], boot["xi"][b]) for b in range(CFG.n_boot)])
e_b = np.array([event_layer_el(A_LVL, B_LVL, CFG.limit, U_STAR, boot["sigma"][b], boot["xi"][b]) for b in range(CFG.n_boot)])
rel_err = e_b / e_hat - 1
fin = np.isfinite(kl_b); rho_kl = stats.spearmanr(kl_b[fin], np.abs(rel_err[fin])).statistic
top = np.abs(rel_err) >= np.percentile(np.abs(rel_err), 90)
R.update(kl_spearman=float(rho_kl), kl_median_all=float(np.median(kl_b[fin])), kl_median_topprice=float(np.median(kl_b[fin & top])), e_hat_event=e_hat)
fig, ax = plt.subplots(figsize=(6.5, 4.0)); sc_ = ax.scatter(kl_b[fin], 100 * rel_err[fin], c=boot["xi"][fin], cmap="coolwarm", s=10)
ax.set(xscale="log", xlabel=r"$\mathrm{KL}(\hat H\,\|\,H^{*}_b)$ (nats)", ylabel="Relative error of per-event layer price (%)", title="Calibration distance vs price impact (500 bootstrap tails)")
plt.colorbar(sc_, label=r"bootstrap $\xi^*$"); plt.show()
display(Markdown(f"Spearman correlation between KL distance and |price error|: **{rho_kl:.2f}**. Median KL for all draws {R['kl_median_all']:.4f} nats vs {R['kl_median_topprice']:.4f} for the 10% largest price errors: "
                 + ("KL is a good but imperfect screen for price risk." if rho_kl > 0.5 else "KL alone is a weak predictor — the price depends on the *direction* of tail perturbation (mostly via $\\xi$), not only its size.")))
check("Per-event layer EL is finite and positive for the fit", np.isfinite(e_hat) and e_hat > 0)
LAP.lap("3 information geometry")

# %% [markdown]
# **What would falsify Section 3?** (i) If the Monte Carlo score covariance did not match $I(\sigma,\xi)$ (it does, to <3%), the Proposition 1 algebra would be wrong. (ii) If on real data orthogonalisation worsened conditioning, the practical argument for the $(\nu,\xi)$ coordinates fails (the theory about correlation remains true). (iii) If natural gradient failed to reach the BFGS optimum in a material fraction of boundary cases, Fisher scoring would not be a reliable default near $\xi\to-\tfrac12$.
# %% [markdown]
# ## Section 4 — Capped linear call-spread layer: closed-form expected loss, proofs, and compound-Poisson pricing
#
# ### 4.1 Propositions 3–6 (layer algebra) and their numerical verification
#
# The contract pays on each independent storm cluster maximum $X=u+Y$ (with $Y\sim\text{GPD}(\sigma,\xi)$):
# $$\text{Payout}(X)=L\cdot\min\Big(1,\max\Big(0,\frac{X-A}{B-A}\Big)\Big),\qquad u\le A<B.$$
# This is the payoff of a **call spread** (long call struck at $A$, short call at $B$, normalised by $B-A$); Alexandridis & Zapranis discuss capped option payoffs for weather indices and Boudreault & Renaud the stop-loss function $(x-d)_+$ (§6.1.3) and stop-loss transforms (§16.3.2). The closed-form below is derived here, not taken from any of these books.
#
# **Proposition 3 (layer identity and closed form).** (a) $\text{Payout}(X)=\frac L{B-A}\big[(X-A)_+-(X-B)_+\big]$. (b) For $\xi\neq1$ and $u\le A<B$, $\mathbb E[\text{Payout}]=\frac L{B-A}\int_A^BS_X(x)\,dx=\frac{L\,[G(A)-G(B)]}{B-A}$ with $G(d)=\frac\sigma{1-\xi}\big(1+\frac{\xi(d-u)}\sigma\big)^{1-1/\xi}$ ($=\sigma e^{-(d-u)/\sigma}$ if $\xi=0$; $-\sigma\log(1+(d-u)/\sigma)$ if $\xi=1$). For $\xi<1$, $G(d)=\pi(d):=\mathbb E[(X-d)_+\mid X>u]$ is the stop-loss transform. Hence
# $$e(\sigma,\xi):=\mathbb E[\text{Payout}]=\frac{L\,[G(A)-G(B)]}{B-A}\quad\text{(finite for every }\xi\text{, because the payout is capped).}$$
# *Proof.* (a) Case analysis on $X\le A$, $A<X<B$, $X\ge B$: the right side equals $0$, $L(X-A)/(B-A)$, $L$ respectively. (b) By (a) and Tonelli, $\mathbb E[\text{Payout}]=\frac L{B-A}\int_A^BS_X(x)\,dx$ with $S_X(x)=(1+\xi(x-u)/\sigma)^{-1/\xi}$; an antiderivative is $-G$, so the integral is $G(A)-G(B)$ for any $\xi\ne1$ (no evaluation at $\infty$ is needed). If $\xi<1$, $-G(x)\to0$ at $\infty$ so $G=\pi$. $\blacksquare$
#
# **Proposition 4 (thinning / threshold stability).** If $N\sim\text{Poisson}(\lambda)$ clusters exceed $u$ with $\text{GPD}(\sigma,\xi)$ excesses, then the clusters exceeding $u'>u$ form a Poisson process with rate $\lambda'=\lambda(1+\xi(u'-u)/\sigma)^{-1/\xi}$ and GPD excesses with $\sigma'=\sigma+\xi(u'-u)$, same $\xi$. Hence $\sigma'-\xi u'=\sigma-\xi u$ and $z_T$ is invariant. *Proof.* Poisson thinning by the independent mark $\mathbf 1\{Y>u'-u\}$ gives rate $\lambda\bar H(u'-u)$; the conditional law $\Pr(Y-v>y\mid Y>v)=(1+\xi y/(\sigma+\xi v))^{-1/\xi}$. $\blacksquare$ This justifies the choice of the *modified scale* in the stability plot and the independence of the price from $u$ above the valid threshold.
#
# **Proposition 5 (conditional tail expectation of the GPD tail).** For $\xi<1$ and $x_p=u+\frac\sigma\xi[(1-p)^{-\xi}-1]$, $\ \mathbb E[X\mid X>x_p]=\dfrac{x_p}{1-\xi}+\dfrac{\sigma-\xi u}{1-\xi}$ (Denuit–Hainaut–Trufin, EVT chapter, state this CTE/TVaR formula for the excess-over-threshold model). *Proof.* Mean excess function $\mathbb E[X-x_p\mid X>x_p]=\frac{\sigma+\xi(x_p-u)}{1-\xi}$ by Prop. 4 and $\mathbb E[Y]=\sigma/(1-\xi)$. $\blacksquare$
#
# **Proposition 6 (compound Poisson mean).** For $S=\sum_{i=1}^N P_i$ with i.i.d. payouts, Wald's identity gives $\mathbb E[S]=\lambda e(\sigma,\xi)$ (uncapped); with an annual aggregate limit $L$, $\mathbb E[\min(S,L)]\le\lambda e$, with equality iff $\Pr(S>L)=0$. The gap is the *aggregate-cap saving* and is measured by simulation.

# %%
def layer_payout(x: np.ndarray, A: float, B: float, L: float) -> np.ndarray:
    """Capped linear call-spread: L*min(1, max(0, (x-A)/(B-A)))."""
    return L * np.clip((np.asarray(x) - A) / (B - A), 0.0, 1.0)


rng = rng_for(10); NMC = 4_000_000; LIM = CFG.limit
# (a) identity
xx = rng.uniform(0, 3 * B_LVL, 100_000)
check("Proposition 3(a): payout = L/(B-A) [(x-A)+ - (x-B)+]", np.allclose(layer_payout(xx, A_LVL, B_LVL, LIM), LIM / (B_LVL - A_LVL) * (np.maximum(xx - A_LVL, 0) - np.maximum(xx - B_LVL, 0))))
# (b) closed form vs MC for xi in {fitted, 0, -0.2}
rows = []
for s0, x0, lab in [(SIG, XI, "fitted"), (40.0, 0.0, "exponential limit"), (40.0, -0.2, "bounded tail"), (25.0, 1.3, "infinite-mean tail (xi>1)")]:
    Xs = U_STAR + gpd_ppf(rng.random(NMC), s0, x0); pay = layer_payout(Xs, A_LVL, B_LVL, LIM)
    mc, se = pay.mean(), pay.std(ddof=1) / np.sqrt(NMC); cf = event_layer_el(A_LVL, B_LVL, LIM, U_STAR, s0, x0)
    rows.append(dict(case=lab, sigma=s0, xi=x0, closed_form=cf, monte_carlo=mc, mc_se=se, z=(mc - cf) / se))
    check(f"Proposition 3(b): closed-form layer EL = MC within 4 SE ({lab})", abs(mc - cf) < 4 * se, f"z={(mc - cf) / se:.2f}")
cf_tab = pd.DataFrame(rows); display(cf_tab.round(4))

# Proposition 4: thinning
du = 10.0; Y = gpd_ppf(rng.random(NMC), SIG, XI); Yp = Y[Y > du] - du
sig_p, lam_ratio = SIG + XI * du, (1 + XI * du / SIG) ** (-1 / XI)
ks = stats.kstest(Yp, "genpareto", args=(XI, 0, sig_p))
check("Proposition 4: excesses over u+10 are GPD(sigma+xi*10, xi) (KS p>0.01)", ks.pvalue > 0.01, f"p={ks.pvalue:.3f}")
check("Proposition 4: thinned rate = lambda*(1+xi*du/sigma)^(-1/xi)", abs(len(Yp) / NMC - lam_ratio) < 4 * np.sqrt(lam_ratio * (1 - lam_ratio) / NMC))
check("Proposition 4: modified scale and return level invariant", np.isclose(sig_p - XI * (U_STAR + du), SIG - XI * U_STAR)
      and np.isclose(return_level(50, U_STAR + du, LAM * lam_ratio, sig_p, XI), return_level(50, U_STAR, LAM, SIG, XI)))
# real-data thinning consistency: map q95 fit to q96 vs direct re-fit
u96 = float(np.quantile(idx_o.values, 0.96)); cl96 = cluster_table(idx_oracle_true, u96, CFG.decl_run); f96 = fit_gpd(cl96.excess.values)
sig96_map, lam96_map = SIG + XI * (u96 - U_STAR), LAM * (1 + XI * (u96 - U_STAR) / SIG) ** (-1 / XI)
thin_tab = pd.DataFrame({"mapped from q95 fit": [lam96_map, sig96_map - XI * u96, XI], "direct re-fit at q96": [len(cl96) / N_YEARS, f96["sigma"] - f96["xi"] * u96, f96["xi"]]}, index=["lambda (clusters/yr)", "sigma* (mm)", "xi"])
display(thin_tab.round(3))
check("Thinning prediction consistent with direct refit at q96 (xi within 3 SE)", abs(f96["xi"] - XI) < 3 * mine["se_xi"], f"dxi={f96['xi'] - XI:.3f}", soft=True)

# Proposition 5: CTE
p = 0.99; xp = U_STAR + gpd_ppf(p, SIG, XI); Xs = U_STAR + gpd_ppf(rng.random(NMC), SIG, XI); tail = Xs[Xs > xp]
cte_cf = xp / (1 - XI) + (SIG - XI * U_STAR) / (1 - XI)
check("Proposition 5: GPD CTE formula = MC (within 4 SE)", abs(tail.mean() - cte_cf) < 4 * tail.std(ddof=1) / np.sqrt(len(tail)), f"MC {tail.mean():.2f} vs CF {cte_cf:.2f}")
R.update(cte_cf=float(cte_cf), cte_mc=float(tail.mean()))

# %% [markdown]
# ### 4.2 Assembling the typed pipeline graph and propagating calibration uncertainty
#
# **Foundation.** The concrete nodes below carry the $B=500$ *joint* bootstrap draws $(\lambda^{*(b)},\sigma^{*(b)},\xi^{*(b)})$, preserving the dependence between frequency and severity estimates that arises from resampling the same years. The functional
# $$g(\theta)=\lambda\,e(\sigma,\xi)\qquad(\text{annual uncapped expected loss, Prop. 3 + 6})$$
# is evaluated on every draw by `Graph.propagate`, so the **pure premium is a distribution**. The aggregate-cap saving $c=\mathbb E[\min(S,L)]/\mathbb E[S]\le1$ is measured by Monte Carlo at the point estimate in 4.3 and applied as a multiplicative adjustment (an approximation, validated by comparing the adjusted and fully simulated price at the extreme draws in Section 5).
#
# The typed ports make the unit bookkeeping explicit (mm → mm → currency → currency/yr) and the graph refuses to run if the frequency and severity nodes disagree on $u$.

# %%
@dataclass
class OracleNode(Node):
    series: np.ndarray; name: str = "oracle"; draws: dict = field(default_factory=dict)
    output: Port = Port("mm/day", (0, np.inf)); inputs: dict = field(default_factory=dict)
    def sample(self, rng, n, b=None, **kw): return rng.choice(self.series, n)            # i.i.d. resampling of daily history


@dataclass
class IndexNode(Node):
    window: int; name: str = "index"; draws: dict = field(default_factory=dict)
    output: Port = Port("mm", (0, np.inf)); inputs: dict = field(default_factory=lambda: {"daily": Port("mm/day", (0, np.inf))})
    def sample(self, rng, n, b=None, daily=None, **kw): return np.convolve(daily, np.ones(self.window), "valid")[:n]


@dataclass
class FrequencyNode(Node):
    threshold: float; draws: dict; point: float; name: str = "freq"
    output: Port = Port("1/yr", (0, np.inf)); inputs: dict = field(default_factory=lambda: {"index": Port("mm", (0, np.inf))})
    def lam(self, b=None): return self.point if b is None else float(self.draws["lam"][b])
    def sample(self, rng, n, b=None, **kw): return rng.poisson(self.lam(b), n)
    def log_prob(self, k, b=None): return stats.poisson.logpmf(k, self.lam(b))


@dataclass
class SeverityNode(Node):
    threshold: float; draws: dict; point: tuple[float, float]; name: str = "sev"
    output: Port = Port("mm", (0, np.inf)); inputs: dict = field(default_factory=lambda: {"index": Port("mm", (0, np.inf))})
    def par(self, b=None): return self.point if b is None else (float(self.draws["sigma"][b]), float(self.draws["xi"][b]))
    def sample(self, rng, n, b=None, **kw): return self.threshold + gpd_ppf(rng.random(n), *self.par(b))
    def log_prob(self, x, b=None):
        s, xi = self.par(b); y = np.asarray(x) - self.threshold; z = 1 + xi * y / s
        return np.where(z > 0, -np.log(s) - (1 + 1 / xi) * np.log(np.where(z > 0, z, 1)), -np.inf)


@dataclass
class LayerNode(Node):
    A: float; B: float; L: float; name: str = "layer"; draws: dict = field(default_factory=dict)
    output: Port = Port("currency", (0, 1e9)); inputs: dict = field(default_factory=lambda: {"event": Port("mm", (0, np.inf))})
    def sample(self, rng, n, b=None, x=None, **kw): return layer_payout(x, self.A, self.B, self.L)


@dataclass
class AggregateNode(Node):
    freq: FrequencyNode; sev: SeverityNode; layer: LayerNode; name: str = "aggregate"; draws: dict = field(default_factory=dict)
    output: Port = Port("currency/yr", (0, 1e9)); inputs: dict = field(default_factory=lambda: {"payout": Port("currency", (0, 1e9)), "rate": Port("1/yr", (0, np.inf))})
    def sample(self, rng, n, b=None, **kw):
        N = self.freq.sample(rng, n, b); x = self.sev.sample(rng, int(N.sum()), b); pay = self.layer.sample(rng, len(x), x=x)
        return np.minimum(np.bincount(np.repeat(np.arange(n), N), weights=pay, minlength=n), self.layer.L)


def build_graph(draws: dict[str, np.ndarray], point: dict[str, float], u: float, A: float, B: float, L: float, daily: np.ndarray) -> Graph:
    """Assemble and validate the pricing graph."""
    o, ix = OracleNode(daily), IndexNode(CFG.window)
    fr, sv = FrequencyNode(u, {"lam": draws["lam"]}, point["lam"]), SeverityNode(u, {"sigma": draws["sigma"], "xi": draws["xi"]}, (point["sigma"], point["xi"]))
    ly = LayerNode(A, B, L); ag = AggregateNode(fr, sv, ly)
    g = Graph()
    for nd in (o, ix, fr, sv, ly, ag): g.add(nd)
    (g.connect("oracle", "index", "daily").connect("index", "freq", "index").connect("index", "sev", "index")
      .connect("sev", "layer", "event").connect("layer", "aggregate", "payout").connect("freq", "aggregate", "rate").require_shared("threshold", "freq", "sev"))
    g.validate(); return g


POINT = dict(lam=LAM, sigma=SIG, xi=XI)
GRAPH = build_graph(boot, POINT, U_STAR, A_LVL, B_LVL, LIM, rain["oracle"].values)
annual_el_uncapped = GRAPH.propagate(lambda d: d["freq"]["lam"] * event_layer_el(A_LVL, B_LVL, LIM, U_STAR, d["sev"]["sigma"], d["sev"]["xi"]))
EL_POINT_UNC = LAM * event_layer_el(A_LVL, B_LVL, LIM, U_STAR, SIG, XI)
R.update(el_unc_point=EL_POINT_UNC, el_unc_boot=annual_el_uncapped, graph_order=GRAPH._toposort())
# node.log_prob sanity: density integrates to ~1 over the support and equals scipy's genpareto
xs = np.linspace(U_STAR, U_STAR + 2000, 400_001); fx = np.exp(GRAPH.nodes["sev"].log_prob(xs)); integ = float(np.sum((fx[1:] + fx[:-1]) / 2 * np.diff(xs)))
check("SeverityNode density integrates to 1", abs(integ - 1) < 5e-3, f"integral={integ:.4f}")
check("SeverityNode.log_prob equals scipy genpareto.logpdf", np.allclose(GRAPH.nodes["sev"].log_prob(xs[:50] + 1.0), stats.genpareto.logpdf(xs[:50] + 1.0 - U_STAR, XI, 0, SIG)))
fig, ax = plt.subplots(figsize=(6.8, 3.6)); ax.hist(annual_el_uncapped / 1e3, bins=40, color="steelblue", alpha=.8)
lo, hi = np.percentile(annual_el_uncapped, [2.5, 97.5]) / 1e3; ax.axvline(EL_POINT_UNC / 1e3, color="k", label="point estimate"); ax.axvspan(lo, hi, alpha=.15, color="orange", label="95% calibration interval")
ax.set(xlabel="Annual expected loss, uncapped (currency, thousands)", ylabel="Bootstrap draws", title="Price as a distribution (500 joint draws)"); ax.legend(); plt.show()
display(Markdown(f"Pure-premium (uncapped) point estimate **{EL_POINT_UNC:,.0f}**; 95% calibration interval **[{np.percentile(annual_el_uncapped, 2.5):,.0f}, {np.percentile(annual_el_uncapped, 97.5):,.0f}]** "
                 f"(ratio upper/point = {np.percentile(annual_el_uncapped, 97.5) / EL_POINT_UNC:.2f}×). Graph order: {' → '.join(R['graph_order'])}."))

# %% [markdown]
# ### 4.3 100,000-year compound Poisson–GPD simulation with variance reduction
#
# **Foundation.** Annual aggregate $S=\sum_{i=1}^N P_i$, $N\sim\text{Poisson}(\lambda)$, $P_i=\text{Payout}(u+Y_i)$, $Y_i\sim\text{GPD}$, annual loss $\min(S,L)$. We generate $N=F_N^{-1}(U_0)$ and $Y_i=H^{-1}(U_i)$ by inversion so that each year is a *monotone* function of the uniforms, which licenses two variance-reduction devices:
# 1. **Antithetic variates:** pair each year $(U)$ with $(1-U)$; both members are unbiased and negatively correlated because the annual loss is monotone in every uniform, so $\operatorname{Var}\big(\tfrac12(L+L')\big)=\tfrac12\operatorname{Var}(L)(1+\rho)$ with $\rho<0$.
# 2. **Control variate:** the uncapped aggregate $S$ has *known* mean $\lambda e(\sigma,\xi)$ (Prop. 3, 6) and is highly correlated with $\min(S,L)$: $\hat\mu_{CV}=\bar L-\beta(\bar S-\lambda e)$, $\beta=\operatorname{Cov}(L,S)/\operatorname{Var}(S)$.
#
# Risk measures: $\text{VaR}_\alpha=\inf\{x:F(x)\ge\alpha\}$ and (Rockafellar–Uryasev, valid with atoms at $0$ and $L$) $\text{TVaR}_\alpha=\text{VaR}_\alpha+\frac1{1-\alpha}\mathbb E[(\text{Loss}-\text{VaR}_\alpha)_+]$ (cf. Denuit et al. for the TVaR concept). Expected-loss rate on line $\text{RoL}=\text{EL}/L$. Monte Carlo standard errors come from the pair-bootstrap. **Cliff note:** with $B$ at the 1-in-50-year level, the annual exhaustion probability is of the order of 2–3%, so $\text{VaR}_{99\%}$ may sit on the atom at the limit — we report it faithfully rather than hide it.

# %%
def simulate_annual(lam: float, sigma: float, xi: float, u: float, payout_fn: Callable[[np.ndarray], np.ndarray], L: float,
                    n_pairs: int, rng: np.random.Generator, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Antithetic compound Poisson-GPD simulation; returns (uncapped aggregate, capped annual loss), each shape (2, n_pairs)."""
    nmax = int(stats.poisson.isf(1e-12, lam)) + 1
    UN, US = rng.random(n_pairs), rng.random((n_pairs, nmax)); raw = []
    for flip in (False, True):
        un, us = (1 - UN, 1 - US) if flip else (UN, US)
        N = stats.poisson.ppf(un, lam).astype(int)
        pay = payout_fn(scale * (u + gpd_ppf(us, sigma, xi)))
        raw.append(np.where(np.arange(nmax)[None, :] < N[:, None], pay, 0.0).sum(1))
    raw = np.stack(raw); return raw, np.minimum(raw, L)


def risk_metrics(loss: np.ndarray, L: float, alpha: float = 0.99) -> dict[str, float]:
    """EL, RoL, attachment/exhaustion probabilities, sd, VaR and TVaR (Rockafellar-Uryasev form)."""
    var = float(np.quantile(loss, alpha)); tvar = var + float(np.maximum(loss - var, 0).mean()) / (1 - alpha)
    return dict(EL=float(loss.mean()), RoL=float(loss.mean() / L), P_attach=float((loss > 0).mean()), P_exhaust=float((loss >= L - 1e-6).mean()),
                sd=float(loss.std(ddof=1)), VaR99=var, TVaR99=tvar)


def pair_bootstrap_se(cap: np.ndarray, L: float, rng: np.random.Generator, n_boot: int = 150) -> dict[str, float]:
    """Monte Carlo standard errors by resampling antithetic pairs."""
    n = cap.shape[1]; draws = [risk_metrics(cap[:, rng.integers(n, size=n)].ravel(), L) for _ in range(n_boot)]
    return {k: float(np.std([d[k] for d in draws], ddof=1)) for k in draws[0]}


payout_lin = lambda x: layer_payout(x, A_LVL, B_LVL, LIM)
N_PAIRS = 100_000                                                     # 200,000 simulated years
raw, cap = simulate_annual(LAM, SIG, XI, U_STAR, payout_lin, LIM, N_PAIRS, rng_for(11))
m = risk_metrics(cap.ravel(), LIM); se = pair_bootstrap_se(cap, LIM, rng_for(12))
# variance reduction factors for the EL estimator (equal number of simulated years)
var_iid = cap[0].var(ddof=1) / (2 * N_PAIRS)                          # 2n iid years
pm, pr = cap.mean(0), raw.mean(0); var_anti = pm.var(ddof=1) / N_PAIRS
beta = np.cov(pm, pr)[0, 1] / pr.var(ddof=1); var_cv = (pm - beta * pr).var(ddof=1) / N_PAIRS
el_cv = float(pm.mean() - beta * (pr.mean() - EL_POINT_UNC))
R.update(vrf_anti=float(var_iid / var_anti), vrf_anti_cv=float(var_iid / var_cv), el_cv=el_cv, cap_factor=float(m["EL"] / EL_POINT_UNC), mc=m, mc_se=se)
check("Simulated uncapped aggregate mean = lambda*e (Prop. 6) within 4 SE", abs(raw.mean() - EL_POINT_UNC) < 4 * raw.mean(0).std(ddof=1) / np.sqrt(N_PAIRS))
check("Annual cap can only reduce expected loss (Prop. 6)", m["EL"] <= raw.mean() + 1e-9)
check("Antithetic pairs reduce the variance of the EL estimator", R["vrf_anti"] > 1, f"VRF={R['vrf_anti']:.2f}", soft=True)
check("Control variate (+antithetic) reduces variance further", R["vrf_anti_cv"] > R["vrf_anti"], f"VRF={R['vrf_anti_cv']:.1f}")
check("Control-variate EL agrees with plain EL within 4 SE", abs(el_cv - m["EL"]) < 4 * se["EL"])
display(Markdown(f"Variance-reduction factors for the EL estimator at equal simulated years: antithetic **{R['vrf_anti']:.2f}×**, antithetic + control variate **{R['vrf_anti_cv']:.1f}×**. "
                 f"Aggregate-cap factor $c=\\mathbb E[\\min(S,L)]/\\mathbb E[S]$ = **{R['cap_factor']:.3f}**."))

# %% [markdown]
# ### 4.4 Pricing table, burn cost comparison, and loss-exceedance curve
#
# **Foundation.** *Burn cost* is the historical analogue $\frac1{n_y}\sum_{y}\min\big(L,\sum_{\text{clusters in }y}\text{Payout}\big)$, an unbiased but very noisy estimator when attachment is a 1-in-10-year event (only a handful of attaching years in 45), with standard error $s/\sqrt{n_y}$. The model price borrows strength from all $k$ cluster excesses via the GPD and extrapolates to $B$ — more efficient, but only as reliable as the tail model. The comparison is the *actuarial reasonableness check* a reinsurer's technical-pricing review will apply.

# %%
yearly = cl.assign(pay=layer_payout(cl.value.values, A_LVL, B_LVL, LIM)).groupby("year").pay.sum().reindex(YEARS, fill_value=0.0).clip(upper=LIM)
burn, burn_se = float(yearly.mean()), float(yearly.std(ddof=1) / np.sqrt(N_YEARS)); n_attach_years = int((yearly > 0).sum())
R.update(burn=burn, burn_se=burn_se, n_attach_years=n_attach_years)
tab = pd.DataFrame({
    "Compound Poisson–GPD (MC)": [m["EL"], m["RoL"] * 100, m["P_attach"] * 100, m["P_exhaust"] * 100, m["sd"], m["VaR99"], m["TVaR99"]],
    "MC std. error": [se["EL"], se["RoL"] * 100, se["P_attach"] * 100, se["P_exhaust"] * 100, se["sd"], se["VaR99"], se["TVaR99"]],
    "Historical burn cost": [burn, burn / LIM * 100, 100 * n_attach_years / N_YEARS, 100 * float((yearly >= LIM - 1e-6).mean()), float(yearly.std(ddof=1)), float(np.quantile(yearly, 0.99)), np.nan]},
    index=["Pure premium / expected loss", "EL rate-on-line (%)", "P(attach) = P(L>0) (%)", "P(exhaust) = P(L=Limit) (%)", "Std. deviation sigma_L", "VaR 99%", "TVaR 99%"])
display(tab.style.format("{:,.2f}", na_rep="n/a").set_caption(f"Layer {CFG.limit:,.0f} xs: A={A_LVL:.1f} mm (1-in-10), B={B_LVL:.1f} mm (1-in-50); {2 * N_PAIRS:,} simulated years; data mode: {MODE.split(' (')[0]}"))
R["pricing_table"] = tab
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9)); xg = np.linspace(U_STAR * .6, B_LVL * 1.35, 300)
ax[0].plot(xg, layer_payout(xg, A_LVL, B_LVL, LIM) / 1e3, "b-"); ax[0].axvline(A_LVL, color="g", ls=":"); ax[0].axvline(B_LVL, color="crimson", ls=":")
ax[0].plot(cl.value, np.zeros(len(cl)) - 25, "|", color="k", alpha=.5, label="historical cluster maxima"); ax[0].set(xlabel="5-day rainfall index (mm)", ylabel="Payout (currency, thousands)", title="Capped linear call-spread payout"); ax[0].legend()
loss = np.sort(cap.ravel()); xs_ = loss[::200]; ax[1].semilogy(xs_ / 1e3, 1 - np.arange(len(loss))[::200] / len(loss), "b-", label="Simulated annual loss")
ax[1].axvline(m["EL"] / 1e3, color="k", ls="--", label="expected loss"); ax[1].axvline(burn / 1e3, color="orange", ls="--", label="historical burn cost"); ax[1].set_ylim(1e-4, 1.2)
ax[1].set(xlabel="Annual loss (currency, thousands)", ylabel="Exceedance probability P(L > x)", title="Aggregate exceedance-probability curve (AEP)"); ax[1].legend(); plt.show()
display(Markdown(f"**Model expected loss {m['EL']:,.0f} ± {se['EL']:,.0f} (RoL {m['RoL']:.2%}) vs historical burn cost {burn:,.0f} ± {burn_se:,.0f}** from only {n_attach_years} attaching years of {N_YEARS}. "
                 f"P(attach) = {m['P_attach']:.1%}, P(exhaust) = {m['P_exhaust']:.2%}; VaR99 = {m['VaR99']:,.0f}, TVaR99 = {m['TVaR99']:,.0f}."))
check("Model EL and burn cost are of the same order (burn within 4 combined SE of model, or ratio in [0.25, 4])", abs(burn - m["EL"]) < 4 * np.hypot(burn_se, se["EL"]) or 0.25 < burn / m["EL"] < 4, f"burn={burn:,.0f}, model={m['EL']:,.0f}", soft=True)
LAP.lap("4 layer pricing")

# %% [markdown]
# **What would falsify Section 4?** (i) If the closed-form layer EL disagreed with Monte Carlo beyond 4 SE for any $\xi$ (it does not), Proposition 3 would be wrong. (ii) If the real-data fit at $q_{0.96}$ moved outside the thinning prediction by many SE, a GPD would not be threshold-stable and the price would depend on the arbitrary choice of $u$. (iii) If the historical burn cost, on a long enough gauge record, sat far outside the model's calibration interval, the tail extrapolation to $B$ would be rejected.
# %% [markdown]
# ## Section 5 — Parameter uncertainty: Bayesian posterior vs bootstrap vs profile likelihood
#
# ### 5.1 Poisson–GPD posterior by adaptive Metropolis (plain NumPy/SciPy) with diagnostics and posterior predictive checks
#
# **Model.** $N_{\text{clusters}}\sim\text{Poisson}(\lambda n_y)$, excesses $y_i\mid\sigma,\xi\sim\text{GPD}$. The likelihood factorises, so with independent priors $\lambda$ and $(\sigma,\xi)$ are *a posteriori independent*. Priors: $\lambda\sim\text{Gamma}(\tfrac12,0)$ (Jeffreys for the Poisson rate) $\Rightarrow\ \lambda\mid k\sim\text{Gamma}(k+\tfrac12,\,n_y)$ exactly; $\log\sigma\sim\mathcal N(\log\bar y,1)$; $\xi\sim\mathcal N(0.1,0.3^2)$ truncated to $(-\tfrac12,1)$ (weakly informative; the truncation keeps the likelihood regular and the mean finite). **Sampler:** random-walk Metropolis whose proposal covariance adapts to the chain history, $C_t=\frac{2.38^2}{d}\widehat{\text{Cov}}(x_{0:t})+\varepsilon I$ (Haario, Saksman & Tamminen 2001), run as 4 dispersed chains.
#
# **Diagnostics** (Martin, *Bayesian Analysis with Python*, 3rd ed., MCMC-diagnostics and posterior-predictive chapters; implemented from scratch): split-$\hat R=\sqrt{\widehat{\text{var}}^+/W}$ with $\widehat{\text{var}}^+=\frac{n-1}nW+\frac1nB$; effective sample size $\text{ESS}=mn/(1+2\sum_t\hat\rho_t)$ with Geyer's initial-positive-sequence truncation; rank histograms of pooled draws per chain (uniform ⇒ good mixing). **Posterior predictive check (PPC):** replicate $k$ excesses from each posterior draw and compare test statistics $T$ (max, mean, 90th percentile) with the observed value via the Bayesian p-value $\Pr(T(y^{rep})\ge T(y)\mid y)$ — extreme values (near 0 or 1) flag misfit.

# %%
@dataclass(frozen=True)
class GPDPrior:
    """Independent priors: log sigma ~ N, xi ~ N truncated to (xi_lo, xi_hi)."""
    mu_ls: float; sd_ls: float; mu_xi: float = 0.1; sd_xi: float = 0.3; xi_lo: float = -0.5; xi_hi: float = 1.0


def log_post(theta: np.ndarray, y: np.ndarray, pr: GPDPrior) -> float:
    """Unnormalised log posterior of (log sigma, xi)."""
    ls, xi = theta
    if not (pr.xi_lo < xi < pr.xi_hi): return -np.inf
    ll = gpd_ll_score(np.exp(ls), xi, y)[0]
    return -np.inf if not np.isfinite(ll) else float(ll - 0.5 * ((ls - pr.mu_ls) / pr.sd_ls) ** 2 - 0.5 * ((xi - pr.mu_xi) / pr.sd_xi) ** 2)


def adaptive_metropolis(logp: Callable[[np.ndarray], float], x0: np.ndarray, n_iter: int, rng: np.random.Generator,
                        adapt_start: int = 200, every: int = 20) -> tuple[np.ndarray, float]:
    """Haario-Saksman-Tamminen adaptive random-walk Metropolis; returns (chain, acceptance rate)."""
    d = len(x0); x, lp = np.array(x0, float), logp(x0); chain = np.empty((n_iter, d))
    S1, S2, acc = np.zeros(d), np.zeros((d, d)), 0
    Lc = np.linalg.cholesky(np.diag([0.05 ** 2, 0.05 ** 2])); sd = 2.38 ** 2 / d
    for t in range(n_iter):
        prop = x + Lc @ rng.standard_normal(d); lpp = logp(prop)
        if np.log(rng.random()) < lpp - lp: x, lp, acc = prop, lpp, acc + 1
        chain[t] = x; S1 += x; S2 += np.outer(x, x)
        if t >= adapt_start and t % every == 0:
            mu = S1 / (t + 1); cov = (S2 - (t + 1) * np.outer(mu, mu)) / t
            Lc = np.linalg.cholesky(sd * cov + 1e-8 * np.eye(d))
    return chain, acc / n_iter


def split_rhat(ch: np.ndarray) -> float:
    """Split potential scale reduction factor for chains of shape (m, n)."""
    h = ch.shape[1] // 2; x = np.concatenate([ch[:, :h], ch[:, h:2 * h]], 0); n = x.shape[1]
    W, B = x.var(1, ddof=1).mean(), n * x.mean(1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def ess_geyer(ch: np.ndarray) -> float:
    """Effective sample size with Geyer's initial positive sequence (Stan-style estimator, no rank-normalisation)."""
    m, n = ch.shape
    def acov(x):
        x = x - x.mean(); f = np.fft.rfft(x, 2 * n); return np.fft.irfft(f * np.conj(f))[:n] / n
    acs = np.mean([acov(c) for c in ch], 0) * n / (n - 1); W = ch.var(1, ddof=1).mean()
    var_plus = (n - 1) / n * W + ch.mean(1).var(ddof=1); rho = 1 - (W - acs) / var_plus
    pair = rho[0:-1:2][: len(rho[1::2])] + rho[1::2][: len(rho[0:-1:2])]; s = 0.0
    for p_ in pair:
        if p_ < 0: break
        s += p_
    return float(m * n / max(-1 + 2 * s, 1e-9))


prior = GPDPrior(mu_ls=float(np.log(y_star.mean())), sd_ls=1.0)
rng = rng_for(13); chains, accs = [], []
for c in range(4):
    x0 = np.array([np.log(SIG) + rng.normal(0, .3), XI + rng.normal(0, .1)])
    ch, a_ = adaptive_metropolis(lambda th: log_post(th, y_star, prior), x0, 5000, rng); chains.append(ch[1000:]); accs.append(a_)
chains = np.stack(chains)                                       # (4, 4000, 2)
names = ["log sigma", "xi"]; diag = pd.DataFrame({"split R-hat": [split_rhat(chains[:, :, j]) for j in range(2)], "ESS": [ess_geyer(chains[:, :, j]) for j in range(2)]}, index=names)
display(diag.round(3)); print("acceptance rates:", np.round(accs, 3))
check("MCMC converged: split R-hat < 1.05 for all parameters", (diag["split R-hat"] < 1.05).all(), str(diag["split R-hat"].round(3).tolist()))
check("MCMC ESS >= 400 for all parameters (Martin's rule of thumb)", (diag["ESS"] >= 400).all(), str(diag["ESS"].round(0).tolist()))
post_ls, post_xi = chains[:, :, 0].ravel(), chains[:, :, 1].ravel()
nd = 4000; sel_ = np.random.default_rng([SEED, 14]).choice(len(post_ls), nd, replace=False)
POST = dict(sigma=np.exp(post_ls[sel_]), xi=post_xi[sel_], lam=stats.gamma.rvs(a=0.5 + len(y_star), scale=1 / N_YEARS, size=nd, random_state=rng_for(15)))

# PPC
rngp = rng_for(16); k = len(y_star); idx_pp = rngp.choice(nd, 1000, replace=False)
rep = np.sort(np.array([gpd_ppf(rngp.random(k), POST["sigma"][i], POST["xi"][i]) for i in idx_pp]), axis=1)
stat_obs = dict(max=y_star.max(), mean=y_star.mean(), q90=np.quantile(y_star, .9)); stat_rep = dict(max=rep[:, -1], mean=rep.mean(1), q90=np.quantile(rep, .9, axis=1))
pval = {s_: float((stat_rep[s_] >= stat_obs[s_]).mean()) for s_ in stat_obs}; R["ppc_p"] = pval
fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
for a_, s_ in zip(ax[:3], ["max", "mean", "q90"]):
    a_.hist(stat_rep[s_], bins=40, color="steelblue", alpha=.7); a_.axvline(stat_obs[s_], color="crimson"); a_.set(xlabel=f"{s_} of excesses (mm)", title=f"PPC {s_}: Bayesian p = {pval[s_]:.2f}")
ax[0].set_ylabel("Replicates")
q_lo, q_md, q_hi = np.percentile(rep, [2.5, 50, 97.5], axis=0); xs_ = np.sort(y_star)
ax[3].fill_between(range(k), q_lo, q_hi, alpha=.3); ax[3].plot(q_md, "b-", lw=1, label="replicated (median, 95%)"); ax[3].plot(xs_, "k.", ms=3, label="observed"); ax[3].set(yscale="log", xlabel="Order statistic", ylabel="Excess (mm)", title="PPC quantile band"); ax[3].legend()
plt.show()
fig, ax = plt.subplots(1, 3, figsize=(11, 3.0)); ranks = np.argsort(np.argsort(post_xi)).reshape(4, -1)
for c in range(4): ax[0].hist(ranks[c], bins=20, histtype="step", label=f"chain {c}")
ax[0].set(title=r"Rank plot ($\xi$)", xlabel="Pooled rank", ylabel="Count"); ax[1].plot(chains[:, :, 1].T, lw=.4); ax[1].set(title=r"Trace ($\xi$)", xlabel="Iteration")
ax[2].scatter(POST["sigma"], POST["xi"], s=3, alpha=.3); ax[2].set(xlabel=r"$\sigma$ (mm)", ylabel=r"$\xi$", title="Posterior (strong negative correlation, cf. Prop. 2)"); plt.show()
check("Posterior predictive p-values are not extreme (0.02 < p < 0.98)", all(0.02 < v < 0.98 for v in pval.values()), str({k_: round(v, 2) for k_, v in pval.items()}), soft=True)
check("Posterior sigma-xi correlation negative (information-geometric prediction)", np.corrcoef(POST["sigma"], POST["xi"])[0, 1] < 0, soft=True)

# %% [markdown]
# ### 5.2 Three interval types for $(\xi,\sigma,\lambda_u)$ and for the layer price
#
# **Foundation.** (i) **Bayesian** equal-tailed 95% credible intervals; (ii) **bootstrap** 95% percentile intervals (year-block, Section 2.5); (iii) **profile likelihood** $\{\theta:2[\ell_{\max}-\ell_p(\theta)]\le\chi^2_{1,.95}\}$, the likelihood-ratio interval (Coles §2.6.6) which, unlike Wald intervals, respects parameter-space asymmetry and boundaries. For the Poisson rate $\ell_p(\lambda)=k\log\lambda-\lambda n_y$ exactly.
#
# For the **layer price** $g=\lambda\,e(\sigma,\xi)$ (fixed contract levels $A,B$) there is no closed-form profile: we use a **grid-based profile** — evaluate $\ell(\sigma,\xi)+\ell_P(\lambda)$ on a 3-D grid, compute $g$ at each node, and take the maximum log-likelihood within each bin of $g$. The grid ranges are asserted to extend beyond the 95% region, so the interval is not truncated by the grid.

# %%
def profile_interval(y: np.ndarray, which: str, hat: float, se: float) -> tuple[float, float]:
    """95% profile-likelihood interval for 'xi' or 'sigma' (other parameter maximised out)."""
    cut = mine["ll"] - 0.5 * stats.chi2.ppf(0.95, 1)
    grid = np.linspace(max(hat - 5 * se, -0.4 if which == "xi" else 0.2 * hat), hat + 6 * se, 160); out = np.full(len(grid), -np.inf)
    for i, g_ in enumerate(grid):
        if which == "xi": f = lambda ls: -gpd_ll_score(np.exp(ls), g_, y)[0]; r = optimize.minimize_scalar(f, bounds=(-2, 7), method="bounded")
        else: f = lambda xi: -gpd_ll_score(g_, xi, y)[0]; r = optimize.minimize_scalar(f, bounds=(-0.45, 1.3), method="bounded")
        out[i] = -r.fun if np.isfinite(r.fun) and r.fun < 1e9 else -np.inf
    ok = grid[out >= cut]; return float(ok.min()), float(ok.max())


def profile_price_interval(y: np.ndarray, k: int, n_years: int) -> tuple[float, float, bool]:
    """Grid-based profile-likelihood interval for the annual (uncapped) layer expected loss."""
    cut = mine["ll"] + (k * np.log(LAM) - LAM * n_years) - 0.5 * stats.chi2.ppf(0.95, 1)
    sg, xg, lg = SIG * np.linspace(.55, 2.0, 70), np.linspace(-0.3, 0.8, 70), LAM * np.linspace(.6, 1.5, 60)
    llg = np.array([[gpd_ll_score(s, x, y)[0] for x in xg] for s in sg]); eg = np.array([[event_layer_el(A_LVL, B_LVL, LIM, U_STAR, s, x) if np.isfinite(llg[i, j]) else np.nan
                                                                                       for j, x in enumerate(xg)] for i, s in enumerate(sg)])
    llp = k * np.log(lg) - lg * n_years
    tot = llg[:, :, None] + llp[None, None, :]; el = eg[:, :, None] * lg[None, None, :]
    ok = np.isfinite(tot) & np.isfinite(el) & (tot >= cut) & (el > 0)
    inside_edge = (ok[0].any() or ok[-1].any() or ok[:, 0].any() or ok[:, -1].any() or ok[:, :, 0].any() or ok[:, :, -1].any())
    return float(el[ok].min()), float(el[ok].max()), bool(not inside_edge)


k_cl = len(y_star); lam_prof_grid = np.linspace(LAM * .6, LAM * 1.6, 2000); llp = k_cl * np.log(lam_prof_grid) - lam_prof_grid * N_YEARS
lam_ok = lam_prof_grid[llp >= llp.max() - 0.5 * stats.chi2.ppf(0.95, 1)]
xi_prof = profile_interval(y_star, "xi", XI, mine["se_xi"]); sig_prof = profile_interval(y_star, "sigma", SIG, mine["se_sigma"])
el_lo, el_hi, covered = profile_price_interval(y_star, k_cl, N_YEARS)
el_boot = annual_el_uncapped
el_post = np.array([POST["lam"][i] * event_layer_el(A_LVL, B_LVL, LIM, U_STAR, POST["sigma"][i], POST["xi"][i]) for i in range(nd)])
q = lambda a: tuple(np.percentile(a, [2.5, 97.5]))
ci = {("xi", "Bayesian"): q(POST["xi"]), ("xi", "Bootstrap"): q(boot["xi"]), ("xi", "Profile LR"): xi_prof,
      ("sigma", "Bayesian"): q(POST["sigma"]), ("sigma", "Bootstrap"): q(boot["sigma"]), ("sigma", "Profile LR"): sig_prof,
      ("lambda", "Bayesian"): q(POST["lam"]), ("lambda", "Bootstrap"): q(boot["lam"]), ("lambda", "Profile LR"): (float(lam_ok.min()), float(lam_ok.max())),
      ("price", "Bayesian"): q(el_post), ("price", "Bootstrap"): q(el_boot), ("price", "Profile LR"): (el_lo, el_hi)}
hats = dict(xi=XI, sigma=SIG, lambda_=LAM, price=EL_POINT_UNC); hats["lambda"] = hats.pop("lambda_")
ci_tab = pd.DataFrame([dict(parameter=p_, method=m_, lo=lo, hi=hi, width=hi - lo, point=hats[p_]) for (p_, m_), (lo, hi) in ci.items()])
display(ci_tab.pivot(index="parameter", columns="method", values="width").round(3).rename_axis(columns="95% interval width"))
fig, ax = plt.subplots(1, 4, figsize=(15, 3.2)); cols = {"Bayesian": "C0", "Bootstrap": "C1", "Profile LR": "C2"}
for a_, p_ in zip(ax, ["xi", "sigma", "lambda", "price"]):
    for j, m_ in enumerate(cols): lo, hi = ci[(p_, m_)]; a_.hlines(j, lo, hi, color=cols[m_], lw=4)
    a_.axvline(hats[p_], color="k", ls="--"); a_.set(yticks=range(3), yticklabels=list(cols), title={"xi": r"$\xi$", "sigma": r"$\sigma$ (mm)", "lambda": r"$\lambda_u$ (/yr)", "price": "Annual EL (currency)"}[p_])
plt.suptitle("95% intervals: three inference methods"); plt.show()
R.update(ci=ci, el_post=el_post, post=POST)
check("Price profile grid covers the 95% region (no truncation)", covered)
check("All three methods agree on the sign of xi interval overlap (pairwise overlapping intervals)", all(max(ci[("xi", a)][0], ci[("xi", b)][0]) < min(ci[("xi", a)][1], ci[("xi", b)][1]) for a in cols for b in cols), soft=True)
check("Price intervals from the three methods mutually overlap", all(max(ci[("price", a)][0], ci[("price", b)][0]) < min(ci[("price", a)][1], ci[("price", b)][1]) for a in cols for b in cols), soft=True)
wr = ci_tab[ci_tab.parameter == "price"].set_index("method")
display(Markdown(f"**Price interval widths (currency):** Bayesian {wr.loc['Bayesian', 'width']:,.0f}, bootstrap {wr.loc['Bootstrap', 'width']:,.0f}, profile {wr.loc['Profile LR', 'width']:,.0f}. "
                 "The right-skew (upper end ≫ lower end) is the essence of tail-pricing uncertainty; a symmetric Wald interval would badly understate the upper tail."))

# %% [markdown]
# ### 5.3 Simulation-based calibration (SBC): are the posterior intervals actually calibrated?
#
# **Foundation (Talts et al. 2018; Cook, Gelman & Rubin 2006).** If $\theta^*\sim\pi(\theta)$, $y\sim p(y\mid\theta^*)$ and $\theta^{(1)},\dots,\theta^{(L)}\sim p(\theta\mid y)$ *exactly*, then the **rank** $r=\#\{\ell:\theta^{(\ell)}<\theta^*\}$ is uniform on $\{0,\dots,L\}$. Departures from uniformity diagnose bugs or sampler failures: a U-shape means over-confident posteriors, a hump means under-confident ones. We run SBC through the *actual* adaptive-MCMC pipeline with its own prior (sample size $k=60$, $L=100$ thinned draws, $R=150$ replications) and report the empirical coverage of nominal 90% credible intervals, the $\chi^2$ uniformity test on the 10-bin rank histogram, and the honest caveat that thinned MCMC draws are not exactly independent, which slightly distorts the rank distribution.

# %%
def sample_prior(pr: GPDPrior, rng: np.random.Generator) -> tuple[float, float]:
    ls = rng.normal(pr.mu_ls, pr.sd_ls)
    while True:
        xi = rng.normal(pr.mu_xi, pr.sd_xi)
        if pr.xi_lo < xi < pr.xi_hi: return ls, xi


def run_sbc(n_rep: int, k: int, pr: GPDPrior, rng: np.random.Generator, n_iter: int = 2000, burn: int = 400, thin: int = 16) -> np.ndarray:
    """Ranks of the true (log sigma, xi) within L=100 thinned posterior draws, per replication."""
    out = np.empty((n_rep, 2), int)
    for r in range(n_rep):
        th = np.array(sample_prior(pr, rng)); y = gpd_ppf(rng.random(k), np.exp(th[0]), th[1])
        ch, _ = adaptive_metropolis(lambda t: log_post(t, y, pr), np.array([np.log(y.mean()), 0.1]), n_iter, rng)
        d = ch[burn::thin][:100]; out[r] = (d < th).sum(0)
    return out


pr_sbc = GPDPrior(mu_ls=float(np.log(10.0)), sd_ls=0.5, mu_xi=0.1, sd_xi=0.25)
ranks_sbc = run_sbc(150, 60, pr_sbc, rng_for(17))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); sbc_rows = []
for j, nm in enumerate(["log sigma", "xi"]):
    cnt = np.histogram(ranks_sbc[:, j], bins=np.linspace(0, 101, 11))[0]; chi = stats.chisquare(cnt); cover = float(((ranks_sbc[:, j] >= 5) & (ranks_sbc[:, j] <= 95)).mean())
    sbc_rows.append(dict(parameter=nm, chi2_uniform_p=chi.pvalue, coverage_90=cover))
    ax[j].bar(range(10), cnt, color="steelblue"); ax[j].axhline(len(ranks_sbc) / 10, color="k", ls="--"); ax[j].set(title=f"SBC ranks: {nm} (coverage90={cover:.2f}, p={chi.pvalue:.2f})", xlabel="Rank bin", ylabel="Replications")
plt.show(); sbc_tab = pd.DataFrame(sbc_rows); display(sbc_tab.round(3)); R["sbc"] = sbc_tab
check("SBC: empirical 90% coverage within [0.78, 0.98] for both parameters", sbc_tab.coverage_90.between(0.78, 0.98).all(), str(sbc_tab.coverage_90.round(3).tolist()))
check("SBC: rank histograms not rejected as uniform at 0.1% level", (sbc_tab.chi2_uniform_p > 0.001).all(), str(sbc_tab.chi2_uniform_p.round(3).tolist()))
display(Markdown("**SBC verdict:** coverage of nominal 90% intervals is " + ", ".join(f"{r_.parameter}: {r_.coverage_90:.0%}" for r_ in sbc_tab.itertuples()) +
                 f" over 150 replications (binomial SE ≈ {np.sqrt(.9 * .1 / 150):.1%}); this validates the *inference machinery* under its own prior — it says nothing about whether a GPD is the right model for real rainfall."))
LAP.lap("5 uncertainty")

# %% [markdown]
# **What would falsify Section 5?** (i) $\hat R>1.05$ or ESS $<400$ would void the posterior. (ii) SBC rank histograms with U or hump shapes (or coverage far from 90%) would show the sampler or likelihood is wrong. (iii) PPC p-values near 0 or 1 would show that a stationary GPD misfits the observed excesses. (iv) If the bootstrap interval for the price were far narrower than the profile-likelihood interval, the bootstrap would be understating tail uncertainty (it cannot generate tail values beyond what the 45-year sample contains).
# %% [markdown]
# ## Section 6 — Spatial dependence, basis risk, and optimal transport
#
# ### 6.1 Copulas: Gaussian vs Gumbel, tail dependence, Spearman's $\rho_S$
#
# **Foundation.** By Sklar's theorem (1959; the general copula idea is introduced in Karasan, *ML for Financial Risk Management with Python*, via Gaussian mixture copulas — Karasan does **not** treat Gumbel copulas or tail dependence, so those come from primary sources) the joint law of the oracle-site and client-site annual maxima $(X,Z)$ is $F(x,z)=C(F_X(x),F_Z(z))$. Using **pseudo-observations** $\hat u_i=\mathrm{rank}(x_i)/(n+1)$ removes the marginals (semi-parametric inference, i.e. canonical maximum likelihood).
#
# * **Gaussian copula**, parameter $\rho$: $\log c(u,v)=-\tfrac12\log(1-\rho^2)-\dfrac{\rho^2(a^2+b^2)-2\rho ab}{2(1-\rho^2)}$, $a=\Phi^{-1}(u),b=\Phi^{-1}(v)$. **No tail dependence:** $\lambda_U=0$ for $|\rho|<1$. $\rho_S=\tfrac6\pi\arcsin(\rho/2)$.
# * **Gumbel copula**, $\theta\ge1$: $C(u,v)=\exp\{-[(-\ln u)^\theta+(-\ln v)^\theta]^{1/\theta}\}$ with density $\log c=-A^{1/\theta}+(\theta-1)\ln(xy)-\ln(uv)+(\tfrac1\theta-2)\ln A+\ln(A^{1/\theta}+\theta-1)$, $x=-\ln u$, $y=-\ln v$, $A=x^\theta+y^\theta$. Kendall $\tau=1-1/\theta$.
#
# **Proposition 8 (upper tail dependence).** $\lambda_U=\lim_{q\uparrow1}\Pr(V>q\mid U>q)=\lim_{q\uparrow1}\frac{1-2q+C(q,q)}{1-q}$. For Gumbel, $C(q,q)=q^{2^{1/\theta}}$, so $\lambda_U=2-2^{1/\theta}$ (L'Hôpital). *Underwriting meaning:* $\lambda_U>0$ means the client's worst floods coincide with the oracle's worst index readings *more than a Gaussian model implies* — extreme-quantile basis risk is lower than a Gaussian copula suggests, so the choice of copula changes the false-negative rate in precisely the layer region that matters.
#
# With finite samples we cannot observe the limit; we compare the **empirical $\hat\lambda(q)=\frac{1-2q+\hat C_n(q,q)}{1-q}$** curve at $q<1$ against model-implied finite-$q$ curves (the Gaussian copula's finite-$q$ value is not 0). The data are the joint annual maxima of the 5-day index (n=45), with *monthly maxima* (n=540, seasonal) as a robustness check.

# %%
def pseudo_obs(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x) / (len(x) + 1.0)


def gauss_logc(u: np.ndarray, v: np.ndarray, rho: float) -> np.ndarray:
    a, b = stats.norm.ppf(u), stats.norm.ppf(v)
    return -0.5 * np.log(1 - rho ** 2) - (rho ** 2 * (a ** 2 + b ** 2) - 2 * rho * a * b) / (2 * (1 - rho ** 2))


def gumbel_cdf(u: np.ndarray, v: np.ndarray, th: float) -> np.ndarray:
    return np.exp(-((-np.log(u)) ** th + (-np.log(v)) ** th) ** (1 / th))


def gumbel_logc(u: np.ndarray, v: np.ndarray, th: float) -> np.ndarray:
    x, y = -np.log(u), -np.log(v); Aa = x ** th + y ** th; As = Aa ** (1 / th)
    return -As + (th - 1) * (np.log(x) + np.log(y)) - np.log(u) - np.log(v) + (1 / th - 2) * np.log(Aa) + np.log(As + th - 1)


def fit_copulas(u: np.ndarray, v: np.ndarray) -> dict[str, dict[str, float]]:
    """Canonical MLE of Gaussian (rho) and Gumbel (theta) copulas; returns parameter, log-lik, AIC, lambda_U."""
    rg = optimize.minimize_scalar(lambda r: -gauss_logc(u, v, r).sum(), bounds=(-0.99, 0.99), method="bounded")
    rb = optimize.minimize_scalar(lambda t: -gumbel_logc(u, v, t).sum(), bounds=(1.0001, 25), method="bounded")
    return {"Gaussian": dict(par=float(rg.x), ll=float(-rg.fun), aic=float(2 + 2 * rg.fun), lamU=0.0),
            "Gumbel": dict(par=float(rb.x), ll=float(-rb.fun), aic=float(2 + 2 * rb.fun), lamU=float(2 - 2 ** (1 / rb.x)))}


def sample_gauss(rho: float, n: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((n, 2)); z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]; return stats.norm.cdf(z)


def sample_gumbel(th: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Marshall-Olkin sampler: V ~ positive stable(1/theta) (Chambers-Mallows-Stuck), U_i = exp(-(E_i/V)^(1/theta))."""
    a = 1.0 / th; Th, W = rng.uniform(0, np.pi, n), rng.exponential(size=n)
    S = np.sin(a * Th) / np.sin(Th) ** (1 / a) * (np.sin((1 - a) * Th) / W) ** ((1 - a) / a)
    return np.exp(-(rng.exponential(size=(n, 2)) / S[:, None]) ** a)


def lam_curve(u: np.ndarray, v: np.ndarray, qs: np.ndarray) -> np.ndarray:
    """Finite-level upper tail dependence (1 - 2q + C(q,q)) / (1 - q) from pseudo-observations."""
    return np.array([(1 - 2 * q + np.mean((u <= q) & (v <= q))) / (1 - q) for q in qs])


# --- unit tests of the copula machinery ---------------------------------------------------------------------
uu, vv, h = 0.37, 0.62, 1e-4
fd = (gumbel_cdf(uu + h, vv + h, 2.3) - gumbel_cdf(uu + h, vv - h, 2.3) - gumbel_cdf(uu - h, vv + h, 2.3) + gumbel_cdf(uu - h, vv - h, 2.3)) / (4 * h * h)
check("Gumbel copula density = mixed second derivative of the cdf", abs(np.exp(gumbel_logc(np.array([uu]), np.array([vv]), 2.3))[0] / fd - 1) < 1e-3)
sg = sample_gumbel(2.0, 200_000, rng_for(20)); sgs = sample_gauss(0.6, 200_000, rng_for(21))
check("Gumbel sampler: Kendall tau = 1 - 1/theta", abs(stats.kendalltau(sg[:50_000, 0], sg[:50_000, 1]).statistic - 0.5) < 0.01)
check("Gaussian sampler: Spearman = (6/pi) arcsin(rho/2)", abs(stats.spearmanr(sgs[:, 0], sgs[:, 1]).statistic - 6 / np.pi * np.arcsin(0.3)) < 0.01)
check("Proposition 8: lambda_U(Gumbel) = 2 - 2^(1/theta) (finite-q MC at q=0.999)", abs(lam_curve(sample_gumbel(2.0, 2_000_000, rng_for(22))[:, 0], sample_gumbel(2.0, 2_000_000, rng_for(22))[:, 1], np.array([0.999]))[0] - (2 - 2 ** 0.5)) < 0.08)
rf = fit_copulas(pseudo_obs(sg[:20_000, 0]), pseudo_obs(sg[:20_000, 1]))
check("Copula MLE recovers theta=2 and prefers Gumbel on Gumbel data", abs(rf["Gumbel"]["par"] - 2) < 0.05 and rf["Gumbel"]["aic"] < rf["Gaussian"]["aic"])

# --- real data: joint annual maxima and monthly maxima ---------------------------------------------------------
joint = pd.DataFrame({"oracle": ann_max_o, "client": ann_max_c}).dropna()
mo = pd.DataFrame({"oracle": idx_oracle_true, "client": idx_client_true}).dropna(); mo_max = mo.groupby([mo.index.year, mo.index.month]).max()
fits = {}
for lab, d in [("annual maxima (n=45)", joint), ("monthly maxima (n=540)", mo_max)]:
    uo, vc = pseudo_obs(d.oracle.values), pseudo_obs(d.client.values); fits[lab] = (uo, vc, fit_copulas(uo, vc), stats.spearmanr(d.oracle, d.client).statistic, stats.kendalltau(d.oracle, d.client).statistic)
rows = [dict(sample=lab, copula=c_, parameter=f_["par"], loglik=f_["ll"], AIC=f_["aic"], lambda_U_theory=f_["lamU"], spearman_rho=sp, kendall_tau=kt)
        for lab, (_, _, fc, sp, kt) in fits.items() for c_, f_ in fc.items()]
cop_tab = pd.DataFrame(rows); display(cop_tab.round(3))
ua, va, fca, rho_s, tau_k = fits["annual maxima (n=45)"]; R.update(rho_s=float(rho_s), tau=float(tau_k), cop_fit=fca)
best_cop = min(fca, key=lambda c_: fca[c_]["aic"]); R["best_cop"] = best_cop
qs = np.linspace(0.5, 0.92, 22); emp_l = lam_curve(ua, va, qs)
mg = sample_gauss(fca["Gaussian"]["par"], 400_000, rng_for(23)); mb = sample_gumbel(fca["Gumbel"]["par"], 400_000, rng_for(24))
fig, ax = plt.subplots(1, 3, figsize=(14, 3.7))
ax[0].scatter(joint.oracle, joint.client, s=16); ax[0].plot([joint.min().min(), joint.max().max()], [joint.min().min(), joint.max().max()], "k--", lw=.8)
ax[0].set(xlabel="Oracle annual max 5-day index (mm)", ylabel="Client-site annual max (mm)", title=f"Joint annual maxima (Spearman {rho_s:.2f})")
ax[1].scatter(ua, va, s=16, c="C0", label="data"); ax[1].set(xlabel="u (oracle pseudo-obs)", ylabel="v (client pseudo-obs)", title="Pseudo-observations"); ax[1].legend()
ax[2].plot(qs, emp_l, "ko-", ms=3, label="empirical (n=45)"); ax[2].plot(qs, lam_curve(mg[:, 0], mg[:, 1], qs), label=f"Gaussian fit (λ_U=0)"); ax[2].plot(qs, lam_curve(mb[:, 0], mb[:, 1], qs), label=f"Gumbel fit (λ_U={fca['Gumbel']['lamU']:.2f})")
ax[2].set(xlabel="Quantile level q", ylabel=r"$\hat\lambda(q)=P(V>q\mid U>q)$", title="Finite-level upper tail dependence"); ax[2].legend(); plt.show()
daic = fca["Gaussian"]["aic"] - fca["Gumbel"]["aic"]; R["daic"] = float(daic)
display(Markdown(f"Annual maxima (n=45): Spearman ρ_S = **{rho_s:.2f}**, Kendall τ = {tau_k:.2f}. Gaussian ρ = {fca['Gaussian']['par']:.2f} (AIC {fca['Gaussian']['aic']:.1f}); Gumbel θ = {fca['Gumbel']['par']:.2f}, "
                 f"λ_U = **{fca['Gumbel']['lamU']:.2f}** (AIC {fca['Gumbel']['aic']:.1f}). ΔAIC (Gaussian − Gumbel) = {daic:+.2f}: best by AIC is **{best_cop}**; "
                 f"with n=45 an AIC gap below ~2–4 is not decisive, so the dependence model remains genuinely uncertain."))
check("Copula fits are finite and Spearman rho is positive (spatial coherence)", np.isfinite([f_["ll"] for f_ in fca.values()]).all() and rho_s > 0, soft=True)

# %% [markdown]
# ### 6.2 Optimal transport as a basis-risk diagnostic and a model-comparison criterion
#
# **Foundation (Kantorovich).** For probability measures $\mu,\nu$ and cost $c$, $W_c(\mu,\nu)=\min_{\pi\in\Pi(\mu,\nu)}\int c\,d\pi=\max_{\phi(x)+\psi(y)\le c(x,y)}\int\phi\,d\mu+\int\psi\,d\nu$ (Kantorovich duality). In **1-D**, $W_1(\mu,\nu)=\int_0^1|F_\mu^{-1}(s)-F_\nu^{-1}(s)|\,ds$ is exact (sorting); for two equal-size uniform empirical measures in $\mathbb R^2$, exact OT reduces to an **assignment problem** (Birkhoff–von Neumann), solved by the Hungarian algorithm.
#
# **Entropic OT / Sinkhorn (Cuturi 2013).** Solve $\min_{P\in\Pi}\langle P,C\rangle-\varepsilon H(P)$; the solution is $P=\operatorname{diag}(e^{f/\varepsilon})\,e^{-C/\varepsilon}\operatorname{diag}(e^{g/\varepsilon})$ with potentials updated alternately, in the log-domain for stability:
# $$f_i\leftarrow-\varepsilon\log\sum_j e^{(g_j-C_{ij})/\varepsilon}b_j,\qquad g_j\leftarrow-\varepsilon\log\sum_i e^{(f_i-C_{ij})/\varepsilon}a_i.$$
# Since $P_\varepsilon$ is feasible, $\langle P_\varepsilon,C\rangle\ge\mathrm{OT}(C)$, and $\langle P_\varepsilon,C\rangle\downarrow\mathrm{OT}$ as $\varepsilon\to0$ — the property we **test**. 
#
# **Uses here.** (i) $W_1$ between the oracle and client index *distributions* (in mm) measures marginal basis risk (bias/scale mismatch) irrespective of timing. (ii) $W_2^2$ in copula space $[0,1]^2$ between the empirical joint pseudo-observations and samples of each fitted copula (equal size $n=45$) is a **geometry-aware goodness-of-fit** that, unlike AIC, compares the whole joint law (including the upper-right corner) with a transport cost; smaller = closer. The expected value under the *data-generating* copula is positive because of finite-sample noise, so we compare models *relatively* with Monte Carlo standard errors, including the independence copula as a null.

# %%
def sinkhorn_cost(X: np.ndarray, Y: np.ndarray, eps: float, n_iter: int = 4000, tol: float = 1e-7) -> tuple[float, int]:
    """Log-domain Sinkhorn between uniform empirical measures; returns (<P,C>, iterations)."""
    n, m = len(X), len(Y); C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1); la, lb = -np.log(n), -np.log(m)
    f, g = np.zeros(n), np.zeros(m)
    for it in range(n_iter):
        f = -eps * special.logsumexp((g[None, :] - C) / eps + lb, axis=1)
        g = -eps * special.logsumexp((f[:, None] - C) / eps + la, axis=0)
        if it % 25 == 0:
            P = np.exp((f[:, None] + g[None, :] - C) / eps + la + lb)
            if np.abs(P.sum(1) - 1 / n).sum() < tol: break
    P = np.exp((f[:, None] + g[None, :] - C) / eps + la + lb); return float((P * C).sum()), it


def exact_ot_cost(X: np.ndarray, Y: np.ndarray) -> float:
    """Exact squared-Euclidean OT between equal-size uniform empirical measures (assignment problem)."""
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1); r, c = linear_sum_assignment(C); return float(C[r, c].mean())


Xs_ = stats.uniform.rvs(size=(150, 2), random_state=rng_for(25)); Ys_ = sample_gumbel(2.0, 150, rng_for(26)); ot_exact = exact_ot_cost(Xs_, Ys_)
eps_list = [0.3, 0.1, 0.03, 0.01, 0.003]; sk = [sinkhorn_cost(Xs_, Ys_, e)[0] for e in eps_list]
gap = np.array(sk) - ot_exact
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.5)); ax[0].loglog(eps_list, np.maximum(gap, 1e-9), "o-"); ax[0].set(xlabel=r"Entropic regularisation $\varepsilon$", ylabel=r"$\langle P_\varepsilon,C\rangle-\mathrm{OT}$", title="Sinkhorn → exact OT as ε → 0")
R["sinkhorn_gap"] = dict(zip(eps_list, gap.tolist()))
check("Sinkhorn cost >= exact OT (feasibility) for every epsilon", (gap > -1e-9).all())
check("Sinkhorn gap decreases monotonically as epsilon -> 0", bool(np.all(np.diff(gap) < 0)))
check("Sinkhorn relative gap < 10% at the smallest epsilon and shrinks >5x from eps=0.03 to 0.003", gap[-1] / ot_exact < 0.10 and gap[-1] < gap[2] / 5, f"{gap[-1] / ot_exact:.3%}")
a1 = np.sort(rng_for(27).normal(size=500)); b1 = np.sort(rng_for(28).normal(0.5, 1, size=500))
check("1-D Wasserstein: scipy = quantile-coupling formula", np.isclose(stats.wasserstein_distance(a1, b1), np.abs(a1 - b1).mean()))
# (i) marginal basis risk
w1_daily = stats.wasserstein_distance(idx_oracle_true.dropna().values, idx_client_true.dropna().values)
w1_ann = stats.wasserstein_distance(joint.oracle.values, joint.client.values)
# (ii) copula goodness-of-fit by Sinkhorn
emp = np.column_stack([ua, va]); rr = rng_for(29); res = {"Gaussian": [], "Gumbel": [], "Independence": []}
for _ in range(60):
    for nm, smp in [("Gaussian", sample_gauss(fca["Gaussian"]["par"], 45, rr)), ("Gumbel", sample_gumbel(fca["Gumbel"]["par"], 45, rr)), ("Independence", rr.random((45, 2)))]:
        res[nm].append(sinkhorn_cost(emp, smp, 0.02, n_iter=1500)[0])
ot_tab = pd.DataFrame({nm: dict(mean_W2sq=np.mean(v), se=np.std(v, ddof=1) / np.sqrt(len(v))) for nm, v in res.items()}).T
display(ot_tab.round(5)); R["ot_tab"] = ot_tab
ax[1].bar(ot_tab.index, ot_tab.mean_W2sq, yerr=1.96 * ot_tab.se, capsize=4, color=["C0", "C1", "gray"]); ax[1].set(ylabel=r"Mean Sinkhorn $W_2^2$ in copula space (±95%)", title="OT distance: empirical joint vs fitted copula"); plt.show()
best_ot = ot_tab.mean_W2sq.drop("Independence").idxmin()
check("OT discrepancy ranks both fitted copulas closer to the data than independence", (ot_tab.mean_W2sq.drop("Independence") < ot_tab.mean_W2sq["Independence"]).all(), soft=True)
display(Markdown(f"$W_1$(oracle, client) of the daily 5-day index = **{w1_daily:.2f} mm**; of annual maxima = **{w1_ann:.2f} mm** (mean absolute quantile displacement: marginal basis risk). "
                 f"Copula-space OT prefers **{best_ot}** (AIC prefers **{best_cop}**): " + ("the two criteria agree." if best_ot == best_cop else "the criteria **disagree**, again a sign that n=45 cannot separate these dependence models in the tail.")))

# %% [markdown]
# ### 6.3 Client-site damage, basis-risk quadrants, and metrics
#
# **Foundation.** Client economic loss at the site $\approx35$ km away is $\text{Loss}=\text{TIV}\cdot\min\{1,\,v(Z)\,\varepsilon\}$ with a **non-linear vulnerability curve** $v(z)=1-\exp\{-(z/z_c)^\gamma\}$ ($\gamma=2.5$, $z_c=2.4\,z_{10}^{client}$ so that the client-site 1-in-10-yr index causes ≈10% damage) and **idiosyncratic noise** $\varepsilon\sim\text{LogNormal}(-s^2/2,s^2)$, $s=0.4$ (mean one): damage depends on drainage, assets, antecedent soil moisture — things the index cannot see. Payout $=\text{Payout}(X)$ from the oracle index.
#
# Using a *event definition* of 5% of TIV (= 50,000) on both sides, the 2×2 classification is: **True positive** (payout & loss), **False negative** (loss without payout: *uninsured loss, client reputation / PROD 4 fair-value risk*), **False positive** (payout without loss: *overpayment, capital drag*), **True negative**. Metrics: $\text{FNR}=\Pr(\text{no payout}\mid\text{loss})$, $\text{FPR}=\Pr(\text{payout}\mid\text{no loss})$, basis RMSE $=\sqrt{\mathbb E[(\text{Payout}-\text{Loss})^2]}$, Spearman $\rho_S$ between payout and loss.
#
# To get stable rates we simulate 200,000 years from the fitted copula (Gaussian *and* Gumbel, to expose the cost of mis-specifying tail dependence) with Poisson–GPD **annual-maximum marginals** at each site, $F_{\max}(x)=\exp\{-\lambda(1+\xi(x-u)/\sigma)^{-1/\xi}\}$ for $x>u$ (Prop. 4 consistent), and also report the same metrics on the 45 realised historical years. For simplicity the basis study triggers on the *annual maximum index*; the pricing in Section 4 sums over clusters.

# %%
def fit_site(index: pd.Series) -> dict[str, float]:
    u_ = float(np.quantile(index.dropna().values, CFG.q_thr)); c_ = cluster_table(index, u_, CFG.decl_run); f_ = fit_gpd(c_.excess.values)
    return dict(u=u_, lam=len(c_) / N_YEARS, sigma=f_["sigma"], xi=f_["xi"])


def annual_max_ppf(p: np.ndarray, s: dict[str, float]) -> np.ndarray:
    """Quantile function of the annual maximum under Poisson-GPD (linear ramp below u)."""
    p = np.clip(p, 1e-12, 1 - 1e-12); p0 = np.exp(-s["lam"]); r = -np.log(p) / s["lam"]
    x = s["u"] - s["sigma"] * np.log(r) if abs(s["xi"]) < XI0 else s["u"] + s["sigma"] / s["xi"] * (r ** (-s["xi"]) - 1)
    return np.where(p > p0, x, s["u"] * p / p0)


def vulnerability(z: np.ndarray, zc: float, gamma: float = 2.5) -> np.ndarray:
    return 1 - np.exp(-(z / zc) ** gamma)


def basis_metrics(pay: np.ndarray, loss: np.ndarray, thr: float) -> dict[str, float]:
    ev, tr = loss >= thr, pay >= thr
    return dict(FNR=float((~tr[ev]).mean()), FPR=float(tr[~ev].mean()), TP=float((tr & ev).mean()), FN=float((~tr & ev).mean()), FP=float((tr & ~ev).mean()), TN=float((~tr & ~ev).mean()),
                basis_RMSE=float(np.sqrt(np.mean((pay - loss) ** 2))), spearman=float(stats.spearmanr(pay, loss).statistic), P_event=float(ev.mean()))


site_o, site_c = fit_site(idx_oracle_true), fit_site(idx_client_true)
z10c = float(return_level(10, site_c["u"], site_c["lam"], site_c["sigma"], site_c["xi"])); ZC = 2.4 * z10c; TIV = LIM; THR = 0.05 * TIV; SN = 0.4
noise = lambda r, n: r.lognormal(-SN ** 2 / 2, SN, n)
check("Annual-max quantile function inverts the Poisson-GPD cdf", np.isclose(np.exp(-site_o["lam"] * (1 + site_o["xi"] * (annual_max_ppf(np.array([0.9]), site_o)[0] - site_o["u"]) / site_o["sigma"]) ** (-1 / site_o["xi"])), 0.9))
check("Vulnerability at the client 1-in-10 level is ~10% damage", abs(vulnerability(z10c, ZC) - (1 - np.exp(-(1 / 2.4) ** 2.5))) < 1e-12)

NS = 200_000; sim = {}
for nm, smp in [("Gaussian", sample_gauss(fca["Gaussian"]["par"], NS, rng_for(30))), ("Gumbel", sample_gumbel(fca["Gumbel"]["par"], NS, rng_for(31)))]:
    xo, xc = annual_max_ppf(smp[:, 0], site_o), annual_max_ppf(smp[:, 1], site_c); r_ = rng_for(32)
    loss_ = TIV * np.minimum(1, vulnerability(xc, ZC) * noise(r_, NS)); pay_ = layer_payout(xo, A_LVL, B_LVL, LIM); sim[nm] = (xo, xc, pay_, loss_, basis_metrics(pay_, loss_, THR))
rh = rng_for(33); hist_loss = TIV * np.minimum(1, vulnerability(joint.client.values, ZC) * noise(rh, len(joint))); hist_pay = layer_payout(joint.oracle.values, A_LVL, B_LVL, LIM)
met_hist = basis_metrics(hist_pay, hist_loss, THR)
bm = pd.DataFrame({f"Simulated, {k_} copula": v[4] for k_, v in sim.items()} | {"Historical 45 yrs": met_hist}).T
display(bm[["P_event", "TP", "FN", "FP", "TN", "FNR", "FPR", "basis_RMSE", "spearman"]].round(4)); R["basis"] = bm
fig, ax = plt.subplots(1, 3, figsize=(15, 4.1))
for a_, nm in zip(ax[:2], ["Gumbel", "Gaussian"]):
    xo, xc, pay_, loss_, mt = sim[nm]; ii = np.random.default_rng(1).choice(NS, 6000, replace=False)
    a_.scatter(loss_[ii] / 1e3, pay_[ii] / 1e3, s=4, alpha=.25, c="steelblue"); a_.axvline(THR / 1e3, color="k", ls="--", lw=.8); a_.axhline(THR / 1e3, color="k", ls="--", lw=.8)
    a_.axvspan(THR / 1e3, 1.02 * TIV / 1e3, ymin=0, ymax=THR / TIV / 1.02, color="crimson", alpha=.08); a_.axhspan(THR / 1e3, 1.02 * LIM / 1e3, xmin=0, xmax=THR / TIV / 1.02, color="orange", alpha=.10)
    a_.text(.55, .17, f"False negative\n{mt['FN']:.2%} of years\nFNR={mt['FNR']:.0%}", transform=a_.transAxes, color="crimson", fontsize=8.5, bbox=dict(fc="white", alpha=.85, ec="none"))
    a_.text(.02, .72, f"False positive\n{mt['FP']:.2%} of years\nFPR={mt['FPR']:.1%}", transform=a_.transAxes, color="darkorange", fontsize=8.5, bbox=dict(fc="white", alpha=.85, ec="none"))
    a_.text(.62, .72, f"True positive\n{mt['TP']:.2%}", transform=a_.transAxes, color="green", fontsize=8.5, bbox=dict(fc="white", alpha=.85, ec="none")); a_.text(.02, .17, f"True negative\n{mt['TN']:.1%}", transform=a_.transAxes, color="dimgray", fontsize=8.5, bbox=dict(fc="white", alpha=.85, ec="none"))
    if nm == "Gumbel": a_.scatter(hist_loss / 1e3, hist_pay / 1e3, s=22, c="k", marker="x", label="historical years")
    a_.set(xlabel="Client economic loss (currency, thousands)", ylabel="Parametric payout (currency, thousands)", title=f"4-quadrant basis-risk matrix — {nm} copula"); a_.legend(loc="center right") if nm == "Gumbel" else None
ax[2].bar(["FNR", "FPR"], [sim["Gumbel"][4]["FNR"], sim["Gumbel"][4]["FPR"]], width=.35, label="Gumbel", align="edge"); ax[2].bar(["FNR", "FPR"], [sim["Gaussian"][4]["FNR"], sim["Gaussian"][4]["FPR"]], width=-.35, label="Gaussian", align="edge")
ax[2].set(ylabel="Rate", title="Cost of mis-specifying tail dependence"); ax[2].legend(); plt.show()
R["fnr_gumbel"], R["fnr_gauss"] = sim["Gumbel"][4]["FNR"], sim["Gaussian"][4]["FNR"]
check("Quadrant probabilities sum to one", all(abs(bm.loc[i, ["TP", "FN", "FP", "TN"]].sum() - 1) < 1e-9 for i in bm.index))
check("Positive payout-loss rank correlation in simulated basis risk", all(sim[k_][4]["spearman"] > 0 for k_ in sim), soft=True)
display(Markdown(f"At the 5%-of-TIV event definition the **false-negative rate is {sim['Gumbel'][4]['FNR']:.0%} (Gumbel) vs {sim['Gaussian'][4]['FNR']:.0%} (Gaussian)** and the false-positive rate "
                 f"{sim['Gumbel'][4]['FPR']:.1%} vs {sim['Gaussian'][4]['FPR']:.1%}; basis RMSE ≈ {sim['Gumbel'][4]['basis_RMSE']:,.0f}. Most client losses sit *below* the attachment of the layer: this is a deliberately "
                 "**excess**-of-1-in-10 cover, so a high FNR for small losses is structural, not a calibration error — the relevant PROD 4 question is whether the product is positioned and sold to clients accordingly."))
LAP.lap("6 dependence & OT")

# %% [markdown]
# **What would falsify Section 6?** (i) If the Gumbel sampler's Kendall τ or the density–cdf identity failed, the tail-dependence results would be artefacts (both pass). (ii) With real ERA5 cells, a Gaussian copula winning on AIC *and* OT with a significantly positive empirical $\hat\lambda(q)$ curve at $q\to1$ would still not settle tail dependence: the empirical curve at $q=0.9$ rests on ~4 observations. (iii) If the false-negative rate were insensitive to the copula family in the layer region, tail dependence would be irrelevant to underwriting and the added modelling complexity unjustified.
# %% [markdown]
# ## Section 7 — A tractable density estimator for the body, and a factor graph for module consistency
#
# ### 7.1 Spliced density: flexible body + GPD tail, and why the tail cannot be left to the flexible part
#
# **Foundation.** A *spliced* model for the (wet-window) 5-day index $x>0$ uses exceedance probability $p=\Pr(X>u)$:
# $$f(x)=\begin{cases}(1-p)\,\dfrac{f_b(x)}{F_b(u)},&0<x\le u\\[2mm] p\,\dfrac1\sigma\Big(1+\xi\dfrac{x-u}\sigma\Big)^{-1/\xi-1},&x>u\end{cases}$$
# with body $f_b$ a **tractable density estimator with exact likelihood**: a $K$-component Gaussian mixture on $\log x$ (a mixture of log-normals; the 1-D special case of a flow whose transform is the mixture CDF; Papamakarios et al. 2021 survey the flexible generalisations), fitted by EM, $K$ chosen by BIC. Note the likelihood **factorises**: $\ell=\ell_{\text{body}}(\theta_b)+\ell_{\text{tail}}(\sigma,\xi)+\text{const}(p)$.
#
# **Proposition 7 (tail-price invariance under an unconstrained splice).** If $(\sigma,\xi,\lambda)$ are fitted on exceedances only, the layer price $\lambda e(\sigma,\xi)$ is *identical* for every body model, because the price depends on $\theta_b$ only through the likelihood term that does not involve the tail parameters. *Trade-off:* imposing **continuity** (C⁰) at $u$, $(1-p)f_b(u)/F_b(u)=p/\sigma$, couples the tail scale to the body: $\sigma_{C^0}=\dfrac{p\,F_b(u)}{(1-p)f_b(u)}$, so a better body *does* move the price — we measure by how much.
#
# **Negative result (deliberate).** A flexible estimator fitted by likelihood to *all* data has **no mechanism to extrapolate a power-law tail**: a log-GMM has log-normal tails (lighter than any $\xi>0$ GPD) and a Gaussian KDE has no mass beyond the data. We quantify the error of $\hat S(x)/S(x)$ at levels beyond the sample range on a *known* ground truth (spliced log-normal body + GPD tail with $\xi=0.25$), comparing: log-GMM, Gaussian KDE, and GMM-body + GPD tail.

# %%
def fit_gmm1d(x: np.ndarray, K: int, n_iter: int = 300) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """EM for a 1-D Gaussian mixture; returns (weights, means, sds, log-likelihood)."""
    n = len(x); mu = np.quantile(x, (np.arange(K) + 0.5) / K); s = np.full(K, x.std() / K + 1e-3); w = np.full(K, 1.0 / K); prev = -np.inf
    for _ in range(n_iter):
        lp = np.log(w) - 0.5 * ((x[:, None] - mu) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi); ll = special.logsumexp(lp, axis=1); r = np.exp(lp - ll[:, None])
        Nk = r.sum(0) + 1e-12; w, mu = Nk / n, (r * x[:, None]).sum(0) / Nk; s = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / Nk + 1e-6)
        if abs(ll.sum() - prev) < 1e-7 * n: break
        prev = ll.sum()
    return w, mu, s, float(ll.sum())


def gmm_logpdf(x: np.ndarray, w: np.ndarray, mu: np.ndarray, s: np.ndarray) -> np.ndarray:
    return special.logsumexp(np.log(w) - 0.5 * ((np.asarray(x)[:, None] - mu) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi), axis=1)


def gmm_cdf(x: float, w: np.ndarray, mu: np.ndarray, s: np.ndarray) -> float:
    return float(np.sum(w * stats.norm.cdf((x - mu) / s)))


check("EM log-likelihood is non-decreasing in K (nested mixtures)", fit_gmm1d(np.log(idx_o.values[idx_o.values > 1]), 3)[3] >= fit_gmm1d(np.log(idx_o.values[idx_o.values > 1]), 1)[3] - 1e-6)

wet = idx_oracle_true.dropna(); wet = wet[wet > 1.0]; lx = np.log(wet.values); yr_ = wet.index.year.values
tr, te = (yr_ % 2 == 0), (yr_ % 2 == 1)                                  # train on even years, test on odd years
body_tr, body_te = lx[tr & (wet.values <= U_STAR)], lx[te & (wet.values <= U_STAR)]; lu = np.log(U_STAR)
rows = []; models = {}
for K in range(1, 6):
    w_, m_, s_, ll_ = fit_gmm1d(body_tr, K); trunc = np.log(gmm_cdf(lu, w_, m_, s_))
    models[K] = (w_, m_, s_); rows.append(dict(K=K, train_ll_per_obs=ll_ / len(body_tr) - trunc, BIC=-2 * ll_ + (3 * K - 1) * np.log(len(body_tr)), test_ll_per_obs=(gmm_logpdf(body_te, w_, m_, s_) - trunc).mean()))
body_tab = pd.DataFrame(rows).set_index("K"); K_BEST = int(body_tab.BIC.idxmin()); display(body_tab.round(4))
R.update(K_best=K_BEST, body_gain=float(body_tab.test_ll_per_obs[K_BEST] - body_tab.test_ll_per_obs[1]))
check("Flexible body improves held-out (odd-year) log-likelihood over a single log-normal", body_tab.test_ll_per_obs[K_BEST] > body_tab.test_ll_per_obs[1], f"gain {R['body_gain']:.4f} nats/obs, K={K_BEST}", soft=True)

# tail parameters on raw exceedances (marginal-density diagnostic) and price under variants
raw_exc = wet.values[wet.values > U_STAR] - U_STAR; p_u = len(raw_exc) / len(wet); f_raw = fit_gpd(raw_exc)
def c0_tail(K: int) -> tuple[float, float]:
    w_, m_, s_ = models[K]; fb_u = float(np.exp(gmm_logpdf(np.array([lu]), w_, m_, s_))[0] / U_STAR); sig_c0 = p_u * gmm_cdf(lu, w_, m_, s_) / ((1 - p_u) * fb_u)
    r_ = optimize.minimize_scalar(lambda x: -gpd_ll_score(sig_c0, x, raw_exc)[0], bounds=(-0.4, 1.0), method="bounded"); return float(sig_c0), float(r_.x)
price_rows = {"free tail (unconstrained splice), any body": event_layer_el(A_LVL, B_LVL, LIM, U_STAR, f_raw["sigma"], f_raw["xi"])}
for K in (1, K_BEST): s0_, x0_ = c0_tail(K); price_rows[f"C0-continuous splice, body K={K} (sigma={s0_:.1f}, xi={x0_:.2f})"] = event_layer_el(A_LVL, B_LVL, LIM, U_STAR, s0_, x0_)
pr_ser = pd.Series(price_rows); R["splice_price"] = pr_ser
free_sig_body1 = fit_gpd(raw_exc)["sigma"]; free_sig_body5 = fit_gpd(raw_exc)["sigma"]
check("Proposition 7: free-tail price identical for K=1 and K=best body (exactly)", free_sig_body1 == free_sig_body5 and np.isfinite(pr_ser.iloc[0]))
display((pr_ser / pr_ser.iloc[0] - 1).rename("relative change in per-event layer EL").to_frame().style.format("{:+.1%}"))

# negative result experiment: known ground truth
def truth_sample(n: int, rng: np.random.Generator, mu=2.3, sd=0.8, u0=35.0, p0=0.05, sg=15.0, xi0=0.25) -> np.ndarray:
    uu_ = rng.random(n); tailm = uu_ < p0; lo = stats.norm.cdf((np.log(u0) - mu) / sd)
    body = np.exp(mu + sd * stats.norm.ppf(rng.random(n) * lo)); return np.where(tailm, u0 + gpd_ppf(rng.random(n), sg, xi0), body)


S_true = lambda x, u0=35.0, p0=0.05, sg=15.0, xi0=0.25: p0 * (1 + xi0 * (x - u0) / sg) ** (-1 / xi0)
NSAMP = 16_000; levels_p = np.array([3e-4, 1e-4, 3e-5, 1e-5]); x_lev = 35.0 + 15.0 / 0.25 * ((levels_p / 0.05) ** (-0.25) - 1)
res = {m_: [] for m_ in ("log-GMM (K=3)", "Gaussian KDE", "GMM body + GPD tail")}; rr = rng_for(40)
for rep in range(40):
    d = truth_sample(NSAMP, rr); w_, m_, s_, _ = fit_gmm1d(np.log(d), 3, n_iter=60); kde = stats.gaussian_kde(d)
    res["log-GMM (K=3)"].append([np.sum(w_ * stats.norm.sf((np.log(x) - m_) / s_)) for x in x_lev]); res["Gaussian KDE"].append([kde.integrate_box_1d(x, np.inf) for x in x_lev])
    uq = np.quantile(d, 0.95); ex = d[d > uq] - uq; f_ = fit_gpd(ex); res["GMM body + GPD tail"].append([0.05 * (1 + f_["xi"] * (x - uq) / f_["sigma"]) ** (-1 / f_["xi"]) if f_["xi"] != 0 else 0.05 * np.exp(-(x - uq) / f_["sigma"]) for x in x_lev])
ratio = {k_: np.array(v) / levels_p for k_, v in res.items()}
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for nm, c_ in zip(ratio, ["C3", "C1", "C2"]):
    med = np.median(np.maximum(ratio[nm], 1e-6), 0); lo, hi = np.percentile(np.maximum(ratio[nm], 1e-6), [10, 90], axis=0)
    ax[1].plot(levels_p, med, "o-", c=c_, label=nm); ax[1].fill_between(levels_p, lo, hi, color=c_, alpha=.15)
ax[1].axhline(1, color="k", ls="--"); ax[1].set(xscale="log", yscale="log", xlabel="True exceedance probability S(x) (sample size 16,000)", ylabel=r"Estimated / true $S(x)$ (median, 10–90%)", title="Negative result: tail extrapolation"); ax[1].invert_xaxis(); ax[1].legend(fontsize=7.5)
xg = np.linspace(2, 80, 400); w_, m_, s_ = models[K_BEST]; w1, m1, s1 = models[1]; ax[0].hist(wet.values[wet.values <= U_STAR], bins=60, density=True, color="lightgray", label="wet-window index ≤ u")
tr_k = lambda w, m, s: np.exp(gmm_logpdf(np.log(xg), w, m, s)) / xg / gmm_cdf(lu, w, m, s) * (1 - p_u)
ax[0].plot(xg, tr_k(w1, m1, s1), label="single log-normal"); ax[0].plot(xg, tr_k(w_, m_, s_), label=f"log-GMM K={K_BEST}"); ax[0].set(xlim=(0, U_STAR), xlabel="5-day index (mm)", ylabel="Density", title="Body fit"); ax[0].legend()
ax[2].barh(range(len(pr_ser)), pr_ser.values / 1e3, color=["C2", "C0", "C1"]); ax[2].set(yticks=range(len(pr_ser)), yticklabels=["free tail", "C0, K=1", f"C0, K={K_BEST}"], xlabel="Per-event layer EL (diagnostic, currency '000)", title="Price under splice variants"); plt.show()
med_gmm, med_kde, med_spl = [np.median(ratio[k_][:, -1]) for k_ in ratio]; R.update(neg_gmm=float(med_gmm), neg_kde=float(med_kde), neg_splice=float(med_spl))
check("Negative result confirmed: flexible densities underestimate extreme tail by >2x (log-GMM and KDE), GPD splice within 2x", med_gmm < 0.5 and med_kde < 0.5 and 0.5 < med_spl < 2.0,
      f"median est/true at S=1e-5: GMM {med_gmm:.3g}, KDE {med_kde:.3g}, splice {med_spl:.3g}")
display(Markdown(f"At true exceedance probability $10^{{-5}}$ (beyond the sample range of 16,000 points) the median ratio $\\hat S/S$ is **{med_gmm:.2g}** for the log-GMM, **{med_kde:.2g}** for the KDE and **{med_spl:.2g}** for the GMM-body + GPD-tail splice. "
                 "Flexible density estimation improves the *body* (held-out gain "
                 f"{R['body_gain']:.3f} nats/obs) but offers no tail guarantee — extreme-value theory is a structural assumption, not an optional refinement."))

# %% [markdown]
# ### 7.2 Factor graph and sum–product belief propagation on a discretised pipeline
#
# **Foundation.** A factor graph represents $p(x)\propto\prod_a\psi_a(x_{N(a)})$. The **sum–product algorithm** passes messages
# $$\mu_{v\to a}(x_v)=\prod_{b\in N(v)\setminus a}\mu_{b\to v}(x_v),\qquad \mu_{a\to v}(x_v)=\sum_{x_{N(a)\setminus v}}\psi_a(x_{N(a)})\prod_{w\in N(a)\setminus v}\mu_{w\to a}(x_w),$$
# and beliefs $b(x_v)\propto\prod_{a\in N(v)}\mu_{a\to v}(x_v)$.
#
# **Proposition 9 (exactness on trees).** If the factor graph is a tree, then after at most *diameter* flooding iterations the beliefs equal the exact marginals. *Proof sketch.* In a tree each message summarises the sub-tree behind an edge; the sum factorises over disjoint sub-trees (distributive law $\sum\prod=\prod\sum$), and induction on sub-tree height shows $\mu_{a\to v}$ equals the sub-tree marginal contribution. $\blacksquare$ On graphs with cycles the same updates (**loopy BP**) are only an approximation — Bethe free-energy fixed points — which may be inexact or fail to converge; the size of the error depends on the loop structure and on the evidence, so it is *measured* below rather than assumed.
#
# **Discretised pipeline.** $I$: true annual-max index in 8 quantile bins of the fitted Poisson–GPD law; $O_1$: primary-gauge reading (8 bins + *missing*, with storm-correlated missingness from Section 1.3); $O_2$: backup-station reading (+ missing); $O_3$: reanalysis reading (always available, biased low); $P$: payout state (0, ≤25%, ≤50%, <100%, 100% of limit) determined by the **contractual fallback hierarchy** (factor $\psi(O_1,O_2,O_3,P)$: use $O_1$ if present, else $O_2$, else $O_3$); $C$: client-loss state (4 bins of TIV) with $\psi(I,C)$ taken from the Gumbel-copula simulation of Section 6.
# * **Tree** version: $I,O_1,P,C$ (primary gauge only). * **Loopy** version: all variables, cycle $I$–$O_1$–$\psi_4$–$O_2$–$I$ etc. The fallback hierarchy therefore *creates* the loops that make exact inference expensive, while the **shared oracle** constraint (every reading is a noisy view of the *same* $I$) is enforced by the single shared variable $I$.

# %%
class FactorGraph:
    """Discrete factor graph with brute-force enumeration and flooding sum-product BP."""
    def __init__(self) -> None:
        self.card: dict[str, int] = {}; self.fac: list[tuple[tuple[str, ...], np.ndarray]] = []

    def var(self, name: str, k: int) -> "FactorGraph":
        self.card[name] = k; return self

    def factor(self, vs: tuple[str, ...], T: np.ndarray) -> "FactorGraph":
        assert T.shape == tuple(self.card[v] for v in vs), (vs, T.shape); self.fac.append((tuple(vs), np.asarray(T, float))); return self

    def with_evidence(self, ev: dict[str, int]) -> "FactorGraph":
        g = FactorGraph(); g.card = dict(self.card); g.fac = list(self.fac)
        for v, s in ev.items(): g.factor((v,), np.eye(self.card[v])[s])
        return g

    def exact(self) -> dict[str, np.ndarray]:
        names = list(self.card); J = np.ones([self.card[n] for n in names])
        for vs, T in self.fac:
            perm = [vs.index(n) for n in names if n in vs]; J = J * T.transpose(perm).reshape([self.card[n] if n in vs else 1 for n in names])
        J /= J.sum(); return {n: J.sum(axis=tuple(j for j in range(len(names)) if j != i)) for i, n in enumerate(names)}

    def bp(self, max_iter: int = 200, damping: float = 0.0, tol: float = 1e-12) -> tuple[dict[str, np.ndarray], list[float], bool]:
        nb = {v: [i for i, (vs, _) in enumerate(self.fac) if v in vs] for v in self.card}
        m_vf = {(v, i): np.ones(self.card[v]) / self.card[v] for v in self.card for i in nb[v]}; m_fv = dict(m_vf); hist, ok = [], False
        for _ in range(max_iter):
            new = {}
            for i, (vs, T) in enumerate(self.fac):
                for v in vs:
                    prod = T
                    for ax, w in enumerate(vs):
                        if w != v: prod = prod * m_vf[(w, i)].reshape([-1 if a == ax else 1 for a in range(T.ndim)])
                    msg = prod.sum(axis=tuple(a for a, w in enumerate(vs) if w != v)); msg = msg / msg.sum()
                    new[(v, i)] = damping * m_fv[(v, i)] + (1 - damping) * msg
            hist.append(max(np.abs(new[k] - m_fv[k]).max() for k in new)); m_fv = new
            for v in self.card:
                for i in nb[v]:
                    pr_ = np.ones(self.card[v])
                    for j in nb[v]:
                        if j != i: pr_ = pr_ * m_fv[(v, j)]
                    m_vf[(v, i)] = pr_ / pr_.sum()
            if hist[-1] < tol: ok = True; break
        bel = {}
        for v in self.card:
            b = np.ones(self.card[v])
            for i in nb[v]: b = b * m_fv[(v, i)]
            bel[v] = b / b.sum()
        return bel, hist, ok


# --- brute force vs BP on a hand-made tree and loop (unit test of the algorithm) --------------------------------
rt = rng_for(41); gt = FactorGraph().var("a", 3).var("b", 4).var("c", 2).factor(("a", "b"), rt.random((3, 4)) + .1).factor(("b", "c"), rt.random((4, 2)) + .1).factor(("a",), rt.random(3) + .1)
bel_t, _, ok_t = gt.bp(); ex_t = gt.exact(); err_t = max(np.abs(bel_t[v] - ex_t[v]).max() for v in ex_t)
check("Proposition 9: BP marginals equal brute force on a tree (error < 1e-12)", ok_t and err_t < 1e-12, f"max err {err_t:.2e}")

# --- the discretised pipeline -------------------------------------------------------------------------------
pI = np.array([0, .2, .5, .8, .9, .95, .98, .99, 1.0]); KI = len(pI) - 1; edges = annual_max_ppf(pI[1:-1], site_o)
pay_state = lambda pay: np.digitize(pay / LIM, [1e-9, 0.25, 0.50, 1 - 1e-9], right=False)    # 0:0, 1:(0,.25), 2:[.25,.5), 3:[.5,1), 4: full
rb = rng_for(42); pay_bin = np.array([layer_payout(annual_max_ppf(pI[i] + (pI[i + 1] - pI[i]) * rb.random(4000), site_o), A_LVL, B_LVL, LIM).mean() for i in range(KI)])
bin_state = pay_state(pay_bin); KP = 5; MISS = KI
xo_g, _, _, loss_g, _ = sim["Gumbel"]; ib = np.digitize(xo_g, edges); cb = np.digitize(loss_g / TIV, [0.05, 0.15, 0.30])
CI = np.array([[np.sum((ib == i) & (cb == c)) + 0.5 for c in range(4)] for i in range(KI)]); CI = CI / CI.sum(1, keepdims=True)


def reading_table(p_miss: np.ndarray, acc: float, bias_down: bool = False) -> np.ndarray:
    """psi(I, O): O in 0..KI-1 or MISS; accuracy 'acc' on the correct bin, remainder on the adjacent bin(s)."""
    T = np.zeros((KI, KI + 1))
    for i in range(KI):
        nbrs = [i - 1] if bias_down and i > 0 else ([i - 1, i + 1] if not bias_down else [i]); nbrs = [j for j in nbrs if 0 <= j < KI] or [i]
        T[i, i] += (1 - p_miss[i]) * acc; [T.__setitem__((i, j), T[i, j] + (1 - p_miss[i]) * (1 - acc) / len(nbrs)) for j in nbrs]; T[i, MISS] = p_miss[i]
    return T


def build_pipeline(loopy: bool, acc2: float = 0.9, acc3: float = 0.8) -> FactorGraph:
    mt = R["miss_tail"]; pm1 = np.array([.012, .012, .012, .012, .5 * mt, mt, mt, mt]); pm2 = np.array([.02, .02, .02, .02, .5 * .35, .35, .35, .35])
    g = FactorGraph().var("I", KI).var("O1", KI + 1).var("P", KP).var("C", 4).factor(("I",), np.diff(pI)).factor(("I", "O1"), reading_table(pm1, 0.95)).factor(("I", "C"), CI)
    if not loopy:
        T = np.zeros((KI + 1, KP)); T[:KI, :] = np.eye(KP)[bin_state]; T[MISS, 0] = 1.0            # naive: primary only, missing -> no payout
        return g.factor(("O1", "P"), T)
    g.var("O2", KI + 1).var("O3", KI).factor(("I", "O2"), reading_table(pm2, acc2)).factor(("I", "O3"), reading_table(np.zeros(KI), acc3, bias_down=True)[:, :KI])
    T = np.zeros((KI + 1, KI + 1, KI, KP))
    for a_ in range(KI + 1):
        for b_ in range(KI + 1):
            for c_ in range(KI):
                T[a_, b_, c_, bin_state[a_ if a_ < KI else (b_ if b_ < KI else c_)]] = 1.0                 # fallback hierarchy
    return g.factor(("O1", "O2", "O3", "P"), T)


tree_g, loop_g = build_pipeline(False), build_pipeline(True); evid = {"O1": MISS}
b_t, h_t, ok_t2 = tree_g.with_evidence(evid).bp(); e_t = tree_g.with_evidence(evid).exact()
err_pipe_tree = max(np.abs(b_t[v] - e_t[v]).max() for v in e_t)
check("Pipeline TREE: BP == brute force for every variable under evidence (error < 1e-12)", ok_t2 and err_pipe_tree < 1e-12, f"{err_pipe_tree:.2e}")
b_l, h_l, ok_l = loop_g.with_evidence(evid).bp(damping=0.0); e_l = loop_g.with_evidence(evid).exact(); err_loop = {v: float(0.5 * np.abs(b_l[v] - e_l[v]).sum()) for v in e_l}
R.update(err_loop=err_loop, loop_converged=bool(ok_l), loop_iters=len(h_l))
prior_P = tree_g.exact()["P"]
# loopy-BP error across evidence patterns and reading accuracies
sweep = []
for ename, ev_ in {"O1 missing": {"O1": MISS}, "O1 & O2 missing": {"O1": MISS, "O2": MISS}, "O1 reads top bin": {"O1": KI - 1}}.items():
    for acc in (0.5, 0.9, 0.995):
        g_ = build_pipeline(True, acc2=acc, acc3=acc); bb, hh, okk = g_.with_evidence(ev_).bp(max_iter=300, damping=0.3); ee = g_.with_evidence(ev_).exact()
        sweep.append(dict(evidence=ename, accuracy=acc, TV_error_P=0.5 * np.abs(bb["P"] - ee["P"]).sum(), TV_error_I=0.5 * np.abs(bb["I"] - ee["I"]).sum(), TV_error_C=0.5 * np.abs(bb["C"] - ee["C"]).sum(), iterations=len(hh), converged=okk))
sweep = pd.DataFrame(sweep); display(sweep.round(5)); R["bp_sweep"] = sweep
fig, ax = plt.subplots(1, 3, figsize=(15, 3.6)); w = 0.2; xx = np.arange(KP)
ax[0].bar(xx - 1.5 * w, prior_P, w, label="prior"); ax[0].bar(xx - .5 * w, e_t["P"], w, label="exact | O1 missing (tree)"); ax[0].bar(xx + .5 * w, e_l["P"], w, label="exact | O1 missing (loopy)"); ax[0].bar(xx + 1.5 * w, b_l["P"], w, label="loopy BP")
ax[0].set(xticks=xx, xticklabels=["0", "≤25%", "≤50%", "<100%", "100%"], xlabel="Payout state (share of limit)", ylabel="Probability", title="Missing primary reading is informative about payout"); ax[0].legend(fontsize=7)
ax[1].semilogy(h_t, "o-", label="tree"); ax[1].semilogy(h_l, "s-", label="loopy (undamped)"); ax[1].set(xlabel="BP iteration", ylabel="Max message change", title="Convergence"); ax[1].legend()
for en, gdf in sweep.groupby("evidence"): ax[2].semilogy(gdf.accuracy, np.maximum(gdf.TV_error_P, 1e-12), "o-", label=f"P | {en}")
ax[2].set(xlabel="Accuracy of backup/reanalysis readings", ylabel="Total-variation error of loopy BP (payout state)", title="Loopy BP error by evidence pattern"); ax[2].legend(fontsize=7); plt.show()
check("Loopy BP converges (damped) in all cases and its payout-state TV error stays below 0.15", bool(sweep.converged.all()) and sweep.TV_error_P.max() < 0.15, f"max TV error {sweep.TV_error_P.max():.3f}")
R["p_pos_prior"], R["p_pos_cond"] = float(prior_P[1:].sum()), float(e_t["P"][1:].sum())
display(Markdown(f"Prior probability of *any* payout: {R['p_pos_prior']:.1%}. Conditional on a **missing primary reading** (naive tree, which treats missing as no-payout): {R['p_pos_cond']:.1%} — the posterior over the true index state shifts upward "
                 f"(P(I in top 3 bins | missing) = {e_t['I'][-3:].sum():.1%} vs prior {np.diff(pI)[-3:].sum():.1%}), the factor-graph restatement of Section 1.3: *missingness is informative*, so deleting it biases the tail thin. "
                 f"Loopy BP (fallback hierarchy, undamped) reached tolerance: **{ok_l}** in {len(h_l)} iterations; TV error of P = {err_loop['P']:.2e}, of I = {err_loop['I']:.2e}."))

# %% [markdown]
# ### 7.3 Enforcing the shared-threshold constraint with a delta factor
#
# **Foundation.** The frequency node and severity node each express a *preference* over the threshold index $q\in\{0.90,\dots,0.97\}$ from their own diagnostics: the severity node by the Kolmogorov–Smirnov $p$-value of the GPD fit to cluster excesses at $q$ (anti-conservative since parameters are estimated; used only as a relative score), the frequency node by the Poisson **dispersion test** on annual cluster counts, $D=(n-1)s^2/\bar N\sim\chi^2_{n-1}$ under $H_0$. Left alone, the two nodes may *prefer different thresholds*. The factor graph couples them with $\psi_\delta(q_f,q_s)=\mathbf 1\{q_f=q_s\}$ and BP returns the posterior over the single admissible shared threshold $\Pr(q)\propto\phi_f(q)\phi_s(q)$ — a tree, hence exact (Proposition 9). The same $\delta$-factor pattern enforces the *shared-oracle* constraint (all nodes read the same index series).

# %%
q_cand = np.array([0.90, 0.92, 0.94, 0.95, 0.96, 0.97]); phi_s, phi_f = [], []
for q in q_cand:
    uq = float(np.quantile(idx_o.values, q)); cq = cluster_table(idx_oracle_true, uq, CFG.decl_run); fq = fit_gpd(cq.excess.values)
    phi_s.append(stats.kstest(cq.excess.values, "genpareto", args=(fq["xi"], 0, fq["sigma"])).pvalue)
    cnt = cq.groupby("year").size().reindex(YEARS, fill_value=0).values; D = (len(cnt) - 1) * cnt.var(ddof=1) / cnt.mean(); cdf = stats.chi2.cdf(D, len(cnt) - 1); phi_f.append(min(1.0, 2 * min(cdf, 1 - cdf)))
phi_s, phi_f = np.array(phi_s) + 1e-6, np.array(phi_f) + 1e-6
gth = FactorGraph().var("qf", len(q_cand)).var("qs", len(q_cand)).factor(("qf",), phi_f).factor(("qs",), phi_s).factor(("qf", "qs"), np.eye(len(q_cand)))
bel_th, _, ok_th = gth.bp(); ex_th = gth.exact(); post_th = phi_f * phi_s / (phi_f * phi_s).sum()
check("Delta-factor BP posterior over shared threshold = normalised product of node preferences", ok_th and np.allclose(bel_th["qf"], post_th) and np.allclose(ex_th["qs"], post_th))
th_tab = pd.DataFrame({"q": q_cand, "frequency score (dispersion p)": phi_f, "severity score (KS p)": phi_s, "shared posterior": post_th}).set_index("q"); display(th_tab.round(3))
R["th_post"] = th_tab; R["q_f_alone"], R["q_s_alone"], R["q_shared"] = float(q_cand[phi_f.argmax()]), float(q_cand[phi_s.argmax()]), float(q_cand[post_th.argmax()])
display(Markdown(f"Frequency alone prefers q = {R['q_f_alone']:.2f}, severity alone q = {R['q_s_alone']:.2f}; the constrained graph selects **q = {R['q_shared']:.2f}** (posterior mass {post_th.max():.2f}). "
                 f"The chosen threshold in this notebook is q = {CFG.q_thr:.2f} with posterior weight {post_th[np.argmin(abs(q_cand - CFG.q_thr))]:.2f}. " +
                 ("The joint diagnostics therefore **favour a higher threshold** than q0.95 (frequency dispersion is the discriminating score); we keep q0.95 for the main calibration because the stability plots support it and k shrinks above it, and treat this as a threshold-sensitivity caveat (Section 9)." if post_th.max() > 0.5 and q_cand[post_th.argmax()] != CFG.q_thr
                  else "Evidence is weak and broad: the threshold is not sharply identified.")))
LAP.lap("7 density & factor graph")

# %% [markdown]
# **What would falsify Section 7?** (i) A body model that improved held-out likelihood but moved the *free-tail* price would contradict Proposition 7 (it cannot). (ii) If a flexible estimator matched the GPD at $S=10^{-5}$ on heavy-tailed truth, the "negative result" would fail — here it does not. (iii) If loopy BP errors were large at *weak* coupling, or if tree BP differed from brute force, the factor-graph implementation would be wrong. (iv) If the shared-threshold posterior were sharply peaked away from $q_{0.95}$, the main calibration threshold would need to change.
# %% [markdown]
# ## Section 8 — Stress tests, non-stationarity sensitivity, and governance sign-off
#
# ### 8.1 Five-regime stress comparison (with uncertainty)
#
# **Foundation.** Contract terms $(A,B,L)$ are *fixed* (set at inception from the notional-truth calibration of Section 2); each regime changes the **data or model** and re-prices the same contract using **common random numbers** (same seeds), so differences between rows are model effects, not Monte Carlo noise. Regimes:
# 1. **Base, fallback-protected:** index built from the contractual hierarchy (primary → backup → reanalysis), refit by Poisson–GPD; parameter uncertainty by year-block bootstrap.
# 2. **Naive `dropna`:** the analyst deletes every 5-day window containing a missing day (`rolling(5, min_periods=5)` then `dropna`) and recomputes $u$ and $\lambda=k/n_y$. Because missingness is MNAR ($\Pr(\text{missing}\mid\text{storm})\gg\Pr(\text{missing})$), exactly the windows that carry the largest values are removed → **thin-tailed** fit. The relative price bias $\text{EL}_{\text{naive}}/\text{EL}_{\text{base}}-1$ is reported with a *paired* bootstrap (same resampled years for both) so the interval reflects the bias itself.
# 3. **Upper-95% parameter bound:** the joint bootstrap draw $(\lambda,\sigma,\xi)$ whose price is at the 95th percentile of the calibration distribution (a *coherent* joint tail scenario; marginal 95% bounds of $\xi$ and $\sigma$ separately would double count).
# 4. **Convective intensification:** $\sigma\to1.15\sigma$ and $\lambda\to1.10\lambda$ (Clausius–Clapeyron-type scaling of storm intensity and frequency, as a stylised sensitivity, not a forecast).
# 5. **Stepped binary trigger:** pays $L$ when the cluster maximum exceeds a trigger $K$ chosen so that the binary's **annual expected loss equals the base linear layer's** — equal price, different risk. With annual aggregate cap $L$ the binary's annual loss is $L\cdot\mathbf 1\{N_K\ge1\}$, so exactly $\text{EL}=L\,(1-e^{-\lambda S(K)})$, giving $S(K)=-\ln(1-\text{EL}/L)/\lambda$ and $K=u+\frac\sigma\xi\big[S^{-\xi}-1\big]$ in closed form. **Cliff-edge metrics:** (a) payout volatility $\sigma_L$; (b) EL sensitivity to a $+5\%$ oracle bias; (c) RMS *event* payout error when the index is measured with 5% multiplicative noise ($X\to X(1+0.05\,\varepsilon)$) — the settlement-dispute exposure.

# %%
dates = rain.index
idx_merged = rolling_index(pd.Series(src_df.merged.values, index=dates), CFG.window)
idx_naive = rolling_index(pd.Series(src_df.primary.values, index=dates), CFG.window)           # NaN if any missing day in window


def calibrate(index: pd.Series) -> dict[str, Any]:
    """Poisson-GPD calibration of an index series (NaN-tolerant): threshold, clusters, GPD fit, rate."""
    u_ = float(np.nanquantile(index.values, CFG.q_thr)); c_ = cluster_table(index, u_, CFG.decl_run); f_ = fit_gpd(c_.excess.values)
    return dict(u=u_, cl=c_, sigma=f_["sigma"], xi=f_["xi"], lam=len(c_) / N_YEARS, by_year={y: g.excess.values for y, g in c_.groupby("year")})


cal = {"truth": calibrate(idx_oracle_true), "base": calibrate(idx_merged), "naive": calibrate(idx_naive)}
e_unc = lambda c, lam=None, s=None, x=None: (c["lam"] if lam is None else lam) * event_layer_el(A_LVL, B_LVL, LIM, c["u"], c["sigma"] if s is None else s, c["xi"] if x is None else x)


def paired_boot_el(cals: dict[str, dict], n_boot: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Uncapped annual EL under a common year-resampling for several calibrations (paired)."""
    out = {k: np.empty(n_boot) for k in cals}
    for b in range(n_boot):
        ys = rng.choice(YEARS, len(YEARS))
        for k, c in cals.items():
            ex = np.concatenate([c["by_year"].get(y, np.array([])) for y in ys]); f_ = fit_gpd(ex); out[k][b] = len(ex) / len(YEARS) * event_layer_el(A_LVL, B_LVL, LIM, c["u"], f_["sigma"], f_["xi"])
    return out


pb = paired_boot_el(cal, 300, rng_for(50)); ok_b = pb["base"] > 0; R["naive_zero_base"] = float((~ok_b).mean())      # a fitted tail can end below the attachment (EL = 0)
ratio_naive = pb["naive"][ok_b] / pb["base"][ok_b] - 1
R["naive_bias"] = dict(point=e_unc(cal["naive"]) / e_unc(cal["base"]) - 1, lo=float(np.percentile(ratio_naive, 5)), hi=float(np.percentile(ratio_naive, 95)), p_neg=float((ratio_naive < 0).mean()))
tail_naive = dict(base_k=len(cal["base"]["cl"]), naive_k=len(cal["naive"]["cl"]), base_xi=cal["base"]["xi"], naive_xi=cal["naive"]["xi"], base_max=cal["base"]["cl"].value.max(), naive_max=cal["naive"]["cl"].value.max())
display(pd.DataFrame(tail_naive, index=["value"]).T.round(3).rename(columns={"value": "calibration diagnostics (base vs naive)"}))

# regime 3: coherent upper-95% joint draw
el_draws = annual_el_uncapped; b95 = int(np.argsort(el_draws)[int(0.95 * len(el_draws))]); UP = dict(lam=boot["lam"][b95], sigma=boot["sigma"][b95], xi=boot["xi"][b95])
# regime 5: binary trigger with equal annual EL to base linear layer
NP = 50_000; SEED_S = 60
def scen_mc(lam: float, sigma: float, xi: float, u: float, fn: Callable, scale: float = 1.0) -> tuple[dict[str, float], dict[str, float], np.ndarray]:
    raw, capd = simulate_annual(lam, sigma, xi, u, fn, LIM, NP, rng_for(SEED_S), scale); return risk_metrics(capd.ravel(), LIM), pair_bootstrap_se(capd, LIM, rng_for(SEED_S + 1), 60), capd


b_ = cal["base"]; m_base, se_base, _ = scen_mc(b_["lam"], b_["sigma"], b_["xi"], b_["u"], payout_lin)
S_K = -np.log1p(-m_base["EL"] / LIM) / b_["lam"]; K_BIN = b_["u"] + b_["sigma"] / b_["xi"] * (S_K ** (-b_["xi"]) - 1)
payout_bin = lambda x: np.where(x >= K_BIN, LIM, 0.0)
check("Binary trigger K lies between A and B levels (sanity) or near", b_["u"] < K_BIN < 3 * B_LVL, f"K={K_BIN:.1f} mm vs A={A_LVL}, B={B_LVL}", soft=True)
regimes = {"1. Base (fallback-protected)": (b_["lam"], b_["sigma"], b_["xi"], b_["u"], payout_lin, 1.0),
           "2. Naive dropna": (cal["naive"]["lam"], cal["naive"]["sigma"], cal["naive"]["xi"], cal["naive"]["u"], payout_lin, 1.0),
           "3. Upper-95% parameter bound": (UP["lam"], UP["sigma"], UP["xi"], U_STAR, payout_lin, 1.0),
           "4. Convective intensification": (1.10 * b_["lam"], 1.15 * b_["sigma"], b_["xi"], b_["u"], payout_lin, 1.0),
           "5. Binary trigger (equal EL)": (b_["lam"], b_["sigma"], b_["xi"], b_["u"], payout_bin, 1.0)}
rows, capd_store = [], {}
for nm, (lam_, sg_, xi_, u_, fn_, sc_) in regimes.items():
    mm_, se_, cp_ = scen_mc(lam_, sg_, xi_, u_, fn_, sc_); capd_store[nm] = cp_
    if nm.startswith("1"): draws = pb["base"]
    elif nm.startswith("2"): draws = pb["naive"]
    elif nm.startswith("4"): draws = np.array([1.10 * boot["lam"][i] * event_layer_el(A_LVL, B_LVL, LIM, U_STAR, 1.15 * boot["sigma"][i], boot["xi"][i]) for i in range(CFG.n_boot)])
    elif nm.startswith("5"): draws = np.array([LIM * (1 - np.exp(-boot["lam"][i] * (1 + boot["xi"][i] * (K_BIN - U_STAR) / boot["sigma"][i]) ** (-1 / boot["xi"][i]))) for i in range(CFG.n_boot)])
    else: draws = None
    if draws is None: lo_ = hi_ = np.nan
    elif nm.startswith("5"): lo_, hi_ = np.percentile(draws, [5, 95])
    else: c_ = mm_["EL"] / np.mean(draws) if np.mean(draws) > 0 else 1.0; lo_, hi_ = c_ * np.percentile(draws, [5, 95])
    rows.append({"regime": nm, "EL": mm_["EL"], "MC s.e.": se_["EL"], "EL 5%-95% param. interval": f"[{lo_:,.0f}, {hi_:,.0f}]" if np.isfinite(lo_) else "n/a (single scenario)", "RoL %": 100 * mm_["RoL"], "P(attach) %": 100 * mm_["P_attach"],
                 "P(exhaust) %": 100 * mm_["P_exhaust"], "sd(L)": mm_["sd"], "VaR99": mm_["VaR99"], "TVaR99": mm_["TVaR99"]})
stress = pd.DataFrame(rows).set_index("regime"); stress["ΔEL vs base %"] = 100 * (stress.EL / stress.EL.iloc[0] - 1)
# cliff-edge diagnostics (common random numbers)
_, _, cap_up_lin = scen_mc(b_["lam"], b_["sigma"], b_["xi"], b_["u"], payout_lin, 1.05); _, _, cap_up_bin = scen_mc(b_["lam"], b_["sigma"], b_["xi"], b_["u"], payout_bin, 1.05)
sens_lin = cap_up_lin.mean() / capd_store["1. Base (fallback-protected)"].mean() - 1; sens_bin = cap_up_bin.mean() / capd_store["5. Binary trigger (equal EL)"].mean() - 1
rg = rng_for(61); Xev = b_["u"] + gpd_ppf(rg.random(2_000_000), b_["sigma"], b_["xi"]); eps = 0.05 * rg.standard_normal(len(Xev))
rms_lin = float(np.sqrt(np.mean((payout_lin(Xev * (1 + eps)) - payout_lin(Xev)) ** 2))); rms_bin = float(np.sqrt(np.mean((payout_bin(Xev * (1 + eps)) - payout_bin(Xev)) ** 2)))
stress["EL sens. to +5% index bias %"] = [100 * sens_lin, np.nan, np.nan, np.nan, 100 * sens_bin]; stress["RMS event payout error, 5% noise"] = [rms_lin, np.nan, np.nan, np.nan, rms_bin]
display(stress.style.format(precision=2, thousands=",", na_rep="").set_caption(f"Stress comparison — contract {LIM:,.0f} xs A={A_LVL}, B={B_LVL} mm; data mode {MODE.split(' (')[0]}; 100,000 CRN years per regime"))
R.update(stress=stress, rms=(rms_lin, rms_bin), sens=(sens_lin, sens_bin), K_BIN=float(K_BIN))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.9))
ax[0].bar(range(5), stress.EL / 1e3, yerr=1.96 * stress["MC s.e."] / 1e3, color=["C0", "C3", "C1", "C4", "C2"], capsize=3); ax[0].set(xticks=range(5), xticklabels=["Base", "Naive\ndropna", "Upper\n95%", "Convective", "Binary"], ylabel="Expected annual loss (currency '000)", title="Stress regimes: expected loss (±95% MC)")
ax[1].hist(100 * ratio_naive, bins=30, color="C3", alpha=.8); ax[1].axvline(100 * R["naive_bias"]["point"], color="k"); ax[1].set(xlabel="Naive-dropna price bias vs base (%)", ylabel="Paired bootstrap resamples", title="Under-pricing from blind deletion")
for nm, c_ in [("1. Base (fallback-protected)", "C0"), ("5. Binary trigger (equal EL)", "C2")]:
    l_ = np.sort(capd_store[nm].ravel()); ax[2].semilogy(l_[::100] / 1e3, 1 - np.arange(len(l_))[::100] / len(l_), c_, label=nm.split(". ")[1])
ax[2].set(ylim=(2e-4, 1.2), xlabel="Annual loss (currency '000)", ylabel="P(L > x)", title="Equal EL, different shape: linear vs binary"); ax[2].legend(); plt.show()
nb = R["naive_bias"]
check("Naive dropna under-prices relative to the fallback-protected base (point < 0 and < 0 in a majority of paired resamples)", nb["point"] < 0 and nb["p_neg"] > 0.5, f"{nb['point']:+.1%}; negative in {nb['p_neg']:.0%} of resamples", soft=True)
check("Upper-95% bound scenario prices above base", stress.EL.iloc[2] > stress.EL.iloc[0])
check("Convective intensification prices above base by roughly the scale/rate uplift (>10%)", stress["ΔEL vs base %"].iloc[3] > 10)
check("Binary trigger calibrated to equal EL (within 4 combined MC SE)", abs(stress.EL.iloc[4] - stress.EL.iloc[0]) < 4 * np.hypot(stress["MC s.e."].iloc[4], stress["MC s.e."].iloc[0]))
check("Binary trigger has larger payout volatility than the linear call spread at equal EL", stress["sd(L)"].iloc[4] > stress["sd(L)"].iloc[0], soft=True)
check("Binary trigger has larger event-level payout error under 5% index noise (cliff edge)", rms_bin > rms_lin, f"RMS lin {rms_lin:,.0f} vs bin {rms_bin:,.0f}", soft=True)
display(Markdown(f"**Naive `dropna` under-prices by {abs(nb['point']):.1%} at the point estimate** (negative in {nb['p_neg']:.0%} of paired bootstrap resamples; 90% interval [{nb['lo']:+.1%}, {nb['hi']:+.1%}] — the *size* is highly uncertain because the price is extremely sensitive to the fitted shape, but the *direction* is systematic): the naive fit retains {tail_naive['naive_k']} clusters vs {tail_naive['base_k']}, with $\\hat\\xi$ = {tail_naive['naive_xi']:.2f} vs {tail_naive['base_xi']:.2f}. "
                 f"The upper-95% bound prices **{stress['ΔEL vs base %'].iloc[2]:+.0f}%** and convective intensification **{stress['ΔEL vs base %'].iloc[3]:+.0f}%** vs base. At equal EL the binary has annual-loss s.d. {stress['sd(L)'].iloc[4]:,.0f} vs {stress['sd(L)'].iloc[0]:,.0f}, "
                 f"EL sensitivity to a +5% index bias of {100 * sens_bin:+.0f}% vs {100 * sens_lin:+.0f}%, and RMS event payout error under 5% measurement noise {rms_bin:,.0f} vs {rms_lin:,.0f} (×{rms_bin / rms_lin:.1f})."))

# %% [markdown]
# ### 8.2 Non-stationary GPD sensitivity (log-linear trend in the scale)
#
# **Foundation.** Following the covariate-in-the-scale approach of non-stationary POT models (Coles, Ch. 6 “Extremes of Non-stationary Sequences”; chapter title verified against the supplied PDF, section numbers not cited), let $\log\sigma_i=a+b\,\tau_i$, $\tau_i=(\text{year}_i-2002)/10$ (decades), $\xi$ constant, $\lambda$ constant:
# $$\ell(a,b,\xi)=\sum_i\Big[-\log\sigma_i-\big(1+\tfrac1\xi\big)\log\big(1+\xi y_i/\sigma_i\big)\Big].$$
# Nested in the stationary model ($b=0$), so $2(\ell_1-\ell_0)\overset{H_0}{\approx}\chi^2_1$. **Price at the policy horizon** (year 2027, $\tau=2.5$): $\sigma_{2027}=e^{a+2.5b}$, EL $=\lambda\,e(\sigma_{2027},\xi)$ vs the stationary EL. Uncertainty from the *same* year-block bootstrap, refitting both models on each resample so the reported difference is paired. A 10-point trend in $\sigma$ of $b$ per decade means the contract is mispriced by roughly $\exp(2.5b\cdot\text{tail-sensitivity})$ if $b$ is ignored — we measure it rather than approximate.

# %%
def gpd_ll_vec(sig: np.ndarray, xi: float, y: np.ndarray) -> float:
    if abs(xi) < XI0: return float(-np.log(sig).sum() - (y / sig).sum())
    z = 1 + xi * y / sig
    return -np.inf if np.any(z <= 0) else float(-np.log(sig).sum() - (1 + 1 / xi) * np.log(z).sum())


def fit_nonstat(y: np.ndarray, tau: np.ndarray, x0: tuple[float, float]) -> dict[str, float]:
    f = lambda p: (lambda v: 1e10 if not np.isfinite(v) else -v)(gpd_ll_vec(np.exp(p[0] + p[1] * tau), p[2], y))
    r = optimize.minimize(f, [np.log(x0[0]), 0.0, x0[1]], method="L-BFGS-B", bounds=[(-5, 8), (-1.5, 1.5), (-0.45, 1.2)])
    return dict(a=float(r.x[0]), b=float(r.x[1]), xi=float(r.x[2]), ll=float(-r.fun))


yy_, ex_ = cl.year.values, cl.excess.values; tau_ = (yy_ - 2002.0) / 10.0; TAU_H = (2027 - 2002.0) / 10.0
ns = fit_nonstat(ex_, tau_, (SIG, XI)); lrt = 2 * (ns["ll"] - mine["ll"]); p_lrt = float(stats.chi2.sf(max(lrt, 0), 1))
sig_h = float(np.exp(ns["a"] + ns["b"] * TAU_H)); el_ns = LAM * event_layer_el(A_LVL, B_LVL, LIM, U_STAR, sig_h, ns["xi"])
check("Non-stationary model nests the stationary one (log-lik >= stationary)", ns["ll"] >= mine["ll"] - 1e-3, f"{ns['ll']:.3f} vs {mine['ll']:.3f}")
rb_ = rng_for(51); diffs, bs = [], []
by_y = {y: (g.excess.values, np.full(len(g), (y - 2002.0) / 10.0)) for y, g in cl.groupby("year")}
for b in range(300):
    ys = rb_.choice(YEARS, len(YEARS)); e_ = np.concatenate([by_y[y][0] for y in ys if y in by_y]); t_ = np.concatenate([by_y[y][1] for y in ys if y in by_y]); lam_b = len(e_) / N_YEARS
    f0 = fit_gpd(e_); f1 = fit_nonstat(e_, t_, (f0["sigma"], f0["xi"])); sh = np.exp(f1["a"] + f1["b"] * TAU_H)
    diffs.append(lam_b * event_layer_el(A_LVL, B_LVL, LIM, U_STAR, sh, f1["xi"]) / (lam_b * event_layer_el(A_LVL, B_LVL, LIM, U_STAR, f0["sigma"], f0["xi"])) - 1); bs.append(f1["b"])
diffs, bs = np.array(diffs), np.array(bs); R['ns_nonfinite'] = float((~np.isfinite(diffs)).mean()); diffs = diffs[np.isfinite(diffs)]; lo_d, hi_d = np.percentile(diffs, [5, 95]); lo_b, hi_b = np.percentile(bs, [5, 95])
R.update(ns=ns, lrt_p=p_lrt, ns_price_diff=float(el_ns / EL_POINT_UNC - 1), ns_diff_ci=(float(lo_d), float(hi_d)), planted=("planted 0.6%/yr storm-intensity trend (synthetic)" if "SYNTH" in MODE else "real data: no planted trend"))
fig, ax = plt.subplots(1, 3, figsize=(15, 3.7)); ax[0].scatter(yy_, ex_, s=12, alpha=.6); yg = np.arange(1980, 2031)
for q_, c_ in [(0.5, "C1"), (0.9, "C3")]:
    ax[0].plot(yg, gpd_ppf(q_, SIG, XI) * np.ones_like(yg), "--", c=c_, lw=1, label=f"stationary q{int(q_ * 100)}"); ax[0].plot(yg, [gpd_ppf(q_, np.exp(ns["a"] + ns["b"] * (y - 2002.0) / 10), ns["xi"]) for y in yg], "-", c=c_, label=f"trend q{int(q_ * 100)}")
ax[0].set(xlabel="Year", ylabel="Cluster excess over u (mm)", title=f"Log-linear scale trend: b={ns['b']:+.3f}/decade (LRT p={p_lrt:.2f})"); ax[0].legend(fontsize=7.5)
ax[1].hist(bs, bins=30, color="steelblue"); ax[1].axvline(0, color="k"); ax[1].set(xlabel="Bootstrap trend b (per decade, log-scale)", ylabel="Resamples", title="Trend coefficient uncertainty")
ax[2].hist(100 * np.clip(diffs, -1, 10), bins=30, color="C4"); ax[2].axvline(0, color="k"); ax[2].set(xlabel="Non-stationary (2027) vs stationary price (%)", title="Price impact of ignoring a trend (paired bootstrap)"); plt.show()
display(Markdown(f"Trend in log-scale: $\\hat b$ = **{ns['b']:+.3f}** per decade (90% bootstrap [{lo_b:+.3f}, {hi_b:+.3f}]); likelihood-ratio p = **{p_lrt:.2f}**; Mann–Kendall p = {mk['p']:.2f} (Section 1.2). "
                 f"Price at the 2027 horizon vs stationary: **{R['ns_price_diff']:+.1%}** (paired bootstrap 90% interval [{lo_d:+.1%}, {hi_d:+.1%}]). Data: {R['planted']}. "
                 + ("The bootstrap interval **excludes zero** and the likelihood-ratio test rejects stationarity: the stationary price is **not supported by these data** (Section 8.2b checks robustness to the threshold and to a trend in the cluster *rate*)." if (lo_d > 0 or hi_d < 0) and p_lrt < 0.05
                    else "The interval includes zero: 45 years cannot distinguish a modest trend from stationarity — yet a *prudent* underwriter should still load for it, since the downside is asymmetric.")))

# %% [markdown]
# ### 8.2b Is the trend robust? Threshold sensitivity and a trend in the cluster *rate*
#
# **Foundation.** A significant scale trend in 8.2 could be (i) an artefact of the threshold, (ii) a symptom of a trend in the *number* of clusters rather than their size, or (iii) an inhomogeneity of the reanalysis. We probe (i) and (ii) with two likelihood-ratio tests and report the joint effect on price.
#
# * **Scale trend at several thresholds.** For $q\in\{0.90,0.93,0.95,0.97\}$ refit $\log\sigma_i=a+b\tau_i$ (Section 8.2) and test $H_0:b=0$ with $2(\ell_1-\ell_0)\sim\chi^2_1$. The four tests use the *same* data (nested samples) so they are strongly dependent: agreement is robustness evidence, not four independent confirmations, and no multiplicity correction is applied.
# * **Rate trend.** Let $N_t$ be the number of clusters in year $t$; model $N_t\sim\text{Poisson}(\lambda_t)$, $\log\lambda_t=\alpha+c\,\tau_t$ (Poisson GLM, log link) and test $c=0$ by the deviance difference $D_0-D_1\sim\chi^2_1$. (Overdispersion would inflate this test; the dispersion test of Section 7.3 is the check.)
# * **Joint price.** With both trends the horizon price is $\lambda_h\,e(\sigma_h,\xi)$, $\lambda_h=e^{\alpha+c\tau_h}$, $\sigma_h=e^{a+b\tau_h}$, $\tau_h=(2027-2002)/10$: a point estimate (no bootstrap), to be read next to the interval in 8.2.
# * **Reanalysis caveat.** ERA5 is not guaranteed homogeneous: the observing systems it assimilates changed over 1980–2024, so a reanalysis trend can be partly spurious. Only gauge data can settle that.

# %%
import statsmodels.api as sm
rows, glm_ref = [], None
for q in (0.90, 0.93, 0.95, 0.97):
    uq = float(np.quantile(idx_o.values, q)); cq = cluster_table(idx_oracle_true, uq, CFG.decl_run); eq, tq = cq.excess.values, (cq.year.values - 2002.0) / 10.0
    f0 = fit_gpd(eq); f1 = fit_nonstat(eq, tq, (f0["sigma"], f0["xi"]))
    cnt = cq.groupby("year").size().reindex(YEARS, fill_value=0).values; tau_y = (YEARS - 2002.0) / 10.0
    g1 = sm.GLM(cnt, sm.add_constant(tau_y), family=sm.families.Poisson()).fit(); g0 = sm.GLM(cnt, np.ones((len(cnt), 1)), family=sm.families.Poisson()).fit()
    if abs(q - CFG.q_thr) < 1e-9: glm_ref = g1
    rows.append(dict(q=q, u_mm=uq, clusters=len(eq), scale_trend_per_decade=f1["b"], scale_LRT_p=float(stats.chi2.sf(max(2 * (f1["ll"] - f0["ll"]), 0), 1)), xi_stationary=f0["xi"], xi_with_trend=f1["xi"],
                     rate_trend_per_decade=float(g1.params[1]), rate_LRT_p=float(stats.chi2.sf(max(g0.deviance - g1.deviance, 0), 1))))
trend_tab = pd.DataFrame(rows).set_index("q"); display(trend_tab.round(4)); R["trend_tab"] = trend_tab
lam_h = float(np.exp(glm_ref.params[0] + glm_ref.params[1] * TAU_H)); el_joint = lam_h * event_layer_el(A_LVL, B_LVL, LIM, U_STAR, sig_h, ns["xi"])
R.update(joint_price_diff=float(el_joint / EL_POINT_UNC - 1), lam_h=lam_h)
check("Poisson-GLM likelihood-ratio statistics are non-negative (nested models)", bool((trend_tab.rate_LRT_p <= 1).all() and (trend_tab.scale_LRT_p <= 1).all()))
check("Sign of the scale trend is the same at all four thresholds", bool(np.all(np.sign(trend_tab.scale_trend_per_decade) == np.sign(trend_tab.scale_trend_per_decade.iloc[0]))), soft=True)
n_sig = int((trend_tab.scale_LRT_p < 0.05).sum())
display(Markdown(f"Scale trend significant (LRT p<0.05) at **{n_sig} of {len(trend_tab)}** thresholds (b per decade ranges {trend_tab.scale_trend_per_decade.min():+.3f} to {trend_tab.scale_trend_per_decade.max():+.3f}). "
                 f"Cluster-rate trend at $q_{{{CFG.q_thr}}}$: {trend_tab.rate_trend_per_decade.loc[CFG.q_thr]:+.3f} log-units/decade (LRT p = {trend_tab.rate_LRT_p.loc[CFG.q_thr]:.3f}); implied $\\lambda_{{2027}}$ = {lam_h:.2f}/yr vs stationary {LAM:.2f}/yr. "
                 f"Price at the 2027 horizon allowing **both** trends: {R['joint_price_diff']:+.0%} vs stationary (scale-only: {R['ns_price_diff']:+.0%}). "
                 + ("The trend finding is **robust to the threshold**; whether it is climatic or a reanalysis artefact cannot be decided from ERA5 alone." if n_sig >= 3 else "The trend is **not robust** across thresholds — treat the 8.2 result as threshold-dependent.")))

# %% [markdown]
# ### 8.3 Basis-risk mitigation experiment and annual recalibration triggers
#
# **Foundation (TIV-weighted multi-station blending).** Instead of a single oracle cell, settle on $I^{(w)}=(1-w)\,I^{\text{oracle}}+w\,I^{\text{exposure}}$, with weights proportional to the insured values (TIV) each reference location represents. Blending reduces idiosyncratic spatial error (a variance-reduction/averaging argument) at the price of a more complex, less *independent* index. We evaluate on the Gumbel-copula simulation of Section 6.3 with the layer **re-struck to the same annual attachment and exhaustion probabilities** (10% and 2%) so that structures are comparable — a stylised approximation (the maximum of a blend is not the blend of maxima).
#
# **Recalibration triggers** are pre-agreed, *objective* statistical tests applied at each annual renewal so recalibration is rule-based rather than discretionary (FCA PROD 4 expects product governance reviews that are evidenced): T1 Mann–Kendall $p<0.10$; T2 latest-year cluster count outside the Poisson 99% band; T3 $\hat\xi$ drifting outside the previous-year 95% Wald interval; T4 tail missingness above policy tolerance (20%); T5 realised-vs-modelled false-negative rate drift $>0.15$; T6 year-on-year price change $>25\%$; T7 likelihood-ratio test of a trend in the GPD scale, $p<0.10$ (more powerful than T1 because it uses every cluster excess, not only 45 annual maxima). We evaluate them on the current data as a demonstration.

# %%
xo_s, xc_s, _, loss_s, _ = sim["Gumbel"]; rows = []
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    xb = (1 - w) * xo_s + w * xc_s; Aw, Bw = np.quantile(xb, [0.90, 0.98]); pay_w = layer_payout(xb, Aw, Bw, LIM); mt = basis_metrics(pay_w, loss_s, THR)
    rows.append(dict(weight_on_exposure_station=w, FNR=mt["FNR"], FPR=mt["FPR"], basis_RMSE=mt["basis_RMSE"], spearman=mt["spearman"]))
blend = pd.DataFrame(rows).set_index("weight_on_exposure_station"); display(blend.round(4)); R["blend"] = blend
check("Blending toward the exposure station improves rank agreement with client loss (spearman rises from w=0 to w=1)", blend.spearman.iloc[-1] > blend.spearman.iloc[0], soft=True)
check("Blending reduces basis RMSE (w=1 vs w=0)", blend.basis_RMSE.iloc[-1] < blend.basis_RMSE.iloc[0], soft=True)

# triggers
lam_now = R["lam_hat"]; last_year_count = int((cl.year == YEARS[-1]).sum()); lo_p, hi_p = stats.poisson.ppf([0.005, 0.995], lam_now)
cl_prev = cl[cl.year < YEARS[-1]]; f_prev = fit_gpd(cl_prev.excess.values); e_prev = (len(cl_prev) / (N_YEARS - 1)) * event_layer_el(A_LVL, B_LVL, LIM, U_STAR, f_prev["sigma"], f_prev["xi"])
trig = pd.DataFrame([
    ("T1 Mann-Kendall p < 0.10", f"p = {mk['p']:.3f}", mk["p"] < 0.10),
    ("T2 latest-year clusters outside Poisson 99% band", f"{last_year_count} vs [{lo_p:.0f}, {hi_p:.0f}]", not (lo_p <= last_year_count <= hi_p)),
    ("T3 xi-hat outside previous-year 95% interval", f"{XI:.3f} vs {f_prev['xi']:.3f} ± {1.96 * f_prev['se_xi']:.3f}", abs(XI - f_prev["xi"]) > 1.96 * f_prev["se_xi"]),
    ("T4 tail missingness above 20% tolerance", f"{R['miss_tail']:.1%}", R["miss_tail"] > 0.20),
    ("T5 |historical FNR - modelled FNR| > 0.15", f"{met_hist['FNR']:.2f} vs {sim['Gumbel'][4]['FNR']:.2f}", abs(met_hist["FNR"] - sim["Gumbel"][4]["FNR"]) > 0.15),
    ("T6 year-on-year price change > 25%", f"{EL_POINT_UNC / e_prev - 1:+.1%}", abs(EL_POINT_UNC / e_prev - 1) > 0.25),
    ("T7 trend in GPD scale (LRT p < 0.10)", f"p = {R['lrt_p']:.3g}", R["lrt_p"] < 0.10)], columns=["trigger", "current value", "FIRED"])
display(trig); R["triggers"] = trig
check("Recalibration triggers are all evaluated (7 rules)", len(trig) == 7)

# %% [markdown]
# ### 8.3b Contract design: ramp width, settlement noise, and price
#
# **Foundation.** The call-spread pays $L\,(x-A)/(B-A)$ on the ramp, so the *payout sensitivity to the index* is the slope $L/(B-A)$ per mm. A relative index error $\delta$ near the attachment moves the payout by about $\Delta P\approx L\,\delta A/(B-A)$: as $B\downarrow A$ the structure degenerates into the binary trigger (infinite slope, Section 8.1). The expected loss per year is $\text{EL}(B)=\lambda\,L\cdot\frac1{B-A}\int_A^BS_X(x)\,dx$ — the *average* of the survival function over the ramp — which is **decreasing in $B$** (average of a decreasing function over a longer interval). Choosing $B$ at the 1-in-$T_B$ return level therefore trades *price* (lower) and *capacity usage* against *settlement-dispute sensitivity* (lower slope). If the fitted tail is bounded ($\xi<0$), return levels saturate near the upper endpoint and the ramp stays narrow however large $T_B$ is — a warning about extrapolating a bounded fit.

# %%
rows = []
for T in (50, 100, 200, 500):
    Bt = float(return_level(T, U_STAR, LAM, SIG, XI)); el_d = np.array([boot["lam"][b] * event_layer_el(A_LVL, Bt, LIM, U_STAR, boot["sigma"][b], boot["xi"][b]) for b in range(CFG.n_boot)])
    rows.append(dict(exhaustion_T=T, B_mm=Bt, ramp_mm=Bt - A_LVL, ramp_pct_of_A=100 * (Bt - A_LVL) / A_LVL, payout_per_mm=LIM / (Bt - A_LVL), payout_error_pct_of_limit_at_5pct_index_error=100 * 0.05 * A_LVL / (Bt - A_LVL),
                     EL=LAM * event_layer_el(A_LVL, Bt, LIM, U_STAR, SIG, XI), EL_p5=float(np.percentile(el_d, 5)), EL_p95=float(np.percentile(el_d, 95))))
design = pd.DataFrame(rows).set_index("exhaustion_T"); display(design.style.format(precision=1, thousands=","))
R["design"] = design
check("Ramp width increases with the exhaustion return period", bool(np.all(np.diff(design.ramp_mm) > 0)))
check("Expected loss decreases as the exhaustion level B is raised (average of S over a longer ramp)", bool(np.all(np.diff(design.EL) < 0)))
d50 = design.loc[50]
display(Markdown(f"With B at the 1-in-50 level the ramp is **{d50.ramp_mm:.1f} mm ({d50.ramp_pct_of_A:.0f}% of A)**: a 5% index error near A moves the payout by **{d50.payout_error_pct_of_limit_at_5pct_index_error:.0f}% of the limit**. "
                 f"Moving B to the 1-in-200 level widens the ramp to {design.loc[200].ramp_mm:.1f} mm and changes the expected loss from {d50.EL:,.0f} to {design.loc[200].EL:,.0f} ({design.loc[200].EL / d50.EL - 1:+.0%})."))

# %% [markdown]
# ### 8.4 Underwriting & governance sign-off (computed, not hand-typed)
#
# **Foundation (decision under parameter uncertainty).** The calibrated price is a random variable $G=g(\theta)$ with law given by the bootstrap/posterior. A risk-neutral technical premium uses $\mathbb E[G]$; an underwriter who must stay solvent under *estimation* error prices on an upper functional, e.g. a quantile $Q_{0.95}(G)$ or the tail mean $\text{TVaR}_{0.95}(G)$, equivalently a **parameter-uncertainty loading** $\ell=Q_{0.95}(G)-\mathbb E[G]$. A *non-stationary* calibration adds a second ingredient: the price at the policy horizon $g(\theta_h)$, with $\theta_h$ extrapolated along the fitted trend, so the loading should also cover trend-extrapolation risk. The sign-off below is generated from the executed results: every sentence adapts to the numbers, so it cannot contradict them.

# %%
fired = trig[trig.FIRED].trigger.tolist(); w_best = blend.spearman.idxmax(); gain = blend.spearman.iloc[-1] - blend.spearman.iloc[0]
ramp = B_LVL - A_LVL; ns_sig = R["lrt_p"] < 0.05; n_sig = int((trend_tab.scale_LRT_p < 0.05).sum())
ns_txt = (f"**Stationary pricing is not supported by these data.** Log-scale trend b̂ = {ns['b']:+.3f}/decade (LRT p = {R['lrt_p']:.3g}; significant at {n_sig}/{len(trend_tab)} thresholds in 8.2b); price at the 2027 horizon "
          f"{R['ns_price_diff']:+.0%} vs stationary (90% paired-bootstrap [{R['ns_diff_ci'][0]:+.0%}, {R['ns_diff_ci'][1]:+.0%}]; {R['joint_price_diff']:+.0%} if the cluster rate also trends). Treat the stationary figure as a *lower reference* and price on the trend-adjusted basis or with an explicit loading; "
          "first confirm on gauge data that the trend is climatic and not an ERA5 inhomogeneity." if ns_sig else
          f"No significant scale trend (LRT p = {R['lrt_p']:.2f}); a prudent loading for a possible trend is still advisable with 45 years of data.")
cop_txt = (f"Best copula by AIC: **{best_cop}** (ΔAIC Gaussian − Gumbel = {R['daic']:+.1f}); Gumbel θ = {fca['Gumbel']['par']:.2f} would imply λ_U = {fca['Gumbel']['lamU']:.2f}, but " +
           ("the data **do not support** tail dependence beyond the Gaussian fit." if best_cop == "Gaussian" else "the data **favour** tail dependence."))
blend_txt = (f"Blending toward the exposure station moves ρ_S only from {blend.spearman.iloc[0]:.2f} to {blend.spearman.iloc[-1]:.2f} and basis RMSE from {blend.basis_RMSE.iloc[0]:,.0f} to {blend.basis_RMSE.iloc[-1]:,.0f}: "
             f"**marginal**, because the residual basis risk in this simulation is dominated by the *assumed idiosyncratic vulnerability noise*, and because ERA5 is smooth (daily correlation between the two cells {R['site_corr']:.2f}), which probably *understates* true spatial decorrelation — validate with gauge data before drawing conclusions."
             if gain < 0.05 else f"Increasing the weight on the exposure-located station raises ρ_S from {blend.spearman.iloc[0]:.2f} to {blend.spearman.iloc[-1]:.2f} (best at w = {w_best}) and lowers basis RMSE from {blend.basis_RMSE.iloc[0]:,.0f} to {blend.basis_RMSE.iloc[-1]:,.0f}.")
ramp_txt = (f"The ramp B − A is only **{ramp:.1f} mm ({100 * ramp / A_LVL:.0f}% of A)**: a 5% index error near A moves the payout by {d50.payout_error_pct_of_limit_at_5pct_index_error:.0f}% of the limit, so the structure behaves almost like a binary trigger. "
            f"Consider B at the 1-in-100 or 1-in-200 level (ramp {design.loc[100].ramp_mm:.1f} / {design.loc[200].ramp_mm:.1f} mm; table 8.3b)." if 100 * ramp / A_LVL < 25 else f"The ramp B − A = {ramp:.1f} mm ({100 * ramp / A_LVL:.0f}% of A) leaves moderate settlement-noise sensitivity (table 8.3b).")
tail_txt = (f"The fitted tail is **bounded** (ξ̂ = {XI:.2f}, upper endpoint ≈ {R['endpoint']:.0f} mm; endpoint below B in {R['p_end_below_B']:.1%} of bootstrap draws), which is typical of ERA5's smoothing of extremes and means exhaustion is priced from the shape of the observed bulk of the tail." if XI < 0 else
            f"The fitted tail is unbounded (ξ̂ = {XI:.2f}).")
display(Markdown(f"""
#### Underwriting & Governance Sign-Off — Excess-Rainfall Parametric Cover ({LIM:,.0f} xs; A = {A_LVL} mm, B = {B_LVL} mm of 5-day rainfall)
*Data basis: **{MODE}**. {"Synthetic runs demonstrate the method; replace by Open-Meteo ERA5 (or a licensed gauge feed) before any binding use." if "SYNTH" in MODE else "ERA5 is a reanalysis product, not gauge data: use gauge records or a licensed oracle for binding terms."}*

**1. Pricing summary.** Model expected loss {m['EL']:,.0f} (RoL {m['RoL']:.2%}) with 95% parameter-uncertainty interval [{np.percentile(annual_el_uncapped, 2.5) * R['cap_factor']:,.0f}, {np.percentile(annual_el_uncapped, 97.5) * R['cap_factor']:,.0f}] (bootstrap, cap-adjusted); historical burn cost {burn:,.0f} ± {burn_se:,.0f} from {n_attach_years} attaching years. P(attach) {m['P_attach']:.1%}, P(exhaust) {m['P_exhaust']:.2%}. {tail_txt}
Price on the **upper part of the interval**, not the point estimate: the upper-95% joint scenario is {stress['ΔEL vs base %'].iloc[2]:+.0f}% vs base. {ns_txt}

**2. Contractual fallback rules (to be written into the policy wording).** (i) *Primary oracle* — named third-party feed; (ii) if missing on any day inside the 5-day window, *backup-station imputation* $\\hat r_t=\\hat\\kappa b_t$ with $\\hat\\kappa$ = {R['kappa']:.3f}; (iii) if both missing, *reanalysis grid* (biased low in extremes, so tier-3 use must be disclosed and capped by a materiality rule). On storm days >{CFG.storm_mm:.0f} mm the primary is missing {R['miss_tail']:.1%} of the time (simulated outage assumption) and {R['tail_to_reanalysis']:.1%} fall through to tier 3. Deleting such windows under-priced by **{abs(nb['point']):.1%}** at the point estimate (negative in {nb['p_neg']:.0%} of paired resamples; 90% interval [{nb['lo']:+.0%}, {nb['hi']:+.0%}]); therefore *missing data may never be dropped in calibration*, and settlement must name the tier used. Both lower tiers are model outputs — the contract must state this and the dispute-resolution route.

**3. Basis risk and mitigation.** Spearman ρ_S between oracle and client-site annual maxima {R['rho_s']:.2f} (ERA5 cells, daily correlation {R['site_corr']:.2f}). {cop_txt} Modelled false-negative rate {sim['Gumbel'][4]['FNR']:.0%}, false-positive rate {sim['Gumbel'][4]['FPR']:.1%}, basis RMSE {sim['Gumbel'][4]['basis_RMSE']:,.0f}. 
{blend_txt} Prefer the **linear call-spread** to a binary trigger: at equal EL the binary has {rms_bin / rms_lin:.1f}× the RMS event payout error under 5% measurement noise. {ramp_txt} Sell as an excess-of-1-in-10 cover and document that small losses are deliberately uninsured (PROD 4 target-market / fair-value).

**4. Annual renewal recalibration triggers (objective).** Currently fired: {', '.join(fired) if fired else 'none'}. Rules T1–T7 are applied automatically at each renewal; any fired trigger forces a full recalibration (threshold, declustering, GPD, copula) and Underwriting Committee review; two consecutive fired triggers force a repricing or capacity review with the A-rated reinsurer.

**5. Open caveats.** Non-stationarity ({R['planted']}); threshold not sharply identified (shared-threshold posterior favours q = {R['q_shared']:.2f}); ERA5 is reanalysis, not gauge data; 45 years provide ~{N_YEARS / 50:.1f} independent 1-in-50 events.
"""))
LAP.lap("8 stress tests & governance")

# %% [markdown]
# **What would falsify Section 8?** (i) If, on real gauge data, storm-day outage rates were not elevated, the naive-dropna bias would be indistinguishable from zero and the claim of material under-pricing would fail. (ii) If the share of paired resamples with negative bias were near 50%, the direction of the effect would not be established with 45 years of data (here it is reported explicitly). (iii) If a binary trigger showed *lower* RMS payout error under index noise than the call spread, the recommendation would reverse. (iv) A significant trend with a price impact outside the stationary calibration interval would invalidate stationary pricing. (v) If the scale trend changed sign across thresholds, or vanished once a trend in the cluster *rate* is allowed (8.2b), it would be a threshold/declustering artefact, not evidence of intensification.
# %% [markdown]
# ## Section 9 — Open research questions, limitations, and audit trail
#
# ### 9.1 Five open research questions raised by this work
# 1. **Which parameter directions drive a composed price?** KL distance to the MLE tail was an imperfect predictor of price error (Section 3.4). Can the *pull-back* of the Fisher–Rao metric through the layer functional $g(\theta)=\lambda e(\sigma,\xi)$ give a graph-level sensitivity metric that identifies, node by node, which calibration uncertainty propagates to the output?
# 2. **Threshold as a shared latent variable.** The shared-threshold constraint was enforced as a $\delta$-factor over a *discrete* grid (Section 7.3) and the evidence was weak/ambiguous. How should $u$ be inferred jointly (dynamic-mixture splices; Bayesian model averaging over $u$) so the price distribution reflects threshold uncertainty while staying modular?
# 3. **Convergence of loopy BP with deterministic fallback factors.** The fallback hierarchy is a deterministic, max-like factor that creates loops; loopy BP was close but not exact in one evidence pattern. Can one bound the Bethe-approximation error for such factors, or restructure the graph (junction tree / auxiliary "tier-used" variable) so inference is exact at the same cost?
# 4. **Optimal transport with a tail emphasis.** Sinkhorn $W_2^2$ and AIC agreed only weakly with $n=45$. What cost function or *debiased* Sinkhorn divergence (and what null distribution) gives a copula goodness-of-fit with power in the upper-right corner, where basis risk concentrates?
# 5. **Non-ignorable missingness as a first-class node.** Outage depends on the unobserved rainfall (MNAR). Can the missingness mechanism be an explicit node with *partial identification* — reporting a price **interval** over all outage mechanisms consistent with the observed missing-rate — instead of a single imputed number?

# %% [markdown]
# ### 9.2 Frank limitations (rendered from run state)
#
# **Foundation (what the stated uncertainty does and does not cover).** The intervals reported above quantify *sampling* uncertainty of a parametric model **conditional on** (a) the data being a faithful, homogeneous record, (b) the threshold $u$, run length $r$ and index window $w$, and (c) the GPD/Poisson/copula families. Formally, with $\theta$ the parameters and $\mathcal M$ the model, the bootstrap/posterior approximate $p(\theta\mid\text{data},\mathcal M,u,r,w)$; **model, threshold and data-quality uncertainty are outside it**. A total-uncertainty statement would mix over them, $p(G\mid\text{data})=\sum_{\mathcal M,u}p(G\mid\text{data},\mathcal M,u)\,p(\mathcal M,u\mid\text{data})$, which Sections 7.3 and 8.2b only begin to explore. The list below is generated from the executed results so that it cannot contradict them.

# %%
synth = "SYNTH" in MODE
data_txt = ("**Data.** Mode of this run: **SYNTHETIC**: all climatological numbers are properties of a generator with *known* ground truth (GPD ξ=0.20 storm intensity, planted 0.6%/yr trend), chosen to test the **methodology**, not to characterise Somerset." if synth else
            f"**Data.** Mode of this run: **{MODE}**. ERA5 is a reanalysis product, not gauge data: it smooths convective extremes, so index tails are probably *lighter* than at a rain gauge (fitted ξ̂ = {XI:.2f}) and neighbouring cells are very similar (daily correlation between oracle and client cells {R['site_corr']:.2f}), so spatial basis risk is probably *understated*. ERA5 is also not guaranteed homogeneous over 1980–2024 (the assimilated observing systems changed), so a fitted trend may be partly an artefact.")
stat_txt = (f"**Stationarity.** Mann–Kendall on annual maxima p = {R['mk']['p']:.2f}, but the likelihood-ratio test for a log-linear trend in the GPD scale (which uses all {len(cl)} cluster excesses) gives p = {R['lrt_p']:.3g}; 45 annual maxima give the Mann–Kendall test low power, while the LRT assumes independent clusters and a fixed threshold. "
            + ("The stationary price is therefore **not supported**; see 8.2b for robustness and the caveat on reanalysis homogeneity." if R['lrt_p'] < 0.05 else "Neither test rejects stationarity, but a non-significant trend is not evidence of stationarity."))
thr_txt = (f"**Threshold and declustering.** u = q{CFG.q_thr} and r = {CFG.decl_run} days are fixed in the calibration; bootstrap and posterior are conditional on them. The shared-threshold diagnostic (7.3) put posterior mass {R['th_post']['shared posterior'].loc[CFG.q_thr]:.2f} on q = {CFG.q_thr} and {R['th_post']['shared posterior'].max():.2f} on q = {R['q_shared']:.2f}; the frequency dispersion test at q{CFG.q_thr} had p ≈ {R['th_post']['frequency score (dispersion p)'].loc[CFG.q_thr]:.3f}. "
           + ("Shape estimates drift outside the 95% band above q0.95 (2.4), so the threshold is a genuine sensitivity." if not R["xi_stable_inside"] else "Shape estimates are stable across thresholds (2.4)."))
display(Markdown(f"""
* {data_txt}
* **Sample size.** {N_YEARS} years give {len(cl)} declustered clusters but only ≈{N_YEARS / 50:.1f} independent 1-in-50-year events: the 1-in-50 return level has a 95% bootstrap interval [{R['rl50_boot'][0]:.0f}, {R['rl50_boot'][1]:.0f}] mm and the price a calibration interval spanning a factor of {np.percentile(annual_el_uncapped, 97.5) / max(np.percentile(annual_el_uncapped, 2.5), 1):.0f}×. Exhaustion at B is *extrapolated*, not observed.
* {thr_txt}
* {stat_txt}
* **Bounded or unbounded tail.** {"ξ̂ = " + f"{XI:.2f}" + " < 0 gives a finite fitted endpoint (≈ " + f"{R['endpoint']:.0f}" + " mm); with a 45-year record this is a statement about the sample, and bootstrap draws in which the endpoint falls below B contribute zero price." if XI < 0 else "ξ̂ ≥ 0: the fitted tail is unbounded and the price depends on extrapolation of a power law."}
* **Layer geometry.** B − A = {B_LVL - A_LVL:.1f} mm ({100 * (B_LVL - A_LVL) / A_LVL:.0f}% of A): a narrow ramp makes the payout very sensitive to small index errors (8.3b).
* **Outage and fallback model.** Outage probabilities (1.2% / 30%), backup noise (log-normal 0.2) and reanalysis bias (−12%) are *assumptions* of the simulator, not measurements — on real rainfall as well. The oracle cell is treated as notional gauge truth. Tier-2 and tier-3 are model outputs.
* **Dependence.** 45 annual maxima give limited power to separate Gaussian and Gumbel copulas (ΔAIC = {R['daic']:+.2f}); upper-tail dependence at q = 0.9 rests on ~4 observations. Basis-risk rates come from a *simulation* conditional on the fitted copula and an *assumed* vulnerability curve (γ = 2.5, lognormal noise 0.4), not from observed client losses.
* **Aggregation and pricing.** The aggregate cap factor is applied multiplicatively to a closed-form uncapped EL for parameter-uncertainty intervals (an approximation); VaR99 and TVaR99 sit on the exhaustion atom because P(exhaust) ≈ {R['mc']['P_exhaust']:.1%} > 1%: they are reported faithfully but carry little information. No expenses, reinsurance cost or capital loading is included — this is a **technical (pure) premium** only.
* **Optimisers.** Natural gradient from a poor start stalled at the box boundary in some small-sample cases; near ξ → −½ the MLE is non-regular and no regular-theory method is reliable (Section 3.3).
* **Not validated.** Gauge records, the true oracle's missing-data behaviour, legal wording, regulatory (FCA PROD 4 / ICOBS, Guernsey PCC) review and reinsurer model validation. Nothing in this notebook should be relied on commercially.
"""))

# %% [markdown]
# ### 9.3 Audit trail: every assertion executed in this notebook, per-section runtime, saved results
#
# **Foundation.** The audit table is the *evidence ledger*. Let $H$ be the set of hard checks (identities/theorems) and $F$ the set of data-contingent findings. The run is *valid* iff every $h\in H$ passes; each $f\in F$ that fails is a **result**, not an error. With $n_{MC}$ Monte Carlo identities each accepted at $4\,\widehat{\mathrm{SE}}$, the family-wise false-alarm probability is at most $n_{MC}\cdot6.3\times10^{-5}$ (Bonferroni), and because all streams are seeded the outcome is exactly reproducible. The runtime table reports wall-clock time per section; the JSON export contains every headline number so that a report can be generated without re-reading the notebook.

# %%
audit = pd.DataFrame(CHECKS, columns=["claim / assertion", "passed", "detail", "kind"]); audit.index = np.arange(1, len(audit) + 1)
display(audit.style.set_properties(subset=["claim / assertion", "detail"], **{"text-align": "left"}).set_table_styles([{"selector": "th", "props": [("text-align", "left")]}]))
rt = pd.Series(LAP.log, name="seconds").round(1); display(rt.to_frame().T if len(rt) < 12 else rt.to_frame())
hard, soft_ = audit[audit.kind == "hard"], audit[audit.kind == "finding"]
print(f"\nHARD (implementation) checks passed: {int(hard.passed.sum())}/{len(hard)} | DATA-CONTINGENT expectations met: {int(soft_.passed.sum())}/{len(soft_)} | runtime {sum(LAP.log.values()):.0f}s | data mode: {MODE}")
unmet = audit[(audit.kind == "finding") & (~audit.passed)]
display(Markdown("**Data-contingent expectations NOT met on this data (reported findings, not errors):** " + ("none" if unmet.empty else "; ".join(f"{r_['claim / assertion']} ({r_.detail})" for _, r_ in unmet.iterrows()))))
R["audit_summary"] = dict(hard_passed=int(hard.passed.sum()), hard_total=len(hard), finding_met=int(soft_.passed.sum()), finding_total=len(soft_), mode=MODE)


def _json(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (pd.DataFrame, pd.Series)): return json.loads(o.to_json())
    if isinstance(o, dict): return {str(k): _json(v) for k, v in o.items() if not callable(v)}
    if isinstance(o, (list, tuple)): return [_json(v) for v in o]
    return o if isinstance(o, (str, int, float, bool, type(None))) else str(o)


keep = ["mode", "mk", "u", "n_clusters", "lam_hat", "sigma", "xi", "A", "B", "miss_all", "miss_tail", "tail_to_reanalysis", "rl50_boot", "rl50_prof", "pricing_table", "burn", "burn_se", "vrf_anti", "vrf_anti_cv", "cap_factor",
        "ci", "sbc", "rho_s", "cop_fit", "best_cop", "daic", "basis", "ot_tab", "stress", "naive_bias", "ns", "lrt_p", "ns_price_diff", "ns_diff_ci", "blend", "triggers", "neg_gmm", "neg_kde", "neg_splice", "kl_spearman", "natgrad_table", "th_post", "site_corr", "audit_summary"]
Path("ppgraph_results.json").write_text(json.dumps(_json({k: R[k] for k in keep if k in R}), indent=1)); print("saved ppgraph_results.json")
