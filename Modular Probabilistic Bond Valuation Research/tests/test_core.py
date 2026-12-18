import numpy as np, pandas as pd, pytest
from bond_probabilistic.rates.affine import Vasicek, CIR
from bond_probabilistic.rates.simulation import simulate_vasicek_paths, mc_discount_factor, ols_vasicek_ar1
from bond_probabilistic.credit.hazard import PiecewiseHazard, annual_pd_to_hazard, hazard_to_annual_pd, risky_zcb_price, cds_par_spread
from bond_probabilistic.credit.structural import Merton, implied_asset_value_vol, black_cox_default_prob, structural_to_hazard
from bond_probabilistic.credit.recovery import fit_beta_regression
from bond_probabilistic.valuation.bond_pricer import BondSpec, CreditRatesParams, price_bond
from bond_probabilistic.valuation.waterfall import Tranche, WaterfallParams, simulate_waterfall
from bond_probabilistic.composition.interfaces import Port, StochasticMap, ModelGraph, tensor
from bond_probabilistic.composition.consistency import log_linear_pool
from bond_probabilistic.data.synthetic import make_synthetic_world
from bond_probabilistic.data.schema import validate_table, SchemaError
from bond_probabilistic.validation.metrics import spiegelhalter_z, crps_samples
from bond_probabilistic.validation.backtests import label_forward_defaults
from bond_probabilistic.uncertainty.sensitivity import sobol_indices

Q = Vasicek(0.35, 0.035, 0.011)

def test_vasicek_zcb_boundary_and_monotone():
    assert Q.zcb(0.03, 1e-9) == pytest.approx(1.0, abs=1e-8)
    P = Q.zcb(0.03, np.array([1, 2, 5, 10])); assert np.all(np.diff(P) < 0) and np.all(P > 0)

def test_vasicek_mc_matches_closed_form():
    t, r = simulate_vasicek_paths(Vasicek(0.35, 0.035, 0.011), 0.03, 5, 52, 40000, seed=1)
    D = mc_discount_factor(r, 1 / 52)[:, -1]; se = D.std() / np.sqrt(len(D))
    assert abs(D.mean() - Q.zcb(0.03, 5)) < 4 * se + 1e-4

def test_yield_decomposition_sums():
    m = Vasicek(0.35, 0.035, 0.011, lam=-0.2); d = m.decompose_yield(0.03, 10)
    assert d["yield"] == pytest.approx(d["expectations"] + d["convexity"] + d["risk_premium"], abs=1e-12)
    prem = (m.theta_q - m.theta) * (1 - m.B(10) / 10); assert d["risk_premium"] == pytest.approx(prem, abs=1e-6)

def test_cir_zcb_vs_mc():
    c = CIR(0.5, 0.04, 0.08); assert c.feller_ok
    rng = np.random.default_rng(0); n, steps, dt = 20000, 120, 5 / 120; r = np.full(n, 0.03); I = np.zeros(n)
    for _ in range(steps):
        r2 = c.exact_step(r, dt, rng); I += 0.5 * (r + r2) * dt; r = r2
    assert abs(np.exp(-I).mean() - c.zcb(0.03, 5)) < 2e-3

def test_no_arbitrage_forward_positive_discount_decreasing():
    assert Q.forward_rate(0.03, 3.0) == pytest.approx(-np.diff(np.log(Q.zcb(0.03, np.array([2.99999, 3.00001]))))[0] / 2e-5, rel=1e-3)

def test_pd_hazard_roundtrip():
    assert hazard_to_annual_pd(annual_pd_to_hazard(0.03)) == pytest.approx(0.03)

def test_piecewise_hazard_sampling_reproducible_and_correct():
    h = PiecewiseHazard(np.array([0, 2.0]), np.array([0.02, 0.08]))
    a = h.sample_default_time(200000, np.random.default_rng(5)); b = h.sample_default_time(200000, np.random.default_rng(5))
    assert np.array_equal(a, b) and abs((a < 3).mean() - h.pd_cum(3.0)[0]) < 0.004

def test_risky_zcb_bounds():
    D, S = np.exp(-0.04 * 5), np.exp(-0.03 * 5)
    assert risky_zcb_price(D, S, 0.4) < D and risky_zcb_price(D, S, 1.0) == pytest.approx(D)

def test_cds_credit_triangle():
    t = np.arange(0.25, 5.01, 0.25); lam = 0.02; s = cds_par_spread(np.exp(-0.03 * t), np.exp(-lam * t), t, 0.4)
    assert s == pytest.approx(lam * 0.6, rel=0.03)

def test_merton_put_call_parity_and_debt_identity():
    m = Merton(120, 100, 2, 0.03, 0.25); assert m.equity() + m.debt() == pytest.approx(m.V)
    assert m.debt() == pytest.approx(m.D * np.exp(-m.r * m.T) - m.put())

def test_merton_implied_roundtrip():
    from scipy.stats import norm
    m = Merton(150, 100, 1, 0.02, 0.3); sigma_E = norm.cdf(m.d1) * m.sigma * m.V / m.equity()
    V, s = implied_asset_value_vol(m.equity(), sigma_E, 100, 1, 0.02)
    assert V == pytest.approx(150, rel=1e-4) and s == pytest.approx(0.3, rel=1e-4)

def test_black_cox_exceeds_terminal_pd():
    assert black_cox_default_prob(120, 100, 3, 0.05, 0.25) > Merton(120, 100, 3, 0.05, 0.25, mu=0.05).pd_p()

def test_structural_to_hazard_nonneg_and_reconstructs():
    h = np.array([1., 2., 3.]); pdc = np.array([0.01, 0.03, 0.07]); lam = structural_to_hazard(pdc, h)
    assert np.all(lam >= 0); assert 1 - np.exp(-np.sum(lam * np.diff(np.r_[0, h]))) == pytest.approx(0.07)

def test_bond_price_zero_hazard_equals_riskfree_closed_form():
    s = BondSpec(maturity=5, coupon=0.0, freq=1)
    out = price_bond(s, CreditRatesParams(Q, 0.03, 1e-9), n_paths=40000, seed=0, risk_free=True)
    assert abs(out["price"] - 100 * Q.zcb(0.03, 5)) < 5 * out["se"] + 0.02

def test_credit_lowers_price_recovery_raises_it():
    s = BondSpec(maturity=5, coupon=0.06, freq=2)
    base = dict(rates=Q, r0=0.03)
    p_rf = price_bond(s, CreditRatesParams(lam0=0.02, **base), seed=2, risk_free=True)["price"]
    p_lo = price_bond(s, CreditRatesParams(lam0=0.02, rec_mean=0.2, **base), seed=2)["price"]
    p_hi = price_bond(s, CreditRatesParams(lam0=0.02, rec_mean=0.6, **base), seed=2)["price"]
    assert p_lo < p_hi < p_rf

def test_callable_never_worth_more_than_straight():
    base = dict(rates=Q, r0=0.03); c = CreditRatesParams(lam0=0.03, **base)
    straight = price_bond(BondSpec(5, 0.06, 2), c, seed=4)["price"]
    callable_ = price_bond(BondSpec(5, 0.06, 2, call_schedule={2.0: 102, 3.0: 101}), c, seed=4)["price"]
    assert callable_ <= straight + 1e-9

def test_pricer_reproducible_by_seed():
    s = BondSpec(); c = CreditRatesParams(Q, 0.03, 0.02)
    assert price_bond(s, c, n_paths=4000, seed=9)["price"] == price_bond(s, c, n_paths=4000, seed=9)["price"]

def test_waterfall_conserves_value_and_respects_priority():
    tr = [Tranche("sec", 100, 0, 0.8), Tranche("senior", 150, 0), Tranche("sub", 100, 1)]
    wp = WaterfallParams(220, 0.4, apr_leakage=0.0); r = simulate_waterfall(tr, wp, 20000, np.random.default_rng(0))
    paid = sum(r[t.name] * t.claim for t in tr) + r["equity_value"]
    assert np.allclose(paid, r["distributable"], atol=1e-6)
    assert np.all(r["senior"] >= r["sub"] - 1e-9)
    assert (r["sub"] > 1e-9).mean() <= (r["senior"] > 1e-9).mean() + 1e-12

def test_composition_paired_draws_and_type_check():
    a = Port("pd", "1", "P", 1.0); l = Port("lam", "1/yr", "Q", 1.0); l_bad = Port("lam", "1/yr", "P", 1.0)
    f = StochasticMap("pd2lam", (a,), (l,), lambda x, rng: {"lam": -np.log1p(-x["pd"])})
    g = StochasticMap("val", (l,), (Port("v"),), lambda x, rng: {"v": 100 * np.exp(-x["lam"])})
    h = StochasticMap("bad", (l_bad,), (Port("w"),), lambda x, rng: {"w": x["lam"]})
    gg = ModelGraph().add(f).add(g); out, log = gg.run({"pd": np.array([.01, .02, .05])}, 0)
    assert out["v"].shape == (3,) and [e["module"] for e in log] == ["pd2lam", "val"]
    with pytest.raises(TypeError): f >> h

def test_tensor_marks_independence():
    f = StochasticMap("f", (), (Port("a"),), lambda x, r: {"a": r.normal(size=5)}); g = StochasticMap("g", (), (Port("b"),), lambda x, r: {"b": r.normal(size=5)})
    t = tensor(f, g); assert any("INDEPENDENCE" in s for s in t.assumptions)

def test_log_linear_pool_between():
    p = log_linear_pool(np.array([0.01]), np.array([0.05]), 0.5); assert 0.01 < p[0] < 0.05

def test_schema_pit_guard():
    df = pd.DataFrame({"issuer_id": ["a"], "obs_date": [pd.Timestamp("2020-12-31")], "available_date": [pd.Timestamp("2020-01-01")], "sector": ["D"], "country": ["US"]})
    with pytest.raises(SchemaError): validate_table(df, "issuer_panel")

def test_schema_rejects_invalid_availability_dates():
    df = pd.DataFrame({"issuer_id": ["a"], "obs_date": [pd.Timestamp("2020-12-31")], "available_date": [pd.NaT], "sector": ["D"], "country": ["US"]})
    with pytest.raises(SchemaError, match="null values in required columns"):
        validate_table(df, "issuer_panel")

def test_forward_default_labels_use_calendar_horizon_and_censoring():
    obs = pd.DataFrame({
        "issuer_id": ["event", "no_event", "censored"],
        "obs_date": pd.to_datetime(["2020-01-31"] * 3),
        "censor_date": pd.to_datetime(["2020-02-01", "2021-01-31", "2020-12-31"]),
    })
    defaults = pd.DataFrame({
        "issuer_id": ["event"],
        "default_date": pd.to_datetime(["2020-02-01"]),
    })
    labelled = label_forward_defaults(obs, defaults)
    assert labelled["default_flag_next_12m"].astype("object").tolist() == [1, 0, pd.NA]

def test_forward_default_labels_do_not_mark_previously_defaulted_issuer_as_control():
    obs = pd.DataFrame({
        "issuer_id": ["already_defaulted"],
        "obs_date": pd.to_datetime(["2021-01-31"]),
        "censor_date": pd.to_datetime(["2022-01-31"]),
    })
    defaults = pd.DataFrame({
        "issuer_id": ["already_defaulted"],
        "default_date": pd.to_datetime(["2020-12-01"]),
    })
    labelled = label_forward_defaults(obs, defaults)
    assert pd.isna(labelled.loc[0, "default_flag_next_12m"])

def test_vendor_adapter_derives_and_checks_publication_date(tmp_path):
    from bond_probabilistic.data.adapters import FieldMap, load_csv_tables

    pd.DataFrame({
        "issuer": ["a"],
        "reported": ["2020-01-01"],
        "sector": ["D"],
        "country": ["US"],
    }).to_csv(tmp_path / "issuers.csv", index=False)
    mapped = load_csv_tables(
        tmp_path,
        {"issuer_panel": FieldMap({
            "issuer_id": "issuer",
            "obs_date": "reported",
            "sector": "sector",
            "country": "country",
        }, publication_lag_days=45)},
        {"issuer_panel": "issuers.csv"},
    )["issuer_panel"]
    assert mapped.loc[0, "available_date"] == pd.Timestamp("2020-02-15")

def test_osbap_query_includes_credit_and_available_liquidity_fields():
    from bond_probabilistic.data.osbap import _build_query

    query, optional = _build_query(
        "hf://datasets/OpenBondAssetPricing/CorporateBonds/monthly/main.parquet",
        {
            "cusip", "permno", "date", "cs", "ret_vw", "dur",
            "tmt", "age", "size", "illiq", "roll", "tvol",
        },
        "2010-01-01",
        "2020-01-01",
        1.0,
    )
    assert "cs AS credit_spread" in query
    assert "ret_vw AS bond_return" in query
    assert "illiq AS amihud_illiq" in query
    assert "date < DATE '2020-01-01'" in query
    assert optional == ["illiq", "roll", "tvol"]

def test_osbap_extractor_streams_and_reports_source_schema(monkeypatch, tmp_path):
    import sys
    import types
    from bond_probabilistic.data.osbap import extract_osbap_monthly

    queries = []
    class Result:
        def __init__(self, query):
            self.query = query
        def fetchdf(self):
            return pd.DataFrame({"column_name": [
                "cusip", "permno", "date", "cs", "ret_vw", "dur",
                "tmt", "age", "size", "illiq", "n_trades",
            ]})
        def fetchone(self):
            return (123,)

    class Connection:
        def execute(self, query):
            queries.append(query)
            return Result(query)
        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules, "duckdb", types.SimpleNamespace(connect=lambda **kwargs: Connection())
    )
    result = extract_osbap_monthly(
        tmp_path / "osbap.parquet",
        source="hf://datasets/OpenBondAssetPricing/CorporateBonds/monthly/test.parquet",
    )
    assert result["rows_written"] == 123
    assert "amihud_illiq" in result["optional_liquidity_columns"]
    assert "trade_count" in result["optional_liquidity_columns"]
    assert any(query.startswith("COPY (SELECT") for query in queries)

def test_osbap_extractor_does_not_replace_existing_output_by_default(tmp_path):
    from bond_probabilistic.data.osbap import extract_osbap_monthly

    source = tmp_path / "local.parquet"
    source.touch()
    source.touch()
    output = tmp_path / "already-there.parquet"
    output.touch()
    with pytest.raises(FileExistsError, match="output already exists"):
        extract_osbap_monthly(output, source=source)

def test_synthetic_reproducible():
    a = make_synthetic_world(3, 200, 8)["issuer_panel"]; b = make_synthetic_world(3, 200, 8)["issuer_panel"]; pd.testing.assert_frame_equal(a, b)

def test_spiegelhalter_calibrated_data_not_rejected():
    rng = np.random.default_rng(0); p = rng.uniform(0.01, 0.2, 5000); y = rng.random(5000) < p
    assert spiegelhalter_z(y, p)["p_two_sided"] > 0.01

def test_crps_normal_closed_form():
    from scipy.stats import norm
    x = np.random.default_rng(0).normal(size=(4000, 1)); y = np.array([0.3])
    exact = 1 * (0.3 * (2 * norm.cdf(0.3) - 1) + 2 * norm.pdf(0.3) - 1 / np.sqrt(np.pi)); assert crps_samples(x, y)[0] == pytest.approx(exact, abs=0.02)

def test_sobol_additive_model():
    f = lambda X: X[:, 0] + 2 * X[:, 1]; s = sobol_indices(f, np.array([[0, 1], [0, 1]]), 20000, 1)
    assert s["S1"][1] == pytest.approx(0.8, abs=0.05) and s["S1"][0] == pytest.approx(0.2, abs=0.05)

def test_beta_regression_recovers_mean():
    rng = np.random.default_rng(0); X = np.column_stack([np.ones(3000), rng.normal(size=3000)]); mu = 1 / (1 + np.exp(-(X @ [-0.4, 0.5])))
    y = rng.beta(mu * 8, (1 - mu) * 8); f = fit_beta_regression(X, y); assert f["beta"][1] == pytest.approx(0.5, abs=0.08) and f["phi"] == pytest.approx(8, rel=0.2)

def test_ols_vasicek_recovers():
    rng = np.random.default_rng(1); m = Vasicek(0.5, 0.04, 0.012); r = np.empty(6000); r[0] = 0.04
    for t in range(1, 6000): r[t] = m.exact_step(r[t - 1:t], 1 / 12, rng.standard_normal(1))[0]
    est = ols_vasicek_ar1(r, 1 / 12); assert est["theta"] == pytest.approx(0.04, abs=0.01) and est["sigma"] == pytest.approx(0.012, rel=0.1)
