"""One sd of a random effect per level of a categorical covariate (omega_by)."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

import exact
import pysaem
from pysaem import Dataset, Model, Population, Settings
from pysaem.individual import individualize

INTERCEPT = Model(states={}, odes={}, parameters=["m"], aux={"y": "m"}, outputs=["y"])
ONE_CMT = Model(states={"A": "0"}, parameters=["CL", "V"], odes={"A": "-CL/V*A"},
                aux={"C": "A/V"}, outputs=["C"], inputs={"dose": {"target": "A"}})
FAST = Settings(n_exploratory=300, n_smoothing=150, exploratory_autostop=False,
                smoothing_autostop=False, seed=1)


def hessian(f, x, h=1e-4):
    n = len(x)
    out = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            def at(si, sj):
                z = np.array(x, float)
                z[i] += si * h * abs(x[i])
                z[j] += sj * h * abs(x[j])
                return f(z)
            out[i, j] = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (
                4 * h * abs(x[i]) * h * abs(x[j])) if i != j else (
                at(1, 0) - 2 * f(np.array(x, float)) + at(-1, 0)) / (h * abs(x[i])) ** 2
    return out


def two_arms(n=(70, 70), omegas=(1.0, 3.0), mu=10.0, a=1.0, n_obs=6, seed=4):
    """Random intercept whose sd depends on the arm, A or B."""
    frames, ys = [], []
    for k, (arm, size, w) in enumerate(zip("AB", n, omegas)):
        df, y = exact.random_intercept(n_subjects=size, n_obs=n_obs, mu=mu, omega=w, a=a,
                                       seed=seed + k)
        df["ID"] += sum(n[:k])
        df["ARM"] = arm
        frames.append(df)
        ys.append(y)
    return pd.concat(frames, ignore_index=True), ys


def two_arms_loglik(theta, ys):
    mu, w_a, w_b, a = theta
    return sum(exact.random_intercept_loglik(mu, w, a, y) for w, y in zip((w_a, w_b), ys))


@pytest.fixture(scope="module")
def arms_fit():
    df, ys = two_arms()
    pop = Population.build(INTERCEPT, init={"m": 5.0}, distribution="normal", omega=1.0,
                           error="constant", omega_by={"m": "ARM"})
    res = pysaem.fit(INTERCEPT, Dataset.from_records(df, covariates=["ARM"]), pop, FAST)
    return res, ys


def test_one_omega_per_level_reaches_the_exact_mle(arms_fit):
    res, ys = arms_fit
    best = minimize(lambda u: -two_arms_loglik([u[0], *np.exp(u[1:])], ys),
                    [10.0, 0.0, 1.0, 0.0], method="BFGS").x
    mu, w_a, w_b, a = best[0], *np.exp(best[1:])
    p = res.parameters
    assert res.converged
    assert "omega_m" not in p
    assert p["m_pop"] == pytest.approx(mu, abs=0.02)
    assert p["omega_m_ARM_A"] == pytest.approx(w_a, rel=0.03)
    assert p["omega_m_ARM_B"] == pytest.approx(w_b, rel=0.03)
    assert p["a"] == pytest.approx(a, rel=0.02)
    assert res.ll == pytest.approx(two_arms_loglik([mu, w_a, w_b, a], ys), abs=0.3)
    # BICc: the typical value and both omegas by log(N), a by log(n_obs)
    n_subjects, n_obs = 140, 840
    assert res.n_parameters == 4
    assert res.bicc == pytest.approx(res.ofv + 3 * np.log(n_subjects) + np.log(n_obs))


def test_standard_errors_of_the_omegas_match_the_exact_information(arms_fit):
    res, ys = arms_fit
    names = ("m_pop", "omega_m_ARM_A", "omega_m_ARM_B", "a")
    x = [res.parameters[k] for k in names]
    se = np.sqrt(np.diag(np.linalg.inv(-hessian(lambda z: two_arms_loglik(z, ys), x))))
    for name, ref in zip(names, se):
        assert res.se[name] == pytest.approx(ref, rel=0.15), name
        lo, hi = res.ci[name]
        assert lo < res.parameters[name] < hi


def test_modes_and_shrinkage_use_the_omega_of_each_level(arms_fit):
    res, ys = arms_fit
    p = res.parameters
    m, a = p["m_pop"], p["a"]
    blups, scaled = [], []
    for w, y in zip((p["omega_m_ARM_A"], p["omega_m_ARM_B"]), ys):
        weight = w**2 / (w**2 + a**2 / y.shape[1])
        blups.append(m + weight * (y.mean(1) - m))
        scaled.append((blups[-1] - m) / w)
    assert np.allclose(res.individual["m_mode"], np.concatenate(blups), atol=2e-3)
    assert res.shrinkage["m"]["mode"] == pytest.approx(
        1 - np.std(np.concatenate(scaled), ddof=1), abs=0.01)


def test_estimated_population_carries_the_omegas_by_level(arms_fit):
    res, _ = arms_fit
    m = res.population["parameters"]["m"]
    assert m["omega_by"] == "ARM"
    assert m["omega_levels"] == pytest.approx({"A": res.parameters["omega_m_ARM_A"],
                                               "B": res.parameters["omega_m_ARM_B"]})
    assert m["omega"] == m["omega_levels"]["A"]
    # a new subject of the second arm alone is conditioned on the omega of that arm
    y = np.array([14.0, 13.0, 15.0])
    new = pd.DataFrame({"ID": 1, "TIME": [0.0, 1.0, 2.0], "DV": y, "ARM": "B"})
    ind = individualize(INTERCEPT, Population.from_dict(INTERCEPT, res.population),
                               Dataset.from_records(new, covariates=["ARM"]), FAST)
    w, mu, a = res.parameters["omega_m_ARM_B"], res.parameters["m_pop"], res.parameters["a"]
    blup = mu + w**2 / (w**2 + a**2 / 3) * (y.mean() - mu)
    assert ind.mode["m"].iloc[0] == pytest.approx(blup, abs=2e-3)


def test_a_group_dependent_omega_is_recovered_on_a_pharmacokinetic_model():
    # CL varies three times more in arm 1 than in arm 0; quadrature gives the exact maximum
    groups = [exact.simulate(n=40, w_cl=w, seed=s) for w, s in ((0.2, 21), (0.6, 22))]
    frames = []
    for k, (df, _) in enumerate(groups):
        df = df.copy()
        df["ID"] += 40 * k
        df["ARM"] = k
        frames.append(df)
    data = Dataset.from_records(pd.concat(frames, ignore_index=True), covariates=["ARM"])
    pop = Population.build(ONE_CMT, init={"CL": 1.0, "V": 5.0}, omega=0.5, error="proportional",
                           omega_by={"CL": "ARM"})
    res = pysaem.fit(ONE_CMT, data, pop, FAST)
    p = res.parameters
    names = ("CL_pop", "V_pop", "omega_CL_ARM_0", "omega_CL_ARM_1", "omega_V", "b")
    start = [p[k] for k in names]
    ys = [y for _, y in groups]

    def theta(t, k):
        return [t[0], t[1], t[2 + k], t[4], t[5]]
    centres = [exact.centers(theta(start, k), y) for k, y in enumerate(ys)]

    def ll(t):
        return sum(exact.loglik(theta(t, k), y, centers=c) for k, (y, c) in
                   enumerate(zip(ys, centres)))
    fit = minimize(lambda u: -ll(np.exp(u)), np.log(start), method="Nelder-Mead",
                   options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 4000, "maxfev": 4000})
    best = np.exp(fit.x)
    assert res.converged
    for name, ref, tol in zip(names, best, (0.01, 0.01, 0.06, 0.05, 0.05, 0.03)):
        assert p[name] == pytest.approx(ref, rel=tol), name
    assert p["omega_CL_ARM_1"] / p["omega_CL_ARM_0"] > 2
    assert res.ll == pytest.approx(ll(start), abs=0.5)
    assert res.ll <= -fit.fun + 0.5


def test_omega_by_refuses_what_it_cannot_estimate():
    df, _ = two_arms(n=(20, 20))
    df["WT"] = np.repeat(np.linspace(50, 90, 40), 6)
    data = Dataset.from_records(df, covariates=["ARM", "WT"])
    with pytest.raises(ValueError, match="categorical"):
        pysaem.fit(INTERCEPT, data, Population.build(
            INTERCEPT, distribution="normal", error="constant", omega_by={"m": "WT"}), FAST)
    with pytest.raises(ValueError, match="not found"):
        pysaem.fit(INTERCEPT, data, Population.build(
            INTERCEPT, distribution="normal", error="constant", omega_by={"m": "SEX"}), FAST)
    one = Dataset.from_records(df[df["ARM"] == "A"], covariates=["ARM"])
    with pytest.raises(ValueError, match="single value"):
        pysaem.fit(INTERCEPT, one, Population.build(
            INTERCEPT, distribution="normal", error="constant", omega_by={"m": "ARM"}), FAST)
    with pytest.raises(ValueError, match="correlation block"):
        Population.build(ONE_CMT, omega_by={"CL": "ARM"}, correlations=[["CL", "V"]])
    with pytest.raises(ValueError, match="random effect"):
        Population.build(ONE_CMT, no_iiv=["CL"], omega_by={"CL": "ARM"})
