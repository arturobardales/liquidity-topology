"""Tests that the release's own estimators agree with established libraries.

Inputs: none (seeded synthetic panels and graphs built in memory).
Outputs: unittest results. Each test prints the largest difference it found.
Usage: python -m unittest discover -s tests -v

Reference implementations: statsmodels WLS on explicit dummies, pyfixest feols and networkx.
Covers common/rd.py, the surprise regression of 02_rate_sign_usmpd.py, common/network.py,
the need function of 08_netting_need.py and the placebo logic of 01_hourly_rd.py.
"""
import contextlib
import importlib.util
import io
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pyfixest as pf
import statsmodels.api as sm
from scipy.linalg import qr

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from common import network, rd


def load_script(folder, name):
    """Import a numbered script as a module."""
    spec   = importlib.util.spec_from_file_location(name.replace(".py", ""), CODE_DIR / folder / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rate_sign   = load_script("05_estimation", "02_rate_sign_usmpd.py")
netting     = load_script("04_network_measures", "08_netting_need.py")
hourly_rd   = load_script("05_estimation", "01_hourly_rd.py")
BANDWIDTH   = 3
HOURS       = range(8, 20)


# --- Synthetic data ---

def unbalanced_panel(seed, n_days=60, n_events=7, drop=0.2):
    """Return (P, days, events) with random missing day-hours, NaN outcomes and a surprise column.

    Outcome y has date effects, weekday-hour effects, noise and a jump on event days after 14:00.
    """
    rng     = np.random.default_rng(seed)
    start   = date(2021, 3, 1)
    days    = [(start + timedelta(days=i)).isoformat() for i in range(n_days)]
    events  = sorted(rng.choice(days, n_events, replace=False).tolist())
    day_fx  = dict(zip(days, rng.normal(size=n_days)))
    cell_fx = rng.normal(size=(7, 24))
    panel   = {}

    for day in days:
        weekday = date.fromisoformat(day).weekday()

        for hour in HOURS:
            if rng.random() < drop:
                continue
            jump  = 0.8 if (day in events and hour >= 14) else 0.0
            value = day_fx[day] + cell_fx[weekday, hour] + jump + rng.normal(scale=0.5)
            panel[(day, hour)] = {"y": np.nan if rng.random() < 0.03 else value}

    return panel, days, events


def design_frame(P, sample, bandwidth, events):
    """Rebuild the RD rows independently of common/rd.py as a DataFrame with explicit regressors."""
    rows = []

    for day in sample:
        for hour in range(14 - bandwidth, 14 + bandwidth):
            cell = P.get((day, hour))
            if cell is None or np.isnan(cell["y"]):
                continue
            m = hour + 0.5 - 14
            rows.append(dict(date=day, wh=f"{date.fromisoformat(day).weekday()}|{hour}", y=cell["y"],
                             m=m, post=float(m > 0), w=1 - abs(m) / bandwidth,
                             event=float(day in events)))
    frame            = pd.DataFrame(rows)
    frame["ev_post"] = frame.event * frame.post
    frame["ev_m"]    = frame.event * frame.m
    frame["ev_mpost"] = frame.event * frame.m * frame.post
    return frame


def dummies(frame):
    """Return the date and weekday-hour dummies reduced to a full-column-rank set with the same span.

    Unbalanced panels split the date and weekday-hour graph into pieces, so the full set is rank deficient.
    statsmodels takes a pseudo-inverse with a fixed tiny cutoff and loses about 1e-7 on such a set.
    Pivoted QR keeps one independent column per direction, so the fit is exact and the span is unchanged.
    """
    full      = pd.get_dummies(frame[["date", "wh"]], dtype=float).to_numpy()
    _, R, piv = qr(full, mode="economic", pivoting=True)
    rank      = int((np.abs(np.diag(R)) > 1e-8 * np.abs(R[0, 0])).sum())
    return full[:, piv[:rank]]


# --- Tests: common/rd.py ---

class RdAgainstStatsmodelsTest(unittest.TestCase):
    """RD.tau and wdemean against weighted least squares on explicit dummies."""

    def test_tau_matches_wls_on_dummies(self):
        """tau equals the event-post coefficient of statsmodels WLS within 1e-8 on unbalanced panels."""
        worst = 0.0

        for seed in range(5):
            P, days, events = unbalanced_panel(seed)
            frame           = design_frame(P, days, BANDWIDTH, events)
            X               = np.column_stack([frame[["ev_post", "ev_m", "ev_mpost"]].to_numpy(),
                                               dummies(frame)])
            fit             = sm.WLS(frame.y.to_numpy(), X, weights=frame.w.to_numpy()).fit()
            tau             = rd.RD(P, "y", days, BANDWIDTH).tau(events)
            worst           = max(worst, abs(tau - fit.params[0]))
            self.assertAlmostEqual(tau, fit.params[0], delta=1e-8)

        print(f"\nrd tau vs statsmodels WLS: max |diff| = {worst:.3e}")

    def test_tau_matches_pyfixest(self):
        """tau equals the pyfixest feols coefficient with date and weekday-hour effects and weights."""
        worst = 0.0

        for seed in range(3):
            P, days, events = unbalanced_panel(seed + 10)
            frame           = design_frame(P, days, BANDWIDTH, events)
            fit             = pf.feols("y ~ ev_post + ev_m + ev_mpost | date + wh", data=frame, weights="w")
            tau             = rd.RD(P, "y", days, BANDWIDTH).tau(events)
            worst           = max(worst, abs(tau - fit.coef()["ev_post"]))
            self.assertAlmostEqual(tau, fit.coef()["ev_post"], delta=1e-8)

        print(f"\nrd tau vs pyfixest feols: max |diff| = {worst:.3e}")

    def test_wdemean_equals_wls_residuals(self):
        """wdemean of a random column equals the WLS residual on the two dummy sets within 1e-8."""
        worst = 0.0

        for seed in range(3):
            P, days, events = unbalanced_panel(seed + 20)
            design          = rd.RD(P, "y", days, BANDWIDTH)
            frame           = design_frame(P, days, BANDWIDTH, events)
            D               = dummies(frame)
            column          = np.random.default_rng(seed).normal(size=len(frame))
            resid           = sm.WLS(column, D, weights=frame.w.to_numpy()).fit().resid
            got             = rd.wdemean(column[:, None], [design.di, design.wh], design.w)[:, 0]
            worst           = max(worst, float(np.abs(got - resid).max()))
            np.testing.assert_allclose(got, resid, atol=1e-8)
            # The outcome net of the effects is the same residual.
            np.testing.assert_allclose(design.yt, sm.WLS(frame.y.to_numpy(), D, weights=frame.w.to_numpy()).fit().resid,
                                       atol=1e-8)

        print(f"\nwdemean vs WLS residuals: max |diff| = {worst:.3e}")


# --- Tests: surprise interaction regression ---

def surprise_case(seed):
    """Return (P, sample, events, surprises) with day-specific surprises that move the jump."""
    P, days, events = unbalanced_panel(seed, n_events=9)
    rng             = np.random.default_rng(seed + 100)
    surprises       = {d: float(rng.normal(scale=5)) for d in events}

    for (day, hour), cell in P.items():
        if day in surprises and hour >= 14 and not np.isnan(cell["y"]):
            cell["y"] += 0.1 * abs(surprises[day]) + 0.05 * surprises[day]

    return P, days, events, surprises


def surprise_frame(P, sample, events, surprises):
    """Return the design frame with the |s| and s interactions added."""
    frame             = design_frame(P, sample, BANDWIDTH, events)
    s                 = frame.date.map(surprises).fillna(0.0)
    frame["ev_abs"]   = frame.ev_post * s.abs()
    frame["ev_sign"]  = frame.ev_post * s
    return frame


def wls_coefs(frame, s_by_row=None):
    """Return the |s| and s coefficients of the WLS on dummies."""
    if s_by_row is not None:
        frame = frame.assign(ev_abs=frame.ev_post * np.abs(s_by_row), ev_sign=frame.ev_post * s_by_row)
    X = np.column_stack([frame[["ev_post", "ev_m", "ev_mpost", "ev_abs", "ev_sign"]].to_numpy(), dummies(frame)])
    return sm.WLS(frame.y.to_numpy(), X, weights=frame.w.to_numpy()).fit().params[3:5]


class SurpriseRegressionTest(unittest.TestCase):
    """estimate() of 02_rate_sign_usmpd.py against statsmodels."""

    def test_point_estimates_and_permutation_stats_match_statsmodels(self):
        """b on |s| and c on s match WLS within 1e-8, and the permutation SE and p match a recomputation."""
        worst_coef, worst_se = 0.0, 0.0

        for seed in range(3):
            P, days, events, surprises = surprise_case(seed)
            rng                        = np.random.default_rng(seed)
            perms                      = [rng.permutation(len(events)) for _ in range(25)]

            with contextlib.redirect_stdout(io.StringIO()):
                got = rate_sign.estimate(P, "y", days, events, surprises, perms)

            frame    = surprise_frame(P, days, events, surprises)
            expected = wls_coefs(frame)
            s_array  = np.array([surprises[d] for d in events])
            position = {d: i for i, d in enumerate(events)}
            draws    = np.array([wls_coefs(frame, frame.date.map(
                                    lambda d: s_array[p][position[d]] if d in position else 0.0).to_numpy())
                                 for p in perms])
            want_se  = draws.std(0)
            want_p   = [float((np.abs(draws[:, j]) >= abs(expected[j])).mean()) for j in range(2)]

            worst_coef = max(worst_coef, abs(got["abs"] - expected[0]), abs(got["signed"] - expected[1]))
            worst_se   = max(worst_se, float(np.abs(np.array(got["se_perm"]) - want_se).max()))
            self.assertAlmostEqual(got["abs"], expected[0], delta=1e-8)
            self.assertAlmostEqual(got["signed"], expected[1], delta=1e-8)
            np.testing.assert_allclose(got["se_perm"], want_se, atol=1e-8)
            self.assertEqual(got["p_perm"], want_p)
            self.assertAlmostEqual(got["mean_abs_s"], float(np.abs(s_array).mean()), delta=1e-12)

        print(f"\nsurprise coefficients vs statsmodels: max |diff| = {worst_coef:.3e}, "
              f"permutation se: {worst_se:.3e}")


# --- Tests: common/network.py ---

def random_digraph(rng, n_nodes, n_edges):
    """Return (x, y, w) of a random multigraph without self-loops, with integer values."""
    x = rng.integers(0, n_nodes, n_edges)
    y = (x + rng.integers(1, n_nodes, n_edges)) % n_nodes
    w = rng.integers(1, 60, n_edges)
    return x.astype(np.int64), y.astype(np.int64), w.astype(float)


def nx_graph(x, y, w=None):
    """Return the networkx MultiDiGraph of the edge arrays, edge key = edge index."""
    G = nx.MultiDiGraph()
    G.add_nodes_from(range(int(max(x.max(), y.max())) + 1))

    for i in range(len(x)):
        G.add_edge(int(x[i]), int(y[i]), key=i, **({} if w is None else dict(capacity=int(w[i]), weight=-1)))

    return G


def nx_max_circulation(x, y, w):
    """Return the maximum circulation value as minus the cost of the min-cost circulation (cost -1 per unit)."""
    cost, _ = nx.network_simplex(nx_graph(x, y, w))
    return -cost


class NetworkAgainstNetworkxTest(unittest.TestCase):
    """scc_edges, b1 and max_circ against networkx."""

    def graphs(self):
        """Yield seeded random graphs of several sizes and densities."""
        rng = np.random.default_rng(7)

        for n_nodes, n_edges in [(4, 8), (6, 10), (8, 14), (8, 30), (12, 20), (15, 45), (20, 40), (30, 90)]:
            for _ in range(8):
                yield random_digraph(rng, n_nodes, n_edges), n_nodes

    def test_max_circ_objective_matches_networkx_min_cost_circulation(self):
        """The total equals the networkx optimum within 1e-6 and the flow is a feasible circulation."""
        worst = 0.0

        for (x, y, w), n_nodes in self.graphs():
            inside, labels, _ = network.scc_edges(x, y, n_nodes, np.arange(len(x)))
            total, flow, bad  = network.max_circ(x, y, w, inside, labels)
            want              = nx_max_circulation(x, y, w)
            worst             = max(worst, abs(total - want))
            self.assertEqual(bad, 0)
            self.assertAlmostEqual(total, want, delta=1e-6)

            # Conservation at every node and the capacity limit on every edge.
            net = np.zeros(n_nodes)
            np.add.at(net, x[inside], flow)
            np.add.at(net, y[inside], -flow)
            self.assertLess(np.abs(net).max(), 1e-6)
            self.assertTrue(((flow >= -1e-9) & (flow <= w[inside] + 1e-9)).all())

        print(f"\nmax_circ vs networkx network_simplex: max |diff| = {worst:.3e}")

    def test_max_circ_matches_networkx_max_flow_min_cost_transformation(self):
        """The same optimum comes from a super-source and super-sink transformation with max_flow_min_cost."""
        worst = 0.0

        for (x, y, w), n_nodes in list(self.graphs())[:30]:
            # Saturate every edge, then route the excess of each node through a super source and sink.
            # The circulation is the saturation minus the cheapest way to fix the imbalance.
            G      = nx.DiGraph()
            excess = np.zeros(n_nodes)
            np.add.at(excess, y, w)
            np.add.at(excess, x, -w)

            for i in range(len(x)):
                # Removing flow from an edge is a reverse arc with capacity w at cost 1 per unit.
                a, b = int(y[i]), int(x[i])
                mid  = ("e", i)
                G.add_edge(a, mid, capacity=int(w[i]), weight=0)
                G.add_edge(mid, b, capacity=int(w[i]), weight=1)

            need = int(np.maximum(excess, 0).sum())

            for v in range(n_nodes):
                if excess[v] > 0:
                    G.add_edge("S", v, capacity=int(excess[v]), weight=0)
                elif excess[v] < 0:
                    G.add_edge(v, "T", capacity=int(-excess[v]), weight=0)
            if need == 0:
                removed = 0
            else:
                flow_dict = nx.max_flow_min_cost(G, "S", "T")
                self.assertEqual(sum(flow_dict["S"].values()), need)
                removed = nx.cost_of_flow(G, flow_dict)

            inside, labels, _ = network.scc_edges(x, y, n_nodes, np.arange(len(x)))
            total, _, _       = network.max_circ(x, y, w, inside, labels)
            worst             = max(worst, abs(total - (w.sum() - removed)))
            self.assertAlmostEqual(total, w.sum() - removed, delta=1e-6)

        print(f"\nmax_circ vs networkx max_flow_min_cost: max |diff| = {worst:.3e}")

    def test_scc_edges_and_b1_match_networkx(self):
        """Edges inside SCCs and b1 = sum over non-trivial SCCs of E - V + 1 match networkx."""
        for (x, y, _), n_nodes in self.graphs():
            keep              = np.ones(len(x), bool)
            inside, labels, b1 = network.scc_edges(x, y, n_nodes, keep)
            G                 = nx_graph(x, y)
            want_edges, want_b1 = set(), 0

            for comp in nx.strongly_connected_components(G):
                if len(comp) < 2:
                    continue
                sub        = G.subgraph(comp)
                want_edges |= {k for _, _, k in sub.edges(keys=True)}
                want_b1    += sub.number_of_edges() - len(comp) + 1

            self.assertEqual(set(inside.tolist()), want_edges)
            self.assertEqual(b1, want_b1)

    def test_scc_edges_respects_keep_mask(self):
        """With a keep mask the indices refer to the kept subgraph, as for a networkx subgraph."""
        rng     = np.random.default_rng(3)
        x, y, _ = random_digraph(rng, 10, 40)
        keep    = rng.random(len(x)) < 0.6
        inside, _, b1 = network.scc_edges(x, y, 10, keep)
        kept    = np.flatnonzero(keep)
        G       = nx_graph(x[kept], y[kept])
        want    = set()
        want_b1 = 0

        for comp in nx.strongly_connected_components(G):
            if len(comp) >= 2:
                sub      = G.subgraph(comp)
                want    |= {k for _, _, k in sub.edges(keys=True)}
                want_b1 += sub.number_of_edges() - len(comp) + 1

        self.assertEqual(set(inside.tolist()), want)
        self.assertEqual(b1, want_b1)


# --- Tests: netting need ---

def reference_need(n_nodes, a, b, amount, batch):
    """Plain-Python need: the deepest cumulative net debit of each node at a batch boundary."""
    net = [dict() for _ in range(n_nodes)]

    for i in range(len(a)):
        net[a[i]][batch[i]] = net[a[i]].get(batch[i], 0) - int(amount[i])
        net[b[i]][batch[i]] = net[b[i]].get(batch[i], 0) + int(amount[i])

    result = []

    for per_batch in net:
        balance, lowest = 0, 0

        for key in sorted(per_batch):
            balance += per_batch[key]
            lowest   = min(lowest, balance)

        result.append(-lowest)

    return np.array(result, dtype=np.int64)


class NettingNeedAgainstReferenceTest(unittest.TestCase):
    """need() against a plain-Python loop."""

    def test_need_matches_reference_on_random_payments(self):
        """need equals the cumulative-net-outflow reference exactly for several batch lengths."""
        rng = np.random.default_rng(5)

        for _ in range(60):
            n_nodes = int(rng.integers(2, 12))
            count   = int(rng.integers(1, 80))
            a       = rng.integers(0, n_nodes, count)
            b       = (a + rng.integers(1, n_nodes, count)) % n_nodes
            amount  = rng.integers(1, 10**9, count).astype(np.int64)
            seconds = rng.integers(0, 86400, count)

            for window in netting.WINDOWS:
                batch = seconds // window
                got   = netting.need(n_nodes, a, b, amount, batch)
                want  = reference_need(n_nodes, a.tolist(), b.tolist(), amount, batch.tolist())
                np.testing.assert_array_equal(got, want)

        print("\nneed vs plain-Python reference: max |diff| = 0 (exact integers)")


# --- Tests: placebo logic ---

class PlaceboAgainstDirectTest(unittest.TestCase):
    """estimate_cell() placebo SE and p against a direct recomputation with statsmodels."""

    def test_se_and_p_match_direct_recomputation(self):
        """Replaying the same draws through statsmodels gives the same stat, placebo SE and p."""
        P, days, events = unbalanced_panel(42, n_days=70, n_events=6)
        pool            = [d for d in days if d not in events]
        sample          = sorted(set(pool) | set(events))
        original        = hourly_rd.N_PLACEBO
        hourly_rd.N_PLACEBO = 40

        try:
            got  = hourly_rd.estimate_cell(P, "y", sample, BANDWIDTH, events, pool, np.random.default_rng(9))
            sets = hourly_rd.draw_placebo_sets(np.random.default_rng(9), pool, len(events))
        finally:
            hourly_rd.N_PLACEBO = original

        def tau(evset):
            frame = design_frame(P, sample, BANDWIDTH, set(evset))
            X     = np.column_stack([frame[["ev_post", "ev_m", "ev_mpost"]].to_numpy(), dummies(frame)])
            return sm.WLS(frame.y.to_numpy(), X, weights=frame.w.to_numpy()).fit().params[0]

        stat    = tau(events)
        placebo = np.array([tau(s) for s in sets])

        self.assertEqual(len(sets), 40)
        self.assertAlmostEqual(got["stat"], stat, delta=1e-8)
        self.assertAlmostEqual(got["se"], float(placebo.std()), delta=1e-8)
        self.assertEqual(got["p"], float((np.abs(placebo) >= abs(stat)).mean()))
        self.assertEqual(got["n"], len(events))
        print(f"\nplacebo se vs direct: |diff| = {abs(got['se'] - placebo.std()):.3e}, "
              f"stat: {abs(got['stat'] - stat):.3e}")


if __name__ == "__main__":
    unittest.main()
