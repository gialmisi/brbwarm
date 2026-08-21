"""Author a prior, see the population it produces, and optionally run on it.

A thin interface over `brbwarm.sandbox.model`, which holds everything that
is not display. Run it with ``brbwarm sandbox``.
"""

import numpy as np
import pandas as pd
import streamlit as st

from brbwarm.metrics.quality import score_prior
from brbwarm.prior.brb import BRBPrior
from brbwarm.problem.base import ReferentialProblem
from brbwarm.problem.registry import available_problems
from brbwarm.sandbox import model
from brbwarm.viz import Series, objective_cloud, objective_planes, trajectories

# Colors held fixed across panels so an arm keeps its identity.
ARM_COLOURS = {model.WARM: "#F58518", model.COLD: "#4C78A8"}

# Points along the front used as the IGD reference and for drawing.
FRONT_POINTS = 400


def _sidebar() -> model.Scenario:
    """Collect the problem and run settings."""
    st.sidebar.header("Problem")
    problem = st.sidebar.selectbox(
        "problem", available_problems(), index=list(available_problems()).index("needle")
    )
    n = st.sidebar.slider("decision variables (n)", 3, 30, 10)
    k = st.sidebar.slider("key variables (k)", 2, min(n, 12), min(8, n))
    lam = st.sidebar.select_slider(
        "coupling weight (lambda)", options=[0.5, 1.0, 2.0, 4.0, 8.0, 20.0, 50.0], value=8.0
    )
    epsilon = st.sidebar.select_slider(
        "filler weight (epsilon)", options=[0.0, 0.01, 0.05, 0.1], value=0.01
    )

    st.sidebar.header("Run")
    population_size = st.sidebar.slider("population size", 20, 200, 91, step=1)
    budget = st.sidebar.slider("budget (generations)", 10, 500, 100, step=10)
    seed = st.sidebar.number_input("seed", min_value=0, max_value=10_000, value=1, step=1)

    return model.Scenario(
        n=n,
        k=k,
        lam=float(lam),
        epsilon=float(epsilon),
        population_size=population_size,
        budget=budget,
        seed=int(seed),
        problem=problem,
    )


def _rule_editor(family: ReferentialProblem, scenario: model.Scenario) -> pd.DataFrame:
    """Show the rule grid and return whatever it currently holds."""
    st.subheader("The rules")
    st.caption(
        "One row per rule. Each key variable is `low`, `medium`, `high`, or "
        f"`{model.SILENT}` for a variable the rule says nothing about; every "
        "objective takes a consequent. Rows can be added and deleted."
    )

    source = st.radio(
        "Start from",
        ["Correct rules", "Blank"],
        horizontal=True,
        help=(
            "Correct rules describe the truly efficient regions accurately, so "
            "they are the best a trustworthy expert could do."
        ),
    )
    if source == "Correct rules":
        addressed = st.slider("variables each rule comments on", 1, scenario.k, min(3, scenario.k))
        seeded = model.oracle_rows(family, addressed)
    else:
        seeded = model.blank_rows(family, count=1)

    # Re-seed the grid whenever the problem or the starting point changes;
    # otherwise a stale grid would silently refer to variables that no longer
    # exist.
    signature = (scenario.n, scenario.k, source, len(seeded), tuple(seeded[0]))
    if st.session_state.get("rules_signature") != signature:
        st.session_state["rules_signature"] = signature
        st.session_state["rules"] = pd.DataFrame(seeded)

    columns = {
        name: st.column_config.SelectboxColumn(name, options=list(model.ANTECEDENT_CHOICES))
        for name in model.variable_names(family)
    }
    columns.update(
        {
            name: st.column_config.SelectboxColumn(name, options=list(model.CONSEQUENT_CHOICES))
            for name in model.objective_names()
        }
    )
    columns["weight"] = st.column_config.NumberColumn("weight", min_value=0.01, step=0.1)

    return st.data_editor(
        st.session_state["rules"],
        column_config=columns,
        num_rows="dynamic",
        width="stretch",
        key="rule_grid",
    )


def _prior_summary(prior: BRBPrior, family: ReferentialProblem) -> None:
    """Report what the authored prior amounts to."""
    scores = score_prior(prior, family)
    believed = prior.believed_efficient_cells()

    left, middle, right = st.columns(3)
    left.metric("believed-efficient cells", len(believed))
    middle.metric("precision vs oracle", f"{scores['precision']:.2f}")
    right.metric("variables commented on", int(scores["addressed_variables"]))

    st.caption(
        "Precision and recall are measured only over the variables the prior "
        "addresses, so they must be read beside the count: naming all three "
        "bands of a single variable is trivially right while saying nothing."
    )
    with st.expander("What the rule base says"):
        st.code(prior.render_rules(), language="text")


def main() -> None:
    """Run the sandbox."""
    st.set_page_config(page_title="brbwarm sandbox", layout="wide")
    st.title("Prior sandbox")
    st.caption(
        "Author a belief rule base, see the initial population it produces "
        "against the one a cold start would give, and optionally run the "
        "optimizer from both."
    )

    scenario = _sidebar()
    family = scenario.family()
    front = family.analytic_front(FRONT_POINTS)

    edited = _rule_editor(family, scenario)
    st.session_state["rules"] = edited

    try:
        rule_set = model.rule_set_from_rows(edited.to_dict("records"), family)
    except ValueError as error:
        st.error(str(error))
        return

    prior = BRBPrior.construct_from_rules(rule_set)
    _prior_summary(prior, family)

    st.subheader("The initial population")
    populations = model.initial_populations(scenario, rule_set)
    series = [
        Series(label, family.evaluate(population), ARM_COLOURS[label])
        for label, population in populations.items()
    ]
    bounds = None
    view = st.radio("View", ["Objective planes", "3D scatter"], horizontal=True)
    figure = (
        objective_planes(series, front, bounds, "Initial population")
        if view == "Objective planes"
        else objective_cloud(series, front, bounds, "Initial population")
    )
    st.plotly_chart(figure, width="stretch")

    diagnostics = {
        label: model.population_diagnostics(family, population, front)
        for label, population in populations.items()
    }
    st.dataframe(
        pd.DataFrame(diagnostics).T.rename(
            columns={
                "igd": "IGD to front",
                "distance": "distance from the efficient set",
                "f1_extent": "f_1 extent",
            }
        ),
        width="stretch",
    )
    st.caption(
        "Distance from the efficient set is what the prior is trying to help with: "
        "zero on it. "
        "The f_1 extent says how much of the front the population spreads over."
    )

    st.subheader("Evolution")
    if st.button(f"Run {scenario.budget} generations from both populations", type="primary"):
        with st.spinner("Running..."):
            records = model.run_arms(scenario, populations)
            curves = model.igd_curves(family, records, front)
        st.session_state["run"] = {"records": records, "curves": curves, "scenario": scenario}

    stored = st.session_state.get("run")
    if not stored:
        st.info("Nothing run yet.")
        return
    if stored["scenario"] != scenario:
        st.warning("Settings changed since this run. Run again to refresh it.")

    st.plotly_chart(
        trajectories(
            [(label, values) for label, values in stored["curves"].items()],
            ylabel="IGD to the analytic front",
            title="Convergence",
            colours=[ARM_COLOURS[label] for label in stored["curves"]],
        ),
        width="stretch",
    )

    final = [
        Series(label, model.objectives_at(record), ARM_COLOURS[label])
        for label, record in stored["records"].items()
    ]
    st.plotly_chart(objective_planes(final, front, None, "Final population"), width="stretch")

    summary = {
        label: {
            "IGD at generation 1": values[0],
            "IGD at the horizon": values[-1],
            "area under the curve": float(np.trapezoid(values)),
        }
        for label, values in stored["curves"].items()
    }
    st.dataframe(pd.DataFrame(summary).T, width="stretch")


if __name__ == "__main__":
    main()
