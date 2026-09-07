"""The sweep configuration is read from a file and checked."""

import pytest
import yaml

from brbwarm.config import EngineerConfig, SweepConfig

SWEEP = {
    "problems": ["truss", "rocket"],
    "algorithms": ["nsga3", "nsga2"],
    "populations": [105, 42],
    "evaluations": 1050,
    "seeds": [1, 2, 3],
    "arms": ["cold", "interview", "bluffing"],
}


def test_a_sweep_loads_from_yaml(tmp_path):
    path = tmp_path / "sweep.yaml"
    path.write_text(yaml.safe_dump({**SWEEP, "engineer": {"history": 60}}), encoding="utf-8")
    config = SweepConfig.from_yaml(path)
    assert config.problems == ["truss", "rocket"]
    assert config.engineer.history == 60
    assert config.engineer.weights == "lattice"
    assert config.hypervolume_reference == 1.1


def test_the_engineer_defaults_are_the_interview_the_paper_reports():
    engineer = EngineerConfig()
    assert engineer.ballpark == "centre"
    assert engineer.worst == 0
    assert engineer.hedge == 0.0


def test_duplicate_entries_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        SweepConfig.model_validate({**SWEEP, "seeds": [1, 1]})


def test_an_empty_list_is_rejected():
    with pytest.raises(ValueError):
        SweepConfig.model_validate({**SWEEP, "arms": []})


def test_a_non_positive_population_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        SweepConfig.model_validate({**SWEEP, "populations": [0]})


def test_unknown_keys_are_rejected():
    """A misspelt setting must not be silently ignored."""
    with pytest.raises(ValueError):
        SweepConfig.model_validate({**SWEEP, "evaluation": 1050})


def test_the_paper_configuration_parses():
    config = SweepConfig.from_yaml("config/paper.yaml")
    assert len(config.problems) == 12
    assert config.arms == ["cold", "interview", "bluffing"]
    assert config.evaluations == 1050
    assert len(config.seeds) == 20
