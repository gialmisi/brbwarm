def test_the_head_start_is_the_generations_the_cold_start_trails():
    from brbwarm.harness.report import head_start_generations

    # Generation 1 is the initial population: reaching the target there is no head start,
    # and a seed that never reaches it has none to report.
    assert head_start_generations([1, 4, None, 5]) == [0, 3, 4]
    assert head_start_generations([None, None]) == []
