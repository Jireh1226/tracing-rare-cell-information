from run_incremental_readouts import planned_jobs


def test_incremental_jobs_match_canonical_readouts():
    jobs = planned_jobs({'folds': [{'selected_widths':[8,128]} for _ in range(3)]}, list(range(5)))
    assert len(jobs) == len({j['name'] for j in jobs}) == 150
    assert sum(j['source_run']=='input' for j in jobs) == 15
    for fold in range(3):
        assert sum(j['fold']==fold and j['source_run']!='input' for j in jobs) == 45
        assert {j['seed'] for j in jobs if j['fold']==fold} == set(range(5))
