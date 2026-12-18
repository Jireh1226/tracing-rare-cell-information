from run_main_fits_cpu import descriptors


def test_cpu_grid_matches_planned_135_fits():
    selections = {'folds': [{'selected_widths': [8,128]} for _ in range(3)]}
    tasks = descriptors(selections, list(range(5)))
    assert len(tasks) == len(set(tasks)) == 135
    assert sum(t[-1] for t in tasks) == 90
    assert sum(not t[-1] for t in tasks) == 45
    for f in range(3):
        for seed in range(5):
            for c in ['high','low','weighted']:
                assert {t[3:] for t in tasks if t[:3] == (f,seed,c)} == {
                    (0,8,True), (0,8,False), (1,128,True)}
