import pandas as pd

from audit_marker_context import memberships


def test_exact_old_or_current_symbol_without_alias_guessing():
    row = pd.Series({'gene_symbols': 'H2AFZ', 'feature_name': 'H2AZ1'})
    assert memberships(row, {'first': {'H2AZ1'}, 'second': {'H2AFZ'}, 'absent': {'H2AZ2'}}) == {
        'first': True, 'second': True, 'absent': False}
    assert memberships(pd.Series({'gene_symbols': 'KNOWN', 'feature_name': None}),
                       {'set': {'OTHER'}}) == {'set': False}
