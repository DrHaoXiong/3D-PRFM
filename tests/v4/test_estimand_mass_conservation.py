from __future__ import annotations

import pandas as pd

from rpfm.domain.v4.estimand import assert_mass_conservation, assign_signal_mass


def test_signal_mass_conservation_with_unassigned() -> None:
    probs = pd.DataFrame(
        {
            "variant_id": ["v1", "v1", "v2"],
            "gene_id": ["g1", "g2", "g3"],
            "r_given_variant": [0.25, 0.75, 1.0],
        }
    )
    result = assign_signal_mass(
        signal_id="s1",
        alpha_qc={"v1": 0.6, "v2": 0.4},
        assignability={"v1": 0.5, "v2": 0.0},
        gene_probabilities=probs,
    )

    assert_mass_conservation(result)
    assert result.unassigned_mass.U_k_v.sum() == 0.7

