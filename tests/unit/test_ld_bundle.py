import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from rpfm.qc import audit_plink_ld_bundle


class LDBundleTests(unittest.TestCase):
    def test_bundle_aligns_effects_to_ld_alt_and_preserves_order(self):
        gwas = pd.DataFrame(
            {
                "normalized_variant_id": ["1:100:A:G", "1:200:C:T"],
                "grch38_chrom": ["1", "1"],
                "grch38_pos": [100, 200],
                "grch38_ref": ["A", "C"],
                "grch38_alt": ["G", "T"],
                "effect_allele_grch38": ["G", "C"],
                "other_allele_grch38": ["A", "T"],
                "effect_allele_frequency": [0.2, 0.7],
                "z": [1.0, 2.0],
                "is_palindromic": [False, False],
                "harmonization_pass": [True, True],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gwas_path = root / "gwas.parquet"
            matrix_path = root / "locus.vcor"
            variants_path = root / "locus.vcor.vars"
            afreq_path = root / "locus.afreq"
            prefix = root / "audited"
            pq.write_table(pa.Table.from_pandas(gwas, preserve_index=False), gwas_path)
            np.savetxt(matrix_path, np.array([[1.0, 0.2], [0.2, 1.0]]))
            variants_path.write_text("1:100:A:G\n1:200:C:T\n", encoding="utf-8")
            afreq_path.write_text(
                "#CHROM ID REF ALT ALT_FREQS OBS_CT\n"
                "1 1:100:A:G A G 0.21 1006\n"
                "1 1:200:C:T C T 0.31 1006\n",
                encoding="utf-8",
            )
            report = audit_plink_ld_bundle(
                gwas_path=gwas_path,
                matrix_path=matrix_path,
                variants_path=variants_path,
                afreq_path=afreq_path,
                output_prefix=prefix,
                chrom="1",
                start=1,
                end=300,
            )
            manifest = pd.read_parquet(f"{prefix}.variants.parquet")
            self.assertTrue(report["passed"])
            self.assertEqual(list(manifest["variant_id"]), ["1:100:A:G", "1:200:C:T"])
            self.assertEqual(list(manifest["z_alt"]), [1.0, -2.0])


if __name__ == "__main__":
    unittest.main()
