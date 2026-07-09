from rpfm.ingest.harmonize import (
    _classify_liftover_mappings,
    chromosome_sort_key,
    same_primary_chromosome,
)


def test_chromosome_sort_key_orders_primary_contigs() -> None:
    contigs = ["chrX", "2", "MT", "chr1", "Y", "22"]

    assert sorted(contigs, key=chromosome_sort_key) == ["chr1", "2", "22", "chrX", "Y", "MT"]


def test_same_primary_chromosome_rejects_cross_chromosome_mapping() -> None:
    assert same_primary_chromosome("chr1", "1")
    assert not same_primary_chromosome("1", "X")


def test_classify_liftover_mappings_excludes_non_primary_and_multiple() -> None:
    mappings = {
        1: [("chr1", 10, 11, "+")],
        2: [("chr11_KI270927v1_alt", 20, 21, "+")],
        3: [("chr2", 30, 31, "+"), ("chr2_KI270715v1_random", 40, 41, "+")],
    }

    unique, multiple, non_primary = _classify_liftover_mappings(mappings)

    assert unique == {1: ("1", 10, 11, "+")}
    assert multiple == {3}
    assert non_primary == {2}
