import io
from collections.abc import Callable

import biotite.structure as bs
import numpy as np
import pytest

from esm.utils import residue_constants
from esm.utils.structure.protein_chain import ProteinChain
from esm.utils.structure.protein_complex import ProteinComplex

SELENOMETHIONINE_CIF = """\
data_TEST
_entity.id 1
_entity.type polymer
_entity_poly.entity_id 1
_entity_poly.pdbx_strand_id A
_entity_poly.pdbx_seq_one_letter_code_can AMG
_pdbx_struct_assembly_gen.assembly_id 1
_pdbx_struct_assembly_gen.oper_expression 1
_pdbx_struct_assembly_gen.asym_id_list A
_pdbx_struct_oper_list.id 1
_pdbx_struct_oper_list.matrix[1][1] 1
_pdbx_struct_oper_list.matrix[1][2] 0
_pdbx_struct_oper_list.matrix[1][3] 0
_pdbx_struct_oper_list.matrix[2][1] 0
_pdbx_struct_oper_list.matrix[2][2] 1
_pdbx_struct_oper_list.matrix[2][3] 0
_pdbx_struct_oper_list.matrix[3][1] 0
_pdbx_struct_oper_list.matrix[3][2] 0
_pdbx_struct_oper_list.matrix[3][3] 1
_pdbx_struct_oper_list.vector[1] 0
_pdbx_struct_oper_list.vector[2] 0
_pdbx_struct_oper_list.vector[3] 0
loop_
_pdbx_poly_seq_scheme.asym_id
_pdbx_poly_seq_scheme.seq_id
_pdbx_poly_seq_scheme.auth_seq_num
_pdbx_poly_seq_scheme.pdb_strand_id
A 1 1 A
A 2 2 A
A 3 3 A
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM   1 C  CA . ALA A 1 1 ? 0.0 0.0 0.0 1.0 20.0 1 A 1
HETATM 2 C  CA . MSE A 1 2 ? 3.8 0.0 0.0 1.0 20.0 2 A 1
HETATM 3 SE SE . MSE A 1 2 ? 5.0 2.0 0.0 1.0 20.0 2 A 1
ATOM   4 C  CA . GLY A 1 3 ? 7.6 0.0 0.0 1.0 20.0 3 A 1
#
"""
SELENOMETHIONINE_PDB = """\
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
HETATM    2  CA  MSE A   2       3.800   0.000   0.000  1.00 20.00           C
HETATM    3 SE   MSE A   2       5.000   2.000   0.000  1.00 20.00          SE
ATOM      4  CA  GLY A   3       7.600   0.000   0.000  1.00 20.00           C
END
"""


@pytest.mark.parametrize(
    "read, text",
    [
        (ProteinChain.from_mmcif, SELENOMETHIONINE_CIF),
        (
            lambda file: next(iter(ProteinChain.chain_iterable_from_mmcif(file))),
            SELENOMETHIONINE_CIF,
        ),
        (ProteinComplex.from_mmcif, SELENOMETHIONINE_CIF),
        (ProteinChain.from_pdb, SELENOMETHIONINE_PDB),
        (ProteinComplex.from_pdb, SELENOMETHIONINE_PDB),
    ],
)
def test_readers_keep_selenomethionine(
    read: Callable[[io.StringIO], ProteinChain | ProteinComplex], text: str
) -> None:
    protein = read(io.StringIO(text))
    assert protein.sequence == "AMG"
    ca, sd = (residue_constants.atom_order[name] for name in ("CA", "SD"))
    np.testing.assert_allclose(protein.atom37_positions[:, ca, 0], [0, 3.8, 7.6])
    np.testing.assert_allclose(protein.atom37_positions[1, sd], [5, 2, 0])


@pytest.fixture
def sap_chain() -> ProteinChain:
    positions = np.full((5, 37, 3), np.nan)
    # Missing terminal/interior residues exercise residue aggregation locally.
    for residue, atoms in {
        1: {"N": -5, "CA": -4, "C": -3, "O": -2, "OXT": -1, "CB": 0},
        3: {"N": 5, "CA": 6, "C": 7, "O": 8, "OXT": 9, "CB": 10, "CG": 11},
    }.items():
        for name, x in atoms.items():
            positions[residue, residue_constants.atom_order[name]] = [x, 0, 0]
    return ProteinChain.from_atom37(positions, sequence="AAADA")


@pytest.mark.parametrize("atom_name", ["N", "CA", "C", "O", "OXT"])
def test_sap_ignores_backbone_sasa(
    sap_chain: ProteinChain, monkeypatch: pytest.MonkeyPatch, atom_name: str
) -> None:
    arr = sap_chain.atom_array_no_insertions
    sasa = np.where(arr.atom_name == atom_name, 100.0, 0.0)
    assert np.count_nonzero(sasa) == 2
    monkeypatch.setattr(bs, "sasa", lambda _: sasa.copy())

    np.testing.assert_array_equal(sap_chain.sap_score(), np.zeros(len(arr)))
    assert sap_chain.sap_score(aggregation="protein") == 0.0


@pytest.mark.parametrize("backbone_sasa", [0.0, 1000.0])
def test_sap_sidechain_neighborhoods_and_aggregation(
    sap_chain: ProteinChain, monkeypatch: pytest.MonkeyPatch, backbone_sasa: float
) -> None:
    arr = sap_chain.atom_array_no_insertions
    sasa = np.full(len(arr), backbone_sasa)
    sasa[(arr.res_name == "ALA") & (arr.atom_name == "CB")] = 32.39045
    sasa[(arr.res_name == "ASP") & (arr.atom_name == "CB")] = 55.1045
    sasa[(arr.res_name == "ASP") & (arr.atom_name == "CG")] = 22.0418
    monkeypatch.setattr(bs, "sasa", lambda _: sasa.copy())

    ala_score = 0.5 * 0.116
    asp_cb_score = 0.5 * -0.472
    asp_score = 0.7 * -0.472
    expected = np.where(arr.res_name == "ALA", ala_score, asp_score)
    # ASP N is exactly 5 A from both CB atoms, but outside the ASP CG neighborhood.
    expected[(arr.res_name == "ASP") & (arr.atom_name == "N")] = (
        ala_score + asp_cb_score
    )
    atom_scores = sap_chain.sap_score(aggregation="atom")
    np.testing.assert_allclose(atom_scores, expected)
    assert len(atom_scores) == len(arr)
    assert np.any(atom_scores > 0) and np.any(atom_scores < 0)

    np.testing.assert_allclose(
        sap_chain.sap_score(aggregation="residue"),
        [
            np.nan,
            ala_score,
            np.nan,
            (ala_score + asp_cb_score + 6 * asp_score) / 7,
            np.nan,
        ],
        equal_nan=True,
    )
    protein_score = sap_chain.sap_score(aggregation="protein")
    assert protein_score == pytest.approx(atom_scores[atom_scores > 0].sum())
    assert protein_score == pytest.approx(6 * ala_score)


def test_sap8_signed_neighbors_before_positive_sum(
    sap_chain: ProteinChain, monkeypatch: pytest.MonkeyPatch
) -> None:
    arr = sap_chain.atom_array_no_insertions
    sasa = np.zeros(len(arr))
    sasa[(arr.res_name == "ALA") & (arr.atom_name == "CB")] = 32.39045
    sasa[(arr.res_name == "ASP") & (arr.atom_name == "CB")] = 55.1045
    monkeypatch.setattr(bs, "sasa", lambda _: sasa.copy())
    # Two signed sidechain sources at x=0 and x=10; include the radius boundary.
    x = arr.coord[:, 0]
    expected = (np.abs(x) <= 8) * 0.058 - (np.abs(x - 10) <= 8) * 0.236
    np.testing.assert_allclose(sap_chain.sap_score(sap_radius=8), expected)
    assert sap_chain.sap_score("protein", sap_radius=8) == pytest.approx(6 * 0.058)
    assert sap_chain.sap_score("protein") == pytest.approx(6 * 0.058)
