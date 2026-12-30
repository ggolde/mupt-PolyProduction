"""Tests for ChainGenerator: linear and ladder polymers, and chains whose junction widths vary"""

import numpy as np
import pytest
from rdkit import Chem

from mupt.interfaces.rdkit.exporters import primitive_to_rdkit
from mupt.polymers.conventions import ConnectorConventions, EntryExit
from mupt.polymers.exceptions import ConventionError
from mupt.polymers.generators import ChainGenerator
from mupt.polymers.models.isomerism import Atactic, Isotactic, RegioRandom, draw_isomers
from mupt.polymers.models.sequence import SequenceAlternating, SequenceExplicit, SequenceMayoLewis, SequenceRandom
from mupt.polymers.models.size import SizeUniform
from mupt.polymers.topology import EDGE_BONDS, GRAPH_ENDS, NODE_UNIT, validate_topology

STYRENE = "[*:1]CC(c1ccccc1)[*:2]"
ETHYLENE = "[*:1]CC[*:2]"
MMA = "[*:1]CC(C)(C(=O)OC)[*:2]"
TTSBI = "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
TFTPN = "N#Cc1c([*:1])c([*:3])c(C#N)c([*:2])c1[*:4]"  # the PIM-1 partner of TTSBI
TRIMER_SMILES = "c1ccc(C(CC(C[*:1])c2ccccc2)CC(c2ccccc2)[*:2])cc1"
AA = "[*:1]C(=O)CCC(=O)[*:1]"  # step growth: a diacid, both ends marker 1
BB = "[*:2]NCCN[*:2]"  # and a diamine, both ends marker 2
AA_BB = ConnectorConventions(traversal_overrides={"aa": lambda markers: ((0, 1),), "bb": lambda markers: ((0, 1),)})
PIM1 = SequenceAlternating(["ttsbi", "tftpn"])

# junctions of varying width: A leaves through two exits, B through one
FAN_OUT = "[*:1]Cc1cc([*:3])c([*:5])cc1"
FAN_IN = "[*:4]c1ccc([*:2])cc1[*:6]"
ENTRY_EXIT = ConnectorConventions(traversal=EntryExit(entries={1, 4, 6}, exits={2, 3, 5}))


def _keys(G) -> list:
    return [key for _, key in sorted(G.nodes(data=NODE_UNIT))]


def _smiles(generator, G) -> str:
    from mupt.polymers.realize import realize_universe
    mol = primitive_to_rdkit(realize_universe([G], generator.template))
    return Chem.MolToSmiles(Chem.RemoveHs(mol))


def _canonical(smiles: str) -> str:
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles))


def _flips(p: float) -> RegioRandom:
    return RegioRandom({"flipped": (1, 3)}, prob={RegioRandom.UNSWAPPED: 1 - p, "flipped": p}, units=["ttsbi"])


@pytest.fixture(scope="module")
def polystyrene() -> ChainGenerator:
    return ChainGenerator({"sty": STYRENE}, size=SizeUniform(5, 15))


@pytest.fixture(scope="module")
def pim1() -> ChainGenerator:
    return ChainGenerator({"ttsbi": TTSBI, "tftpn": TFTPN}, size=6, sequence=PIM1)


@pytest.fixture(scope="module")
def alternating_widths() -> ChainGenerator:
    return ChainGenerator(
        {"A": FAN_OUT, "B": FAN_IN}, size=5, sequence=SequenceAlternating(["A", "B"]), conventions=ENTRY_EXIT,
    )


#region Homopolymers
def test_a_chain_is_a_path_of_the_drawn_size(polystyrene) -> None:
    for G in polystyrene.generate_topologies(10, seed=0):
        n = G.number_of_nodes()
        assert 5 <= n <= 15
        assert sorted(G.edges) == [(node, node + 1) for node in range(n - 1)]
        assert all(bonds == (((u, 1), (v, 0)),) for u, v, bonds in G.edges(data=EDGE_BONDS))
        assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((n - 1, 1),)}
        validate_topology(G, polystyrene.template)


def test_a_trimer_realizes_to_its_smiles() -> None:
    generator = ChainGenerator({"sty": STYRENE}, size=3)
    assert _smiles(generator, generator.generate_topology(np.random.default_rng(0))) == TRIMER_SMILES


def test_the_default_sequence_uses_every_unit() -> None:
    generator = ChainGenerator({"sty": STYRENE, "mma": MMA}, size=40)
    assert generator.sequence.labels == {"sty", "mma"}
    assert {key.label for key in _keys(generator.generate_topology(np.random.default_rng(0)))} == {"sty", "mma"}


def test_properties(polystyrene) -> None:
    key = polystyrene.lexicon.get_key("sty")
    assert (polystyrene.entries(key), polystyrene.exits(key)) == ((0,), (1,))
    assert polystyrene.isomerism == ()
    assert polystyrene.keys == (polystyrene.lexicon.get_key("sty"),)


def test_isomerism_models_may_come_from_an_iterator() -> None:
    model = Atactic()
    generator = ChainGenerator({"sty": STYRENE}, size=3, isomerism=(m for m in [model]))
    assert generator.isomerism == (model,)


def test_one_isomerism_model_may_be_given_alone() -> None:
    model = Atactic()
    alone = ChainGenerator({"sty": STYRENE}, size=10, isomerism=model)
    listed = ChainGenerator({"sty": STYRENE}, size=10, isomerism=[model])

    assert alone.isomerism == listed.isomerism == (model,)
    assert [_keys(G) for G in alone.generate_topologies(3, seed=0)] == [
        _keys(G) for G in listed.generate_topologies(3, seed=0)
    ]


#region Seeds
def test_a_seed_reproduces_a_batch(polystyrene) -> None:
    first, second = polystyrene.generate_topologies(5, seed=3), polystyrene.generate_topologies(5, seed=3)
    assert [_keys(G) for G in first] == [_keys(G) for G in second]


def test_draws_are_size_then_sequence_then_models() -> None:
    models = [Atactic(), RegioRandom({"swapped": (1, 2)}, prob={RegioRandom.UNSWAPPED: 0.7, "swapped": 0.3})]
    sequence = SequenceRandom({"sty": 1, "eth": 1})
    generator = ChainGenerator(
        {"sty": STYRENE, "eth": ETHYLENE}, size=SizeUniform(5, 15), sequence=sequence, isomerism=models,
    )

    rng = np.random.default_rng(11)
    n_units = generator.size.sample(1, rng)[0]
    expected = draw_isomers(sequence.sample(n_units, rng), models, generator.lexicon, rng)
    assert _keys(generator.generate_topology(np.random.default_rng(11))) == expected


#region Copolymers
def test_an_alternating_step_growth_copolymer() -> None:
    generator = ChainGenerator(
        {"aa": AA, "bb": BB}, size=4, sequence=SequenceAlternating(["aa", "bb"]), conventions=AA_BB,
    )
    G = generator.generate_topology(np.random.default_rng(0))

    assert [key.label for key in _keys(G)] == ["aa", "bb", "aa", "bb"]
    assert _smiles(generator, G) == _canonical("[*:1]C(=O)CCC(=O)NCCNC(=O)CCC(=O)NCCN[*:2]")


def test_units_that_cant_bond_raise_naming_both_keys() -> None:
    generator = ChainGenerator(
        {"aa": AA, "bb": BB}, size=10, sequence=SequenceRandom({"aa": 1, "bb": 1}), conventions=AA_BB,
    )
    with pytest.raises(ConventionError, match=r"Can't join UnitKey\(label='(aa|bb)'.*to the next unit UnitKey\(label='\1'"):
        generator.generate_topologies(20, seed=0)  # N.B.: some chain puts aa next to aa (or bb next to bb)


def test_a_terminal_copolymer_realizes() -> None:
    generator = ChainGenerator(
        {"S": STYRENE, "M": MMA},
        size=SizeUniform(10, 20),
        sequence=SequenceMayoLewis(feed={"S": 1, "M": 1}, reactivity={("S", "M"): 0.52, ("M", "S"): 0.46}),
        isomerism=[Atactic()],
    )
    universe = generator.realize(4, seed=1)

    assert len(universe.children) == 4
    assert {unit.label for chain in universe.children for unit in chain.children} == {"S", "M"}
    assert all(len(chain.connections.connectors_free) == 2 for chain in universe.children)


#region Isomerism
def test_isotactic_gives_one_sense_throughout() -> None:
    generator = ChainGenerator({"sty": STYRENE}, size=20, isomerism=[Isotactic()])
    for G in generator.generate_topologies(5, seed=0):
        assert len({key.isomer["tacticity"] for key in _keys(G)}) == 1


def test_tacticity_draws_only_for_tactic_units() -> None:
    generator = ChainGenerator(
        {"sty": STYRENE, "eth": ETHYLENE}, size=10, sequence=SequenceAlternating(["sty", "eth"]),
        isomerism=[Isotactic()],
    )
    keys = _keys(generator.generate_topology(np.random.default_rng(0)))

    assert all("tacticity" in key.isomer for key in keys if key.label == "sty")
    assert all(len(key.isomer) == 0 for key in keys if key.label == "eth")


def test_a_regio_swap_gives_head_to_head_junctions() -> None:
    swap = RegioRandom({"swapped": (1, 2)}, prob={RegioRandom.UNSWAPPED: 0.5, "swapped": 0.5})
    generator = ChainGenerator({"sty": STYRENE}, size=2, isomerism=[swap])
    G = next(
        G for G in generator.generate_topologies(50, seed=0)
        if [key.isomer["regiochemistry"] for key in _keys(G)] == ["unswapped", "swapped"]
    )

    assert G.edges[0, 1][EDGE_BONDS] == (((0, 1), (1, 1)),)  # CH(Ph) to CH(Ph)
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((1, 0),)}
    assert _smiles(generator, G) == _canonical("[*:1]CC(c1ccccc1)C(c1ccccc1)C[*:2]")


#region Ladders
def test_every_junction_bonds_both_strands(pim1) -> None:
    G = pim1.generate_topology(np.random.default_rng(0))
    validate_topology(G, pim1.template)

    assert all(len(bonds) == 2 for _, _, bonds in G.edges(data=EDGE_BONDS))
    assert [len(G.graph[GRAPH_ENDS][end]) for end in ("start", "end")] == [2, 2]


def test_a_ladder_exports_as_one_molecule_with_two_bonds_per_junction(pim1) -> None:
    universe = pim1.realize(1, seed=0)
    chain = universe.children[0]

    mol = primitive_to_rdkit(universe)
    assert len(Chem.GetMolFrags(mol)) == 1
    residue = {atom.GetIdx(): atom.GetPDBResidueInfo().GetResidueNumber() for atom in mol.GetAtoms()}
    inter_unit = [b for b in mol.GetBonds() if residue[b.GetBeginAtomIdx()] != residue[b.GetEndAtomIdx()]]
    assert len(inter_unit) == 2 * (len(chain.children) - 1)


def test_a_flip_pairs_the_other_strand() -> None:
    generator = ChainGenerator({"ttsbi": TTSBI, "tftpn": TFTPN}, size=40, sequence=PIM1, isomerism=[_flips(0.5)])
    bonds_into = {}  # the bonds of each tftpn -> ttsbi junction, by the ttsbi's regiochemistry
    for G in generator.generate_topologies(5, seed=0):
        for u, v, bonds in G.edges(data=EDGE_BONDS):
            key = G.nodes[v][NODE_UNIT]
            if key.label == "ttsbi":
                bonds_into.setdefault(key.isomer["regiochemistry"], set()).add(
                    tuple((i, j) for (_, i), (_, j) in bonds)
                )

    assert set(bonds_into) == {"unswapped", "flipped"}
    (straight,), (flipped,) = bonds_into["unswapped"], bonds_into["flipped"]
    assert {i for i, _ in straight} == {i for i, _ in flipped}  # the same tftpn exits...
    assert dict(straight) != dict(flipped)  # ...each bonded to the other ttsbi entry


def test_the_flip_fraction_is_its_probability() -> None:
    generator = ChainGenerator(
        {"ttsbi": TTSBI, "tftpn": TFTPN}, size=400, sequence=PIM1, isomerism=[_flips(0.3)],
    )
    keys = [key for G in generator.generate_topologies(3, seed=0) for _, key in G.nodes(data=NODE_UNIT)]
    flipped = [key.isomer["regiochemistry"] == "flipped" for key in keys if key.label == "ttsbi"]

    assert len(flipped) == 600
    assert np.mean(flipped) == pytest.approx(0.3, abs=0.06)  # ~3 sigma


#region Varying junction widths
def test_junction_widths_follow_the_units(alternating_widths) -> None:
    G = alternating_widths.generate_topology(np.random.default_rng(0))
    validate_topology(G, alternating_widths.template)

    assert [key.label for key in _keys(G)] == ["A", "B", "A", "B", "A"]
    assert [len(G.edges[node, node + 1][EDGE_BONDS]) for node in range(4)] == [2, 1, 2, 1]
    assert G.graph[GRAPH_ENDS] == {"start": ((0, 0),), "end": ((4, 1), (4, 2))}


def test_a_chain_of_varying_widths_exports_as_one_molecule(alternating_widths) -> None:
    mol = primitive_to_rdkit(alternating_widths.realize(1, seed=0))
    assert len(Chem.GetMolFrags(mol)) == 1


def test_a_sequence_whose_units_cant_join_raises_at_generation() -> None:
    generator = ChainGenerator(
        {"A": FAN_OUT, "B": FAN_IN}, size=10, sequence=SequenceRandom({"A": 1, "B": 1}), conventions=ENTRY_EXIT,
    )  # N.B.: building it doesn't raise
    with pytest.raises(ConventionError, match=r"label='A'.*to the next unit UnitKey\(label='A'.*\(2 exits, 1 entry\)"):
        generator.generate_topologies(20, seed=0)  # N.B.: some chain puts A next to A


def test_sides_are_distinct_walk_ends(alternating_widths) -> None:
    fan_out, fan_in = (alternating_widths.lexicon.get_key(label) for label in ("A", "B"))
    assert (alternating_widths.entries(fan_out), alternating_widths.exits(fan_out)) == ((0,), (1, 2))
    assert (alternating_widths.entries(fan_in), alternating_widths.exits(fan_in)) == ((0, 2), (1,))


def test_tacticity_draws_on_a_unit_whose_walks_share_an_entry() -> None:
    generator = ChainGenerator(
        {"F": "[*:1]C[C@@H](C(=O)[*:3])C[*:5]", "H": "[*:4]CC(C[*:6])[*:2]"},
        size=6, sequence=SequenceAlternating(["F", "H"]), conventions=ENTRY_EXIT, isomerism=[Atactic()],
    )
    G = generator.generate_topology(np.random.default_rng(1))
    validate_topology(G, generator.template)

    assert all("tacticity" in key.isomer for key in _keys(G) if key.label == "F")


def test_a_branch_unit_builds_but_cant_join_itself() -> None:
    generator = ChainGenerator({"branch": "[*:1]C([*:2])[*:2]"}, size=3)
    with pytest.raises(ConventionError, match=r"\(2 exits, 1 entry\)"):
        generator.generate_topology(np.random.default_rng(0))


#region Construction errors
@pytest.mark.parametrize(("lexicon", "match"), [
    ({"none": "[*:2]CC[*:2]"}, "no walks"),
    ({"sty": STYRENE, "none": "[*:2]CC[*:2]"}, r"\['none'\] have no walks"),
])
def test_units_that_cant_form_a_chain_raise(lexicon, match) -> None:
    with pytest.raises(ConventionError, match=match):
        ChainGenerator(lexicon, size=3)


def test_a_connector_both_entry_and_exit_raises() -> None:
    conventions = ConnectorConventions(traversal_overrides={"x": lambda markers: ((0, 1), (1, 2))})
    with pytest.raises(ConventionError, match=r"Connector\(s\) \[1\].*both a walk entry and a walk exit"):
        ChainGenerator({"x": "[*:1]CC([*:2])C[*:3]"}, size=3, conventions=conventions)


@pytest.mark.parametrize(("kwargs", "error", "match"), [
    ({"lexicon": {}}, ValueError, "at least one repeat unit"),
    ({"lexicon": [STYRENE]}, TypeError, "mapping"),
    ({"size": 2.5}, TypeError, "size must be"),
    ({"sequence": SequenceExplicit(["sty", "mma"])}, ValueError, r"\['mma'\]"),
    ({"sequence": "sty"}, TypeError, "SequenceModel"),
    ({"isomerism": "atactic"}, TypeError, r"got 'atactic' \(str\)"),
    ({"isomerism": 3}, TypeError, r"got 3 \(int\)"),
    ({"isomerism": [Atactic(), "x"]}, TypeError, r"\['x'\] \(str\) aren't models"),
])
def test_bad_arguments_raise(kwargs, error, match) -> None:
    arguments = {"lexicon": {"sty": STYRENE}, "size": 3} | kwargs
    with pytest.raises(error, match=match):
        ChainGenerator(arguments.pop("lexicon"), **arguments)
