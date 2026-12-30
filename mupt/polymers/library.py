"""
A library of common repeat units, cores, branch units and end groups, as SMILES, for demos and quick starts

Every unit is a SMILES string under the default connector conventions (PairedMarkers, OddToEven), so it can go
straight into a generator, e.g. `ChainGenerator({"sty": UNITS["styrene"]}, size=50)`. Units carry no isomerism axes:
apply an isomerism model (e.g. Isotactic) to a chain, or build a UnitEntry with axes yourself.

Markers
-------
    chain unit          [*:1] head -> [*:2] tail; a vinyl unit's head is its CH2, a heteroatom backbone's heteroatom
                        is at its tail (PEG is [*:1]CCO[*:2])
    ladder unit         [*:1] -> [*:2] and [*:3] -> [*:4], two bonds per junction
    graft side          [*:6] on a backbone unit, bonded by a side chain's [*:5] start
    core                [*:2] on every arm, each bonding a chain's or branch unit's [*:1] start
    branch unit (AB2)   one [*:1] entry and two [*:2] exits
    end group           [*:2] caps a chain's start, [*:1] its end, and [*] either

Dictionaries
------------
    VINYL           vinyl and diene repeat units (PE, PS, PMMA, PB, ...)
    RING_OPENING    ring-opening and condensation chain units (PEG, PLA, PCL, nylon-6, PDMS, ...)
    STEP_GROWTH     whole step-growth repeat units (PET, nylon-6,6, ...) and AA/BB units that alternate
    CONJUGATED      conjugated repeat units (phenylene, thiophene, P3HT)
    LADDER          ladder units (PIM-1, whole or as its TTSBI/TFTPN pair)
    CORES           cores for stars and dendrimers
    BRANCH_UNITS    branch units for trees and branched polymers
    GRAFT_UNITS     units for graft polymers
    END_GROUPS      caps for chain ends (H, methyl, initiator fragments, functional groups)
    UNITS           every unit of every category, by label; labels are unique across categories
"""


#region Vinyl and dienes
# Vinyl and diene repeat units: [*:1] on the CH2 head, [*:2] on the substituted tail

VINYL: dict[str, str] = {
    # olefins
    "ethylene": "[*:1]CC[*:2]",  # PE
    "propylene": "[*:1]CC(C)[*:2]",  # PP
    "isobutylene": "[*:1]CC(C)(C)[*:2]",  # PIB
    # styrenics and vinyls
    "styrene": "[*:1]CC(c1ccccc1)[*:2]",  # PS
    "vinylpyridine_4": "[*:1]CC(c1ccncc1)[*:2]",  # P4VP
    "vinyl_chloride": "[*:1]CC(Cl)[*:2]",  # PVC
    "acrylonitrile": "[*:1]CC(C#N)[*:2]",  # PAN
    "vinyl_acetate": "[*:1]CC(OC(C)=O)[*:2]",  # PVAc
    "vinyl_alcohol": "[*:1]CC(O)[*:2]",  # PVA (made from PVAc; the monomer is formal)
    # acrylics
    "methyl_acrylate": "[*:1]CC(C(=O)OC)[*:2]",  # PMA
    "butyl_acrylate": "[*:1]CC(C(=O)OCCCC)[*:2]",  # PnBA
    "acrylic_acid": "[*:1]CC(C(=O)O)[*:2]",  # PAA
    "acrylamide": "[*:1]CC(C(N)=O)[*:2]",  # PAM
    "nipam": "[*:1]CC(C(=O)NC(C)C)[*:2]",  # PNIPAM
    "mma": "[*:1]CC(C)(C(=O)OC)[*:2]",  # PMMA
    "hema": "[*:1]CC(C)(C(=O)OCCO)[*:2]",  # PHEMA
    # fluoropolymers
    "tfe": "[*:1]C(F)(F)C(F)(F)[*:2]",  # PTFE
    "vdf": "[*:1]CC(F)(F)[*:2]",  # PVDF
    # dienes, one unit per isomer
    "butadiene_cis14": r"[*:1]C/C=C\C[*:2]",  # PB, cis-1,4
    "butadiene_trans14": "[*:1]C/C=C/C[*:2]",  # PB, trans-1,4
    "butadiene_12": "[*:1]CC(C=C)[*:2]",  # PB, 1,2 (vinyl)
    "isoprene_cis14": r"[*:1]C/C(C)=C\C[*:2]",  # natural rubber, cis-1,4
}


#region Ring-opening and condensation
# Ring-opening and condensation chain units: [*:1] head -> [*:2] tail, any backbone heteroatom at the tail

RING_OPENING: dict[str, str] = {
    # polyethers
    "ethylene_oxide": "[*:1]CCO[*:2]",  # PEG / PEO
    "propylene_oxide": "[*:1]CC(C)O[*:2]",  # PPO (the polyether)
    "oxymethylene": "[*:1]CO[*:2]",  # POM
    "tetrahydrofuran": "[*:1]CCCCO[*:2]",  # PTHF
    # polyesters
    "lactic_acid": "[*:1]C(C)C(=O)O[*:2]",  # PLA, from lactide (an L/D stereocenter)
    "glycolic_acid": "[*:1]CC(=O)O[*:2]",  # PGA, from glycolide
    "caprolactone": "[*:1]CCCCCC(=O)O[*:2]",  # PCL
    "hydroxybutyrate": "[*:1]C(C)CC(=O)O[*:2]",  # PHB
    # polyamide and polysiloxane
    "caprolactam": "[*:1]CCCCCC(=O)N[*:2]",  # nylon-6
    "dimethylsiloxane": "[*:1][Si](C)(C)O[*:2]",  # PDMS
}


#region Step growth
# Step-growth repeat units: whole repeat units, and AA/BB units that alternate (e.g. under SequenceAlternating)
#
# N.B.: an AA/BB pair builds the same polymer as its whole repeat unit, with each half its own node: PET is
# ethylene_glycol and terephthaloyl alternating, nylon-6,6 is hexamethylenediamine and adipoyl alternating

STEP_GROWTH: dict[str, str] = {
    # whole repeat units
    "pet": "[*:1]OCCOC(=O)c1ccc(cc1)C(=O)[*:2]",  # poly(ethylene terephthalate)
    "nylon66": "[*:1]NCCCCCCNC(=O)CCCCC(=O)[*:2]",  # nylon-6,6
    "bpa_carbonate": "[*:1]Oc1ccc(cc1)C(C)(C)c1ccc(cc1)OC(=O)[*:2]",  # bisphenol-A polycarbonate
    "kevlar": "[*:1]Nc1ccc(cc1)NC(=O)c1ccc(cc1)C(=O)[*:2]",  # poly(p-phenylene terephthalamide)
    "peek": "[*:1]Oc1ccc(cc1)Oc1ccc(cc1)C(=O)c1ccc(cc1)[*:2]",  # poly(ether ether ketone)
    # AA/BB units: PET
    "ethylene_glycol": "[*:1]OCCO[*:2]",
    "terephthaloyl": "[*:1]C(=O)c1ccc(cc1)C(=O)[*:2]",
    # AA/BB units: nylon-6,6
    "hexamethylenediamine": "[*:1]NCCCCCCN[*:2]",
    "adipoyl": "[*:1]C(=O)CCCCC(=O)[*:2]",
}


#region Conjugated
# Conjugated repeat units: [*:1] -> [*:2] through the ring

CONJUGATED: dict[str, str] = {
    "phenylene": "[*:1]c1ccc([*:2])cc1",  # poly(p-phenylene)
    "thiophene": "[*:1]c1ccc([*:2])s1",  # polythiophene
    "hexylthiophene_3": "[*:1]c1sc([*:2])cc1CCCCCC",  # P3HT (head-to-tail as written; regio-isomerism applies)
}


#region Ladders
# Ladder units: two bonds per junction, [*:1] -> [*:2] and [*:3] -> [*:4]
#
# N.B.: pim1 is the whole PIM-1 repeat unit, TTSBI fused to TFTPN by one dibenzodioxane ring; its entries are
# TTSBI's free catechol oxygens and its exits TFTPN's free carbons. ttsbi and tftpn alternating build the same
# polymer, each half its own node

LADDER: dict[str, str] = {
    "pim1": (
        "C12(CC(C)(C)c3cc4c(cc31)Oc5c(C#N)c([*:2])c([*:4])c(C#N)c5O4)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12"
    ),
    "ttsbi": "C12(CC(C)(C)c3cc(O[*:2])c(O[*:4])cc31)CC(C)(C)c1cc(O[*:1])c(O[*:3])cc12",  # spirobisindane tetraol
    "tftpn": "N#Cc1c([*:1])c([*:3])c(C#N)c([*:2])c1[*:4]",  # tetrafluoroterephthalonitrile (as its core)
}


#region Architectures
# Units for architectures: cores (stars and dendrimers), branch units (trees and branched polymers), and graft units
#
# Cores carry [*:2] on every arm, so each bonds a chain's or branch unit's [*:1] start; branch units have one [*:1]
# entry and two [*:2] exits; a graft backbone unit's [*:6] side connector bonds a side chain's [*:5] start

CORES: dict[str, str] = {
    "tmp_core": "CCC(CO[*:2])(CO[*:2])CO[*:2]",  # trimethylolpropane, 3 arms
    "pentaerythritol_core": "C(CO[*:2])(CO[*:2])(CO[*:2])CO[*:2]",  # pentaerythritol, 4 arms
    "eda_core": "[*:2]N([*:2])CCN([*:2])[*:2]",  # ethylenediamine, 4 arms (the PAMAM core)
    "silicon_core": "[Si]([*:2])([*:2])([*:2])[*:2]",  # silicon, 4 arms (SiCl4-coupled stars)
}

BRANCH_UNITS: dict[str, str] = {
    "bis_mpa": "[*:1]C(=O)C(C)(CO[*:2])CO[*:2]",  # 2,2-bis(hydroxymethyl)propionic acid, for dendrimers
    "pamam_branch": "[*:1]CCC(=O)NCCN([*:2])[*:2]",  # PAMAM generation unit, for dendrimers
    "lcb_branch": "[*:1]CC(C[*:2])[*:2]",  # a long-chain branch point (LDPE-style), for branched polymers
}

GRAFT_UNITS: dict[str, str] = {
    "mma_graftable": "[*:1]CC(C)(C(=O)O[*:6])[*:2]",  # methacrylate backbone unit with a side connector (OEGMA-like)
    "peg_side": "[*:5]CCO[*:6]",  # PEG unit for side chains, starting at marker 5
}


#region End groups
# End groups: [*:2] caps a chain's start (its [*:1]), [*:1] caps its end (its [*:2]), and [*] caps either

END_GROUPS: dict[str, str] = {
    # generic caps, either end
    "H": "[*][H]",
    "methyl": "[*]C",
    "hydroxyl": "[*]O",
    "tert_butyl": "[*]C(C)(C)C",
    # initiator fragments, chain starts
    "sec_butyl": "[*:2]C(C)CC",  # anionic polymerization
    "ethyl_isobutyrate": "[*:2]C(C)(C)C(=O)OCC",  # ATRP
    "methoxy": "[*:2]OC",  # mPEG
    # chain ends
    "bromo": "[*:1]Br",  # ATRP
    # functional groups, either end
    "carboxyl": "[*]C(=O)O",
    "amine": "[*]N",
    "azide": "[*]N=[N+]=[N-]",  # click chemistry
}


#region Every unit
UNITS: dict[str, str] = {
    **VINYL,
    **RING_OPENING,
    **STEP_GROWTH,
    **CONJUGATED,
    **LADDER,
    **CORES,
    **BRANCH_UNITS,
    **GRAFT_UNITS,
    **END_GROUPS,
}
