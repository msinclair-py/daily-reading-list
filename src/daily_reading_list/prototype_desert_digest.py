"""THROW-AWAY UI PROTOTYPE — DO NOT SHIP TO PRODUCTION.

Plan: Three variants of the Digest page, switchable via `?variant=A|B|C` (and `?auth=profile|public`),
exploring desert palette/typography, flip-card Briefs, Extended Summary reveal, and Personal vs. Shared Digest layout.

Ticket: Prototype desert palette, flip-card Briefs, and Digest layout (#28)
Map:    Desert flip-card Digest UI, invite-only Profiles, and Feedback-conditioned Personal Digests (#27)

Run locally (writes output/prototype-desert-digest.html and serves http://127.0.0.1:8765):
    uv run python src/daily_reading_list/prototype_desert_digest.py
"""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HTML_OUT = REPO_ROOT / "output" / "prototype-desert-digest.html"

ARCHIVE_DATES = ["2026-12-15", "2026-12-14", "2026-12-13", "2026-12-12"]

PROFILE_INFO = {
    "handle": "msinclair",
    "display_name": "M. Sinclair",
    "topics_file": "profiles/msinclair/topics.json",
    "topics": [
        "Enhanced Sampling & Membrane MD",
        "Allosteric Kinase Drug Design",
        "Conformational Ensembles",
    ],
}

PERSONAL_PAPERS: list[dict[str, Any]] = [
    {
        "paper_id": "pers-01",
        "digest_scope": "personal",
        "title": "Path-Adaptive Metadynamics for Asymmetric Lipid Bilayer Permeation of Macrocyclic Peptides",
        "authors": [
            "Elena V. Rostova",
            "Haruto Sato",
            "Camille Laurent",
            "Devendra Kulkarni",
        ],
        "short_authors": "Elena V. Rostova et al.",
        "published_date": "2026-12-15",
        "source": "J. Chem. Theory Comput.",
        "synthesis_basis": "Full Text",
        "relevance_score": 10,
        "matched_topics": ["Enhanced Sampling & Membrane MD", "Conformational Ensembles"],
        "canonical_url": "https://doi.org/10.1021/acs.jctc.6c01984",
        "open_access_url": "https://chemrxiv.org/engage/chemrxiv/article-details/675f1a92.pdf",
        "has_local_pdf": True,
        "brief": (
            "Selected for your Membrane MD & Conformational Ensembles Topics: introduces a committor-guided "
            "collective variable that captures chameleonic intramolecular hydrogen-bond switching across asymmetric "
            "POPC/POPS/cholesterol leaflets, cutting permeability MAE to 0.41 log units across 28 cyclic peptides."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Macrocyclic peptides cross cell membranes by transiently burying polar backbone amides in low-dielectric "
                "bilayer cores, yet conventional z-distance umbrella sampling misses slow orthogonal ring-puckering modes "
                "and overlooks leaflet asymmetry present in physiological plasma membranes."
            ),
            "methodology_and_approach": (
                "Combines geodesic path-metadynamics with a learned time-lagged graph encoder over intramolecular H-bond "
                "topologies and local lipid-tail order parameters. All-atom CHARMM36m + OPC water trajectories (3.2 us per "
                "compound) are reweighted via inhomogeneous solubility-diffusion integration."
            ),
            "key_findings": (
                "Across 28 benchmark macrocycles (MW 780-1,340 Da), predicted PAMPA and Caco-2 log Pe values reach Pearson "
                "r = 0.87 (MAE 0.41 log units) versus r = 0.54 for 1D z-restraint umbrella sampling, revealing an outer-leaflet "
                "dehydration saddle stabilized by cholesterol hydroxyl exchange."
            ),
            "limitations_and_caveats": (
                "Requires ~95 GPU-hours per macrocycle on A100 hardware, making it suitable for lead-series prioritization "
                "rather than thousand-compound screening. Force-field polarization effects in the hydrocarbon core remain "
                "approximated by fixed point charges."
            ),
            "topic_relevance": (
                "Directly targets Enhanced Sampling & Membrane MD and Conformational Ensembles by coupling slow conformational "
                "ensemble transitions to realistic asymmetric bilayer thermodynamics."
            ),
        },
    },
    {
        "paper_id": "pers-02",
        "digest_scope": "personal",
        "title": "Cryptic Pocket Allostery Across the Human Kinome Mapped by Boltzmann-Weighted Diffusion Ensembles",
        "authors": [
            "Marcus T. Lindqvist",
            "Ananya Subramanian",
            "Julian K. Meyer",
            "Wei-Ting Chen",
            "Rebecca H. Cho",
        ],
        "short_authors": "Marcus T. Lindqvist et al.",
        "published_date": "2026-12-15",
        "source": "bioRxiv",
        "synthesis_basis": "Full Text",
        "relevance_score": 9,
        "matched_topics": ["Allosteric Kinase Drug Design", "Conformational Ensembles"],
        "canonical_url": "https://doi.org/10.1101/2026.12.14.628410",
        "open_access_url": "https://www.biorxiv.org/content/10.1101/2026.12.14.628410v1.full.pdf",
        "has_local_pdf": True,
        "brief": (
            "Selected for Allosteric Kinase Drug Design & Conformational Ensembles: reweights SE(3) structure-diffusion "
            "samples with short adaptive MD bursts across 312 human catalytic domains, uncovering 47 previously unannotated "
            "alphaC-helix/DFG-out cryptic pockets with isoform-selective druggability."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "ATP-competitive kinase inhibitors suffer chronic kinome-wide off-target toxicity, whereas type-III and "
                "myristoyl-like allosteric pockets offer dramatic paralog selectivity but rarely appear in static apo or "
                "ATP-bound crystal structures."
            ),
            "methodology_and_approach": (
                "Generates 250 conformational hypotheses per kinase catalytic domain using a sequence-conditioned SE(3) "
                "score model, clusters pocket volume descriptors along the alphaC-beta4 loop and activation segment, and "
                "launches 40 x 50 ns Markov state model (MSM) seeding runs using OpenMM to estimate equilibrium populations."
            ),
            "key_findings": (
                "Recovers 19 of 21 known type-III/IV allosteric pockets from apo sequences alone and identifies 47 high-confidence "
                "cryptic cavities (deltaG_open < 2.5 kcal/mol). Experimental HDX-MS and TR-FRET displacement on CDK12 and "
                "SIK2 confirm two predicted back-pocket chemotypes with >35-fold paralog selectivity."
            ),
            "limitations_and_caveats": (
                "Catalytic domains were simulated without regulatory SH2/SH3 or transmembrane regions, which can shift "
                "autoinhibited state populations by several kcal/mol in full-length multidomain kinases."
            ),
            "topic_relevance": (
                "Bridges generative Conformational Ensembles with actionable Allosteric Kinase Drug Design by filtering "
                "hallucinated pockets through physical MSM free-energy reweighting."
            ),
        },
    },
    {
        "paper_id": "pers-03",
        "digest_scope": "personal",
        "title": "Equivariant Hydration-Site Scoring for Covalent-Reversible Kinase Warhead Optimization",
        "authors": [
            "Sora Takahashi",
            "Nadia Al-Mansoor",
        ],
        "short_authors": "Sora Takahashi, Nadia Al-Mansoor",
        "published_date": "2026-12-14",
        "source": "J. Med. Chem.",
        "synthesis_basis": "Abstract Only",
        "relevance_score": 9,
        "matched_topics": ["Allosteric Kinase Drug Design"],
        "canonical_url": "https://doi.org/10.1021/acs.jmedchem.6c02711",
        "open_access_url": None,
        "has_local_pdf": False,
        "brief": (
            "Selected for Allosteric Kinase Drug Design: couples Grid Inhomogeneous Solvation Theory (GIST) water "
            "thermodynamics with an E(3)-equivariant reactive pose scorer to tune residence time of cyanoacrylamide "
            "covalent-reversible inhibitors against non-conserved perimeter cysteines."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Covalent-reversible cyanoacrylamides enable tunable target residence times without permanent off-target "
                "adducts, but subtle reorganization of trapped pocket waters around the beta-carbon often destroys non-covalent "
                "pre-complex affinity prior to bond formation."
            ),
            "methodology_and_approach": (
                "Trains an E(3)-equivariant message-passing network on 1,450 GIST hydration maps paired with QM/MM reaction "
                "barrier estimates to jointly predict non-covalent Ki and residence time tau across 14 cysteine-bearing kinases."
            ),
            "key_findings": (
                "Retrospective hold-out kinase series show RMSE of 0.58 kcal/mol on residence-time barrier shifts, and "
                "prospective synthesis of 9 BTK/FGFR4 analogues yielded a 12-fold residence-time extension by displacing a "
                "single high-energy frustrated water adjacent to the hinge-distal cysteine."
            ),
            "limitations_and_caveats": (
                "Synthesized from Abstract Only; full text was not inspected. Exact QM/MM functional choices, dataset "
                "split leakage controls, and protonation-state assumptions for catalytic-cleft histidines require full-paper check."
            ),
            "topic_relevance": (
                "Directly informs warhead and solvent-network optimization within Allosteric Kinase Drug Design."
            ),
        },
    },
]

SHARED_PAPERS: list[dict[str, Any]] = [
    {
        "paper_id": "shr-01",
        "digest_scope": "shared",
        "title": "Fragment-Masked Diffusion for Phenotypic Molecular Optimization",
        "authors": [
            "Kun Li",
            "Zhuohao Lin",
            "Yida Xiong",
            "Hongzhi Zhang",
            "Jiameng Chen",
            "Xiantao Cai",
            "Wenbin Hu",
        ],
        "short_authors": "Kun Li et al.",
        "published_date": "2026-12-15",
        "source": "OpenAlex / TGINA",
        "synthesis_basis": "Full Text",
        "relevance_score": 10,
        "matched_topics": ["Computational Drug Design", "Machine Learning in Biology"],
        "canonical_url": "https://doi.org/10.53941/tgina.2027.100003",
        "open_access_url": "https://media.sciltp.com/articles/2611005578/2611005578.pdf",
        "has_local_pdf": True,
        "brief": (
            "Refines side-chain fragments while holding Murcko core scaffolds fixed under contrastive cell-line IC50 "
            "conditioning, achieving a 95.4% phenotypic optimization success rate across 985 cancer cell lines when "
            "explicit protein targets are unknown."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Structure-based optimization breaks down in phenotypic drug discovery where the causal target is unknown "
                "or polypharmacological. Chemists need scaffold-preserving R-group optimization steered directly by cellular "
                "dose-response profiles."
            ),
            "methodology_and_approach": (
                "Splits molecules into fixed Murcko scaffolds and masked editable fragments, conditioning reverse graph "
                "diffusion on numerical IC50 targets and contrastive cell-line transcriptomic embeddings with scheduled "
                "scaffold guidance and valence-rule bond cleanup."
            ),
            "key_findings": (
                "Evaluated on GDSCv2 (985 cell lines, 190k pairs), FMOP attains 95.4% optimization success and 7.5% mean "
                "IC50 gain, beating 11 baselines including JT-VAE, GeoLDM, and DiGress while preserving realistic QED/LogP."
            ),
            "limitations_and_caveats": (
                "Potency gains are judged by an in-silico drug-response oracle (Pearson r ~ 0.6-0.8) without wet-lab "
                "synthesis, and rule-based post-hoc bond repair indicates residual valence errors in raw diffusion samples."
            ),
            "topic_relevance": (
                "Connects Computational Drug Design and Machine Learning in Biology via transcriptomic-conditioned "
                "scaffold-preserving molecular generation."
            ),
        },
    },
    {
        "paper_id": "shr-02",
        "digest_scope": "shared",
        "title": "MolDuet: Joint Dual-Target Molecular Generation with Pocket-Specific Conformations",
        "authors": ["Zhongyu You", "Rubo Wang", "Xingyu Gao", "Peilin Zhao"],
        "short_authors": "Zhongyu You et al.",
        "published_date": "2026-12-15",
        "source": "bioRxiv",
        "synthesis_basis": "Abstract Only",
        "relevance_score": 9,
        "matched_topics": ["Computational Drug Design", "Biomolecular Structure & Function Prediction"],
        "canonical_url": "https://doi.org/10.64898/2026.12.10.772799",
        "open_access_url": None,
        "has_local_pdf": False,
        "brief": (
            "Exchanges molecular graph context between two pocket-conditioned 3D coordinate decoders so a single chiral "
            "ligand adopts distinct pocket-specific poses, lifting stereochemical agreement from 12% to 62% and valid "
            "dual poses from 7% to 85%."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Polypharmacology in oncology often requires engaging two compensatory targets simultaneously, yet prior "
                "3D generators either force one rigid conformer into both pockets or hallucinate inconsistent stereocenters."
            ),
            "methodology_and_approach": (
                "Introduces a dual-branch SE(3) decoder that shares 2D chemical topology and chirality embeddings at "
                "intermediate layers while allowing independent pocket-conditioned 3D Torsion/Cartesian updates."
            ),
            "key_findings": (
                "Against FuseDiff across dual-target benchmarks, stereochemical consistency jumps from 12% to 62%, "
                "geometrically valid dual poses rise from 7% to 85%, and docking-qualified dual hits roughly double."
            ),
            "limitations_and_caveats": (
                "Synthesized from Abstract Only; full text was not inspected. Receptor flexibility, induced-fit clashes, "
                "and synthetic accessibility scores of the dual-pocket ligands remain unverified."
            ),
            "topic_relevance": (
                "Advances multi-target Computational Drug Design with explicit 3D Biomolecular Structure modeling."
            ),
        },
    },
    {
        "paper_id": "shr-03",
        "digest_scope": "shared",
        "title": "Polarizable Neural Force Fields for Millisecond-Scale Intrinsically Disordered Protein Condensates",
        "authors": ["Henrik Lindholm", "Priya Ramanathan", "Tomasz Kowalski", "Mei-Ling Zhou"],
        "short_authors": "Henrik Lindholm et al.",
        "published_date": "2026-12-15",
        "source": "arXiv (physics.bio-ph)",
        "synthesis_basis": "Full Text",
        "relevance_score": 9,
        "matched_topics": ["Molecular Simulation & Computational Biophysics"],
        "canonical_url": "https://arxiv.org/abs/2612.15410",
        "open_access_url": "https://arxiv.org/pdf/2612.15410",
        "has_local_pdf": True,
        "brief": (
            "Embeds inducible atomic dipoles inside a range-separated residue-level neural potential, reproducing "
            "experimental saturation concentrations and salt-dependent re-entrant phase separation across 19 FUS/TDP-43 "
            "variants at 140x all-atom speed."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Fixed-charge coarse-grained IDP models miss cation-pi screening and dielectric shifts inside dense "
                "biomolecular condensates, while explicit-solvent all-atom simulations cannot reach phase-coexistence "
                "equilibration timescales."
            ),
            "methodology_and_approach": (
                "Trains a two-body/three-body equivariant neural potential augmented with self-consistent point-dipole "
                "response against MB-pol/ωB97M-D3J dimer and trimer side-chain clusters plus implicit Debye-Huckel "
                "electrolyte screening."
            ),
            "key_findings": (
                "Slab coexistence simulations over 19 FUS, hnRNPA1, and TDP-43 low-complexity variants match experimental "
                "c_sat within 0.35 log10 units and capture high-salt re-entrant dissolution missed by HPS-Urry."
            ),
            "limitations_and_caveats": (
                "Secondary-structure beta-sheet maturation (aging into amyloid fibrils) is under-predicted because "
                "backbone hydrogen-bond directionality is smoothed at the two-bead-per-residue resolution."
            ),
            "topic_relevance": (
                "Core Molecular Simulation & Computational Biophysics advance combining physical electrostatics with "
                "learned potentials for macromolecular assemblies."
            ),
        },
    },
    {
        "paper_id": "shr-04",
        "digest_scope": "shared",
        "title": "Structure-Preserving and Controllable Molecular Editing with Reward-Trained Diffusion Bridges",
        "authors": ["Yuanxin Zhuang", "Dazhong Shen", "Yang Ji", "Ying Sun", "Hui Xiong"],
        "short_authors": "Yuanxin Zhuang et al.",
        "published_date": "2026-12-14",
        "source": "arXiv (cs.LG)",
        "synthesis_basis": "Full Text",
        "relevance_score": 9,
        "matched_topics": ["Computational Drug Design"],
        "canonical_url": "https://arxiv.org/abs/2612.16251",
        "open_access_url": "https://arxiv.org/pdf/2612.16251",
        "has_local_pdf": True,
        "brief": (
            "BridgeRL starts discrete diffusion directly from the lead graph and applies advantage-weighted reward "
            "supervision only to edited atoms, reaching 67.1% joint scaffold-and-property success and doubling valid "
            "PLK1 onvansertib analogues."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Medicinal chemists need local edits that improve ADMET and solubility without mutating essential "
                "pharmacophores, whereas standard RL fine-tuning on generative models inadvertently penalizes unedited "
                "scaffold atoms."
            ),
            "methodology_and_approach": (
                "Constructs a discrete source-to-target diffusion bridge with per-atom binary edit indicators and "
                "Preference-Conditioned Weighted Bridge Policy Optimization (PC-WBPO) accepting user-tunable weights "
                "across QED, SA, logP, and Tanimoto similarity."
            ),
            "key_findings": (
                "Attains 67.05% joint success on MolEdit-Instruct (vs 44.67% best baseline), preserves scaffolds in >80% "
                "of edits, and generates lower predicted AMES-mutagenicity analogues for the oncology PLK1 inhibitor onvansertib."
            ),
            "limitations_and_caveats": (
                "2D topological graph bridge omits explicit conformer energetics and axial chirality; reward quality "
                "remains bounded by in-silico ADMET oracle calibration."
            ),
            "topic_relevance": (
                "Directly supports lead optimization and bioisosteric editing in Computational Drug Design."
            ),
        },
    },
    {
        "paper_id": "shr-05",
        "digest_scope": "shared",
        "title": "Lineage-Resolved Spatial Perturbation Foundation Model Reveals Stromal Resistance Niches in Pancreatic Ductal Adenocarcinoma",
        "authors": [
            "Clara M. Morales",
            "David Osei-Bonsu",
            "Hannah K. Stern",
            "Rajeshwar Gopalan",
            "Linnea Bergstrom",
        ],
        "short_authors": "Clara M. Morales et al.",
        "published_date": "2026-12-15",
        "source": "Europe PMC / bioRxiv",
        "synthesis_basis": "Full Text",
        "relevance_score": 9,
        "matched_topics": ["Cancer Biology", "Machine Learning in Biology"],
        "canonical_url": "https://doi.org/10.1101/2026.12.13.628109",
        "open_access_url": "https://europepmc.org/articles/PPR948210?pdf=render",
        "has_local_pdf": True,
        "brief": (
            "Jointly models CRISPR-barcoded clonal lineages and subcellular Xenium spatial transcriptomics across 64 PDAC "
            "resections, pinpointing an IL-11+/LRRC15+ myofibroblast boundary niche that shields KRAS-G12D persister "
            "cells via STAT3-driven macropinocytosis."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "KRAS-G12D inhibitors elicit rapid initial regression in pancreatic ductal adenocarcinoma (PDAC) followed "
                "by non-genetic persister survival driven by spatially localized desmoplastic stroma signals invisible in "
                "dissociated single-cell RNA-seq."
            ),
            "methodology_and_approach": (
                "Pretrains a spatial graph-attention foundation model over 11.4M cells with optimal-transport counterfactual "
                "perturbation heads conditioned on spatial neighborhood radius (15-120 um) and somatic barcode phylogeny."
            ),
            "key_findings": (
                "Identifies a 35-um periductal myofibroblast-persister interface where stromal amphiregulin and IL-11 "
                "reactivate pSTAT3/macropinocytosis within 48h of MRTX1133 exposure; co-blockade of IL-11RA in patient-derived "
                "organoid-fibroblast co-cultures restores 4.3-fold deeper cytotoxicity."
            ),
            "limitations_and_caveats": (
                "Spatial transcriptomic panels cover 480 targeted genes rather than whole-transcriptome; in-vivo orthotopic "
                "murine toxicity of dual KRAS-G12D + IL-11RA blockade remains ongoing."
            ),
            "topic_relevance": (
                "Exemplifies translational Cancer Biology powered by spatial multi-omics Machine Learning in Biology."
            ),
        },
    },
    {
        "paper_id": "shr-06",
        "digest_scope": "shared",
        "title": "Engineering Compactness: Generative AI and Structural Biology in Protein Truncation",
        "authors": [
            "Olesja D. Bogomaz",
            "Denis O. Maksimov",
            "Daniil V. Artamonov",
            "Georgy Derevyanko",
            "Viktor P. Bogdanov",
            "Olga N. Mityaeva",
            "Pavel Volchkov",
        ],
        "short_authors": "Olesja D. Bogomaz et al.",
        "published_date": "2026-12-14",
        "source": "Int. J. Mol. Sci.",
        "synthesis_basis": "Full Text",
        "relevance_score": 9,
        "matched_topics": [
            "Biomolecular Structure & Function Prediction",
            "Machine Learning in Biology",
        ],
        "canonical_url": "https://doi.org/10.3390/ijms272411250",
        "open_access_url": "https://www.mdpi.com/1422-0067/27/24/11250/pdf",
        "has_local_pdf": False,
        "brief": (
            "Synthesizes protein-language-model truncation architectures (RayGun, SCISOR) with AlphaFold DB structural "
            "conservation pipelines to compress oversized therapeutic proteins below the 4.8 kb AAV gene-therapy packaging "
            "ceiling without collapsing active-site geometry."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Adeno-associated virus (AAV) vectors cap payload DNA around 4.8 kb, excluding large disease genes unless "
                "dispensable surface loops and auxiliary domains can be excised while maintaining folding stability and catalysis."
            ),
            "methodology_and_approach": (
                "Compares sequence-generative protein language models and inverse-folding diffusion pipelines against "
                "Interaction-Dynamics-Conservation (IDC) graph pruning and AlphaFold pLDDT/PAE structural filtering."
            ),
            "key_findings": (
                "Chaining pLLM deletion proposals with AlphaFold confidence and normal-mode hinge checks sharply cuts "
                "misfolded designs across Cas9, Factor VIII, and micro-dystrophin case studies, though systematic "
                "standardized wet-lab benchmarks are still missing."
            ),
            "limitations_and_caveats": (
                "Review synthesis notes severe scarcity of multi-family experimental truncation benchmarks and uncharacterized "
                "neo-epitope immunogenicity at engineered deletion junctions."
            ),
            "topic_relevance": (
                "Connects Biomolecular Structure & Function Prediction with generative Machine Learning in Biology for "
                "biologic design."
            ),
        },
    },
    {
        "paper_id": "shr-07",
        "digest_scope": "shared",
        "title": "FragMCTS: Fragment-Constrained LLM Sampling Guided by Pareto MCTS for Multi-Objective Molecule Generation",
        "authors": ["Hao Tuo", "Xuanning Hu", "Xueyan Liu", "Bo Yang"],
        "short_authors": "Hao Tuo et al.",
        "published_date": "2026-12-14",
        "source": "arXiv (cs.AI)",
        "synthesis_basis": "Full Text",
        "relevance_score": 9,
        "matched_topics": ["Computational Drug Design"],
        "canonical_url": "https://arxiv.org/abs/2612.16789",
        "open_access_url": "https://arxiv.org/pdf/2612.16789",
        "has_local_pdf": False,
        "brief": (
            "Steers chemical LLM sampling with a Pareto-UCB Monte Carlo Tree Search that decomposes high-reward samples "
            "back into BRICS motifs on the fly, achieving 94.1% novel-fragment discovery and top Pareto hypervolume on "
            "KRAS mutant-selective and dual-target GSK3b/JNK3 tasks."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Static fragment libraries trap generative drug design inside known chemotypes, whereas unconstrained "
                "chemical LLMs drift off the multi-objective Pareto front balancing potency, selectivity, SA, and ADMET."
            ),
            "methodology_and_approach": (
                "Builds a dynamic search tree of accumulated fragment constraints scored by vector-valued Pareto Upper "
                "Confidence Bounds, feeding BRICS-decomposed motifs from non-dominated LLM generations back into the "
                "candidate fragment vocabulary."
            ),
            "key_findings": (
                "Outperforms 7 baselines on hypervolume and R2-distance across GSK3b-JNK3 and DHODH-RORgt benchmarks, "
                "retaining 84% Pareto-optimal points and discovering mutant-selective KRAS scaffold extensions."
            ),
            "limitations_and_caveats": (
                "Relies entirely on fast docking/QSAR surrogate oracles whose scoring artifacts can be exploited by "
                "deep MCTS rollouts without physics-based free-energy rescoring."
            ),
            "topic_relevance": (
                "Advances multi-objective active exploration in Computational Drug Design."
            ),
        },
    },
    {
        "paper_id": "shr-08",
        "digest_scope": "shared",
        "title": "Zero-Shot Epistasis and Catalytic Turnover Prediction in Metalloenzymes via Geometry-Aware RNA/Protein Co-Folding Embeddings",
        "authors": ["Alistair J. Finch", "Seoyeon Park", "Mateo Alvarez-Ruiz"],
        "short_authors": "Alistair J. Finch et al.",
        "published_date": "2026-12-14",
        "source": "bioRxiv",
        "synthesis_basis": "Full Text",
        "relevance_score": 8,
        "matched_topics": [
            "Biomolecular Structure & Function Prediction",
            "Machine Learning in Biology",
        ],
        "canonical_url": "https://doi.org/10.1101/2026.12.12.627944",
        "open_access_url": "https://www.biorxiv.org/content/10.1101/2026.12.12.627944v1.full.pdf",
        "has_local_pdf": False,
        "brief": (
            "Augments sequence-structure protein representations with explicit first- and second-shell metal coordination "
            "tensors, lifting double-mutant epistasis Spearman rho from 0.39 to 0.64 across 42 Zn/Fe/Cu metalloenzyme "
            "deep mutational scans."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Sequence-only protein language models systematically mispredict variant effects near catalytic metal "
                "cofactors because coordination geometry constraints are invisible in primary sequence tokens."
            ),
            "methodology_and_approach": (
                "Extracts octahedral/tetrahedral ligand-field frame invariants from co-folded holo structures and fuses "
                "them via cross-attention with evolutionary MSA-free sequence representations."
            ),
            "key_findings": (
                "On 42 metalloenzyme DMS datasets (118k variants), epistatic coupling Spearman rho improves by +0.25 "
                "over ESM-2/SaProt baselines, with largest gains on second-shell hydrogen-bond network mutations."
            ),
            "limitations_and_caveats": (
                "Assumes static metal oxidation states and struggles on multinuclear iron-sulfur clusters undergoing "
                "redox-coupled structural rearrangements."
            ),
            "topic_relevance": (
                "Sharpens variant-effect and catalytic-site Biomolecular Structure & Function Prediction."
            ),
        },
    },
    {
        "paper_id": "shr-09",
        "digest_scope": "shared",
        "title": "Generation-Augmented Self-Training Framework for Anti-TNBC Activity Prediction with Imbalanced Data",
        "authors": [
            "Linxi Yuan",
            "Yanling Wu",
            "Fuyang Qin",
            "Menglong Li",
            "Xuemei Pu",
            "Yanzhi Guo",
        ],
        "short_authors": "Linxi Yuan et al.",
        "published_date": "2026-12-13",
        "source": "J. Chem. Inf. Model.",
        "synthesis_basis": "Abstract Only",
        "relevance_score": 8,
        "matched_topics": ["Computational Drug Design", "Cancer Biology"],
        "canonical_url": "https://doi.org/10.1021/acs.jcim.6c03319",
        "open_access_url": None,
        "has_local_pdf": False,
        "brief": (
            "Enriches sparse high-potency triple-negative breast cancer (TNBC) pGI50 tails using disagreement-filtered "
            "REINVENT pseudo-labeled molecules, lifting random-split R2 to 0.82 (external ROC-AUC 0.84) while exposing a "
            "drop to R2 = 0.65 on novel scaffolds."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Potent hits against triple-negative breast cancer sit in an extreme long tail of public bioactivity tables, "
                "causing standard QSAR regressors to regress toward moderate-activity means."
            ),
            "methodology_and_approach": (
                "Iteratively samples candidate molecules with REINVENT, retains only low-disagreement ensemble pseudo-labels "
                "in the high-pGI50 regime, and trains a multimodal fingerprint + descriptor ridge-stacking predictor."
            ),
            "key_findings": (
                "Reaches R2 = 0.82 on random splits and ROC-AUC = 0.84 externally, outperforming label-distribution "
                "smoothing, though scaffold-split R2 drops to 0.65."
            ),
            "limitations_and_caveats": (
                "Synthesized from Abstract Only; full text was not inspected. The 0.82 -> 0.65 scaffold-split gap warns "
                "against extrapolating far outside training chemotypes without wet-lab confirmation."
            ),
            "topic_relevance": (
                "Combines generative data augmentation in Computational Drug Design with anti-TNBC Cancer Biology screening."
            ),
        },
    },
    {
        "paper_id": "shr-10",
        "digest_scope": "shared",
        "title": "Constant-pH Nonequilibrium Alchemy Resolves Proton-Coupled Conformational Gating in SLC Transporters",
        "authors": ["Matteo Bernardi", "Klara Novakova", "Sandeep Verma"],
        "short_authors": "Matteo Bernardi et al.",
        "published_date": "2026-12-14",
        "source": "J. Chem. Phys.",
        "synthesis_basis": "Full Text",
        "relevance_score": 8,
        "matched_topics": ["Molecular Simulation & Computational Biophysics"],
        "canonical_url": "https://doi.org/10.1063/5.0241988",
        "open_access_url": "https://arxiv.org/pdf/2612.14802",
        "has_local_pdf": True,
        "brief": (
            "Couples hybrid nonequilibrium molecular dynamics / Monte Carlo titration switches to outward-to-inward "
            "rocker-switch coordinates in PepT1 and NHE1, pinpointing a 2.8-unit pKa inversion on a buried glutamate "
            "that drives substrate release."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Fixed-protonation MD simulations of secondary active transporters must guess static residue charge states, "
                "breaking the thermodynamic cycle that couples proton gradients to alternating-access conformational work."
            ),
            "methodology_and_approach": (
                "Runs 50-ps nonequilibrium alchemical protonation switches every 200 ps along string-method minimum "
                "free-energy pathways in explicit lipid bilayers with PME charge-neutralizing counter-ions."
            ),
            "key_findings": (
                "Reproduces experimental transport stoichiometry and pH-rate profiles within 0.4 pH units across PepT1 "
                "and NHE1, showing occlusion precedes proton transfer rather than following it."
            ),
            "limitations_and_caveats": (
                "Switching acceptance drops below 12% for tightly coupled di-acid pairs sharing a single bridging water "
                "unless concerted dual-site moves are explicitly configured."
            ),
            "topic_relevance": (
                "Methodological milestone in Molecular Simulation & Computational Biophysics for membrane transport."
            ),
        },
    },
    {
        "paper_id": "shr-11",
        "digest_scope": "shared",
        "title": "Extrachromosomal DNA Hubs Rewire Enhancer-Promoter Co-bursting to Evade BET Bromodomain Inhibition in Glioblastoma",
        "authors": ["Rachel E. Goldstein", "Jun-Ho Kim", "Fatima Zahra Bennis", "Paul S. Mischel"],
        "short_authors": "Rachel E. Goldstein et al.",
        "published_date": "2026-12-13",
        "source": "Europe PMC",
        "synthesis_basis": "Abstract Only",
        "relevance_score": 8,
        "matched_topics": ["Cancer Biology"],
        "canonical_url": "https://doi.org/10.1158/2159-8290.CD-26-1402",
        "open_access_url": None,
        "has_local_pdf": False,
        "brief": (
            "Live-cell dual-locus RNA imaging and Multiome Hi-ChIP show EGFR/MYC ecDNA hubs buffer BRD4 degradation by "
            "recruiting p300/CBP intermolecular trans-enhancer condensates, exposing a synthetic lethality with selective "
            "CBP catalytic inhibition."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Extrachromosomal DNA (ecDNA) amplicons drive rapid oncogene plasticity in glioblastoma, yet BET "
                "bromodomain inhibitors unexpectedly fail to silence ecDNA-clustered oncogenes in clinical models."
            ),
            "methodology_and_approach": (
                "Tracks nascent EGFR and MYC transcriptional bursting via MS2/PP7 live imaging alongside H3K27ac Hi-ChIP "
                "and PROTAC-mediated acute BRD4 vs CBP/p300 degradation in patient-derived neurospheres."
            ),
            "key_findings": (
                "Intermolecular ecDNA clustering sustains transcriptional co-bursting after 90% BRD4 depletion via "
                "CBP-acetylated H2BNTac rescue; catalytic CBP inhibition collapses hub cohesion and regresses intracranial "
                "xenografts."
            ),
            "limitations_and_caveats": (
                "Synthesized from Abstract Only; full text was not inspected. Blood-brain barrier penetration ratios and "
                "thrombocytopenia dose margins of the CBP inhibitor combo require inspection of supplementary tables."
            ),
            "topic_relevance": (
                "High-impact mechanistic therapeutic resistance study in Cancer Biology."
            ),
        },
    },
    {
        "paper_id": "shr-12",
        "digest_scope": "shared",
        "title": "Cryo-EM Density-Guided Flow Matching Resolves Continuous Conformational Heterogeneity of Spliceosomal Complexes",
        "authors": ["Lukas V. Berger", "Yuki Nakamura", "Elena Sorokina"],
        "short_authors": "Lukas V. Berger et al.",
        "published_date": "2026-12-13",
        "source": "arXiv (q-bio.BM)",
        "synthesis_basis": "Full Text",
        "relevance_score": 7,
        "matched_topics": [
            "Biomolecular Structure & Function Prediction",
            "Molecular Simulation & Computational Biophysics",
        ],
        "canonical_url": "https://arxiv.org/abs/2612.13904",
        "open_access_url": "https://arxiv.org/pdf/2612.13904",
        "has_local_pdf": False,
        "brief": (
            "Steers backbone SE(3) flow matching directly with raw 2D cryo-EM particle projection likelihoods and steric "
            "clash priors, reconstructing continuous helicase translocation trajectories without discrete 3D class "
            "averaging artifacts."
        ),
        "extended_summary": {
            "problem_and_motivation": (
                "Flexible macromolecular machines smear cryo-EM density maps across continuous motions; purely voxel-based "
                "neural reconstructions often violate covalent stereochemistry in poorly resolved peripheral domains."
            ),
            "methodology_and_approach": (
                "Combines an explicit-atom SE(3) flow-matching structural prior with CTF-modulated 2D projection likelihood "
                "gradients in Fourier space during inference-time guidance."
            ),
            "key_findings": (
                "Across synthetic B-factor benchmarks and experimental B* spliceosome particles, stereochemical clashscores "
                "drop 4.1-fold compared to CryoDRGN-AI atomic fitting while resolving a continuous 18-angstrom RNA-unwinding "
                "ratchet motion."
            ),
            "limitations_and_caveats": (
                "Inference requires ~6 GPU-hours per 100k particle stack and assumes compositional homogeneity (cannot yet "
                "separate bound vs unbound cofactor stoichiometries without prior particle filtering)."
            ),
            "topic_relevance": (
                "Unites Biomolecular Structure & Function Prediction and Molecular Simulation & Computational Biophysics."
            ),
        },
    },
]


def build_prototype_html() -> str:
    payload = {
        "digestDate": "2026-12-15",
        "generatedAt": "2026-12-15 07:02 UTC",
        "archiveDates": ARCHIVE_DATES,
        "profile": PROFILE_INFO,
        "personalPapers": PERSONAL_PAPERS,
        "sharedPapers": SHARED_PAPERS,
    }
    payload_json = json.dumps(payload, ensure_ascii=False)
    return _HTML_TEMPLATE.replace("__PROTOTYPE_DATA_JSON__", payload_json)


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>[PROTOTYPE] Daily Reading List — Desert Flip-Card Digest Variants</title>
  <style>
    /* =========================================================================
       THROW-AWAY UI PROTOTYPE STYLESHEET
       Three structurally distinct variants:
         A: Sonora Field Grid (3-col tactile flip grid + stacked Personal shelf + slide-over drawer)
         B: Mojave Editorial Ledger (1-col numbered catalog slips + segmented tabs + inline unfold)
         C: Chihuahuan Split Workbench (Walnut left rail + 2-col deck + docked right inspector)
       ========================================================================= */
    *, *::before, *::after { box-sizing: border-box; }
    html { -webkit-text-size-adjust: 100%; }
    body {
      margin: 0;
      min-height: 100vh;
      transition: background-color 180ms ease, color 180ms ease;
    }
    button { font: inherit; }
    [hidden] { display: none !important; }

    /* Shared accessible 3D flip primitives using CSS Grid 1/1 overlap (never clips height!) */
    .flip-scene {
      perspective: 1300px;
    }
    .flip-inner {
      display: grid;
      position: relative;
      width: 100%;
      transform-style: preserve-3d;
      transition: transform 420ms cubic-bezier(0.22, 0.75, 0.25, 1);
    }
    .flip-scene.is-flipped-y .flip-inner {
      transform: rotateY(180deg);
    }
    .flip-scene.is-flipped-x .flip-inner {
      transform: rotateX(180deg);
    }
    .flip-face {
      grid-area: 1 / 1;
      backface-visibility: hidden;
      -webkit-backface-visibility: hidden;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      min-width: 0;
    }
    .flip-face-back-y {
      transform: rotateY(180deg);
    }
    .flip-face-back-x {
      transform: rotateX(180deg);
    }
    .flip-scene:not(.is-flipped-y):not(.is-flipped-x) .flip-face-back {
      pointer-events: none;
      visibility: hidden;
    }
    .flip-scene.is-flipped-y .flip-face-front,
    .flip-scene.is-flipped-x .flip-face-front {
      pointer-events: none;
      visibility: hidden;
    }
    /* Smooth visibility transition so back face stays visible mid-flip */
    .flip-face {
      transition: visibility 0s linear 210ms;
    }
    .flip-scene:not(.is-flipped-y):not(.is-flipped-x) .flip-face-front,
    .flip-scene.is-flipped-y .flip-face-back,
    .flip-scene.is-flipped-x .flip-face-back {
      visibility: visible;
      transition-delay: 0s;
    }
    @media (prefers-reduced-motion: reduce) {
      .flip-inner { transition: none; transform: none !important; }
      .flip-face-back-y, .flip-face-back-x { transform: none; }
      .flip-scene.is-flipped-y .flip-face-front,
      .flip-scene.is-flipped-x .flip-face-front { display: none; }
      .flip-scene:not(.is-flipped-y):not(.is-flipped-x) .flip-face-back { display: none; }
    }

    /* =========================================================================
       VARIANT A — SONORA FIELD GRID & SLIDE-OVER DRAWER
       Palette: Sun-bleached sandstone (#F4EDE1), parchment cards (#FCF9F3),
       adobe flip backs (#F2E2CE), terracotta (#C25E36), desert sage (#466850),
       ironwood brown ink (#2A1E17).
       ========================================================================= */
    body[data-variant="A"] {
      --a-bg: #F4EDE1;
      --a-surface: #FCF9F3;
      --a-surface-back: #F3E4D1;
      --a-personal-band: #EDE3D1;
      --a-border: #D9C9B2;
      --a-border-strong: #BFA88B;
      --a-ink: #2A1E17;
      --a-muted: #6C5849;
      --a-terracotta: #C25E36;
      --a-terracotta-soft: #F6DFD4;
      --a-sage: #3F644A;
      --a-sage-soft: #DFEADF;
      --a-ochre-soft: #F3E4C2;
      --a-ochre-ink: #7A5119;
      background: var(--a-bg);
      color: var(--a-ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    }
    .va-shell {
      max-width: 1260px;
      margin: 0 auto;
      padding: 1.75rem 1.5rem 6.5rem;
    }
    .va-masthead {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 1rem;
      padding-bottom: 1.15rem;
      border-bottom: 2px solid var(--a-border);
      margin-bottom: 1rem;
    }
    .va-brand-eyebrow {
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.12em;
      color: var(--a-terracotta);
      font-weight: 700;
      margin-bottom: 0.25rem;
    }
    .va-brand h1 {
      margin: 0;
      font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
      font-size: 2rem;
      font-weight: 700;
      letter-spacing: -0.01em;
      color: var(--a-ink);
    }
    .va-subtitle {
      margin: 0.2rem 0 0;
      color: var(--a-muted);
      font-size: 0.9rem;
    }
    .va-header-controls {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.65rem;
    }
    .va-archive-pills {
      display: flex;
      align-items: center;
      gap: 0.3rem;
      background: #EAE0CF;
      padding: 0.26rem 0.35rem;
      border-radius: 999px;
      border: 1px solid var(--a-border);
    }
    .va-archive-btn {
      border: none;
      background: transparent;
      color: var(--a-muted);
      font-size: 0.78rem;
      font-weight: 600;
      padding: 0.25rem 0.62rem;
      border-radius: 999px;
      cursor: pointer;
    }
    .va-archive-btn.is-active {
      background: var(--a-surface);
      color: var(--a-ink);
      box-shadow: 0 1px 2px rgba(42, 30, 23, 0.1);
    }
    .va-profile-pill {
      display: inline-flex;
      align-items: center;
      gap: 0.5rem;
      background: var(--a-surface);
      border: 1px solid var(--a-border-strong);
      border-radius: 999px;
      padding: 0.35rem 0.85rem;
      font-size: 0.82rem;
      font-weight: 600;
      color: var(--a-ink);
      cursor: pointer;
    }
    .va-profile-pill.is-authed {
      border-color: var(--a-sage);
      background: var(--a-sage-soft);
      color: var(--a-sage);
    }
    .va-personal-shelf {
      background: linear-gradient(180deg, #EFE5D4 0%, #EADCC6 100%);
      border: 1px solid #CDB89C;
      border-left: 5px solid var(--a-terracotta);
      border-radius: 14px;
      padding: 1.15rem 1.25rem 1.3rem;
      margin: 1.15rem 0 1.75rem;
    }
    .va-section-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.6rem;
      margin-bottom: 0.9rem;
    }
    .va-section-head h2 {
      margin: 0;
      font-family: "Iowan Old Style", "Palatino Linotype", Georgia, serif;
      font-size: 1.25rem;
      display: flex;
      align-items: center;
      gap: 0.55rem;
    }
    .va-count-badge {
      font-family: -apple-system, BlinkMacSystemFont, sans-serif;
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      padding: 0.18rem 0.58rem;
      border-radius: 999px;
      background: var(--a-terracotta);
      color: #FFFDF9;
    }
    .va-count-badge.is-shared {
      background: #5B4636;
    }
    .va-section-note {
      font-size: 0.83rem;
      color: var(--a-muted);
      margin: 0;
    }
    .va-topic-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 0.42rem;
      margin-bottom: 1rem;
    }
    .va-topic-filter {
      border: 1px solid var(--a-border);
      background: var(--a-surface);
      color: var(--a-muted);
      border-radius: 999px;
      padding: 0.28rem 0.78rem;
      font-size: 0.8rem;
      font-weight: 600;
      cursor: pointer;
    }
    .va-topic-filter.is-active {
      background: var(--a-sage);
      border-color: var(--a-sage);
      color: #FFFDF9;
    }
    .va-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 1.05rem;
      align-items: stretch;
    }
    @media (max-width: 1020px) {
      .va-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 660px) {
      .va-grid { grid-template-columns: 1fr; }
    }
    .va-card {
      min-height: 252px;
    }
    .va-card .flip-inner {
      min-height: 252px;
      height: 100%;
    }
    .va-face {
      border-radius: 12px;
      padding: 1.05rem 1.1rem 0.95rem;
      border: 1px solid var(--a-border);
      box-shadow: 0 2px 6px rgba(58, 39, 24, 0.06);
    }
    .va-face-front {
      background: var(--a-surface);
      cursor: pointer;
      transition: border-color 140ms ease, box-shadow 140ms ease, transform 140ms ease;
    }
    .va-face-front:hover {
      border-color: var(--a-terracotta);
      box-shadow: 0 5px 14px rgba(58, 39, 24, 0.1);
    }
    .va-face-front:focus-visible,
    .va-face-back:focus-visible {
      outline: 2px solid var(--a-terracotta);
      outline-offset: 2px;
    }
    .va-face-back {
      background: var(--a-surface-back);
      border-color: #CCA888;
      cursor: pointer;
    }
    .va-card-top {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      align-items: center;
      margin-bottom: 0.65rem;
    }
    .va-topic-pill {
      background: var(--a-sage-soft);
      color: var(--a-sage);
      font-size: 0.72rem;
      font-weight: 700;
      padding: 0.16rem 0.54rem;
      border-radius: 999px;
      line-height: 1.3;
    }
    .va-score-stamp {
      margin-left: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.72rem;
      font-weight: 700;
      color: var(--a-muted);
    }
    .va-title {
      margin: 0 0 0.45rem;
      font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
      font-size: 1.08rem;
      line-height: 1.33;
      color: var(--a-ink);
    }
    .va-authors {
      margin: 0;
      font-size: 0.84rem;
      color: var(--a-muted);
      font-weight: 500;
    }
    .va-source-line {
      margin: 0.2rem 0 0;
      font-size: 0.75rem;
      color: #8A7463;
    }
    .va-card-foot {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.5rem;
      padding-top: 0.75rem;
      margin-top: 0.8rem;
      border-top: 1px dashed #E3D6C3;
    }
    .va-flip-cue {
      margin-left: auto;
      font-size: 0.77rem;
      font-weight: 700;
      color: var(--a-terracotta);
      background: transparent;
      border: none;
      padding: 0.2rem 0;
      cursor: pointer;
    }
    .va-back-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.4rem;
      margin-bottom: 0.5rem;
    }
    .va-back-label {
      font-size: 0.72rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--a-terracotta);
    }
    .va-basis-pill {
      font-size: 0.7rem;
      font-weight: 700;
      padding: 0.12rem 0.48rem;
      border-radius: 999px;
      background: var(--a-ochre-soft);
      color: var(--a-ochre-ink);
    }
    .va-unflip-btn {
      border: 1px solid #C8AE92;
      background: rgba(255, 253, 249, 0.7);
      color: var(--a-ink);
      border-radius: 999px;
      padding: 0.15rem 0.55rem;
      font-size: 0.73rem;
      font-weight: 700;
      cursor: pointer;
    }
    .va-brief-text {
      margin: 0;
      font-size: 0.88rem;
      line-height: 1.5;
      color: #261A13;
    }
    .va-back-actions {
      margin-top: 0.8rem;
      padding-top: 0.65rem;
      border-top: 1px solid rgba(152, 116, 84, 0.25);
      display: flex;
      flex-direction: column;
      gap: 0.48rem;
      cursor: default;
    }
    .va-ext-btn {
      width: 100%;
      border: none;
      background: var(--a-terracotta);
      color: #FFFDF9;
      font-size: 0.81rem;
      font-weight: 700;
      padding: 0.46rem 0.75rem;
      border-radius: 8px;
      cursor: pointer;
      text-align: center;
    }
    .va-ext-btn:hover { background: #A94D29; }
    .va-back-subrow {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.4rem;
      flex-wrap: wrap;
    }
    .va-mini-links {
      display: flex;
      align-items: center;
      gap: 0.35rem;
      flex-wrap: wrap;
    }
    .va-mini-link {
      font-size: 0.73rem;
      font-weight: 700;
      color: var(--a-ink);
      background: rgba(255, 253, 249, 0.78);
      border: 1px solid #CBB296;
      padding: 0.18rem 0.48rem;
      border-radius: 6px;
      text-decoration: none;
      cursor: pointer;
    }
    .va-mini-link:hover { border-color: var(--a-terracotta); color: var(--a-terracotta); }

    /* Shared Feedback buttons */
    .fb-group {
      display: inline-flex;
      align-items: center;
      gap: 0.28rem;
    }
    .fb-btn {
      display: inline-flex;
      align-items: center;
      gap: 0.22rem;
      border: 1px solid #CBB9A3;
      background: rgba(255, 253, 249, 0.85);
      color: #5C4A3C;
      border-radius: 999px;
      padding: 0.18rem 0.5rem;
      font-size: 0.74rem;
      font-weight: 700;
      cursor: pointer;
      transition: all 120ms ease;
    }
    .fb-btn:hover { border-color: #8A6E53; }
    .fb-btn.is-up {
      background: #3F644A;
      border-color: #3F644A;
      color: #FFFDF9;
    }
    .fb-btn.is-down {
      background: #9E4325;
      border-color: #9E4325;
      color: #FFFDF9;
    }

    /* Variant A Slide-over Drawer */
    .va-drawer-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(34, 23, 16, 0.46);
      z-index: 900;
      display: flex;
      justify-content: flex-end;
    }
    .va-drawer {
      width: min(620px, 94vw);
      height: 100%;
      background: #FCF8F0;
      border-left: 2px solid #C8B197;
      box-shadow: -12px 0 36px rgba(34, 23, 16, 0.22);
      overflow-y: auto;
      padding: 1.6rem 1.75rem 5rem;
      color: #2A1E17;
    }
    .va-drawer-top {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 1rem;
      padding-bottom: 1rem;
      border-bottom: 1px solid #DFD0BC;
      margin-bottom: 1.15rem;
    }
    .va-drawer-close {
      border: 1px solid #C7B299;
      background: #F2E8D8;
      color: #2A1E17;
      border-radius: 8px;
      padding: 0.35rem 0.7rem;
      font-weight: 700;
      font-size: 0.82rem;
      cursor: pointer;
      flex-shrink: 0;
    }
    .va-drawer h2 {
      margin: 0.45rem 0 0.4rem;
      font-family: "Iowan Old Style", "Palatino Linotype", Georgia, serif;
      font-size: 1.42rem;
      line-height: 1.3;
    }
    .va-drawer-authors {
      margin: 0;
      font-size: 0.87rem;
      color: #6C5849;
    }
    .va-drawer-brief {
      background: #F2E4D1;
      border-left: 4px solid #C25E36;
      padding: 0.8rem 1rem;
      border-radius: 8px;
      font-size: 0.91rem;
      line-height: 1.52;
      margin-bottom: 1.2rem;
    }
    .va-ext-sec {
      margin-bottom: 1.05rem;
    }
    .va-ext-sec h3 {
      margin: 0 0 0.25rem;
      font-size: 0.77rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #8A4B2D;
    }
    .va-ext-sec p {
      margin: 0;
      font-size: 0.93rem;
      line-height: 1.58;
      color: #2A1E17;
    }
    .va-drawer-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.6rem;
      margin-top: 1.35rem;
      padding-top: 1rem;
      border-top: 1px solid #DFD0BC;
    }
    .va-action-primary, .va-action-secondary {
      text-decoration: none;
      font-size: 0.84rem;
      font-weight: 700;
      padding: 0.5rem 0.95rem;
      border-radius: 8px;
      cursor: pointer;
    }
    .va-action-primary {
      background: #3F644A;
      color: #FFFDF9;
      border: 1px solid #3F644A;
    }
    .va-action-secondary {
      background: #F4EDE1;
      color: #2A1E17;
      border: 1px solid #C6B095;
    }

    /* =========================================================================
       VARIANT B — MOJAVE EDITORIAL LEDGER (NO CARD GRID!)
       1-column numbered wide catalog slips with vertical rotateX rolodex flip,
       dedicated non-flipping right action rail, segmented top Digest tabs, and
       inline below-slip 5-section Extended Summary unfold.
       ========================================================================= */
    body[data-variant="B"] {
      --b-bg: #EAE0CE;
      --b-paper: #FAF6EE;
      --b-paper-back: #EFE2CC;
      --b-rail: #F2EAD9;
      --b-ink: #221813;
      --b-muted: #665344;
      --b-border: #CFC0A8;
      --b-ochre: #C96F28;
      --b-terracotta: #B34B28;
      --b-saguaro: #3B5F46;
      background: var(--b-bg);
      color: var(--b-ink);
      font-family: "Avenir Next", "Segoe UI", -apple-system, system-ui, sans-serif;
    }
    .vb-shell {
      max-width: 920px;
      margin: 0 auto;
      padding: 2rem 1.25rem 6.5rem;
    }
    .vb-header {
      border-top: 4px solid var(--b-ink);
      border-bottom: 1px solid var(--b-ink);
      padding: 0.95rem 0;
      margin-bottom: 1.15rem;
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 1rem;
    }
    .vb-masthead-title {
      margin: 0;
      font-size: 1.65rem;
      font-weight: 800;
      letter-spacing: -0.02em;
    }
    .vb-masthead-meta {
      font-size: 0.82rem;
      color: var(--b-muted);
      margin-top: 0.15rem;
    }
    .vb-top-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 1.15rem;
    }
    .vb-tabs {
      display: inline-flex;
      background: #DDD0BA;
      padding: 0.24rem;
      border-radius: 10px;
      border: 1px solid #C2B197;
    }
    .vb-tab {
      border: none;
      background: transparent;
      color: var(--b-muted);
      font-weight: 700;
      font-size: 0.84rem;
      padding: 0.42rem 0.95rem;
      border-radius: 8px;
      cursor: pointer;
    }
    .vb-tab.is-active {
      background: var(--b-terracotta);
      color: #FFFDF9;
      box-shadow: 0 1px 3px rgba(34, 24, 19, 0.18);
    }
    .vb-topic-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      margin-bottom: 1.1rem;
    }
    .vb-topic-chip {
      border: 1px solid var(--b-border);
      background: var(--b-paper);
      color: var(--b-muted);
      font-size: 0.76rem;
      font-weight: 700;
      padding: 0.22rem 0.65rem;
      border-radius: 5px;
      cursor: pointer;
    }
    .vb-topic-chip.is-active {
      background: var(--b-saguaro);
      border-color: var(--b-saguaro);
      color: #FFFDF9;
    }
    .vb-ledger {
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
    }
    .vb-row {
      background: var(--b-paper);
      border: 1px solid var(--b-border);
      border-radius: 10px;
      overflow: hidden;
      box-shadow: 0 1px 3px rgba(34, 24, 19, 0.05);
    }
    .vb-row[data-scope="personal"] {
      border-left: 6px solid var(--b-ochre);
    }
    .vb-row[data-scope="shared"][data-basis="Full Text"] {
      border-left: 6px solid var(--b-saguaro);
    }
    .vb-row[data-scope="shared"][data-basis="Abstract Only"] {
      border-left: 6px solid #8A6B52;
    }
    .vb-slip-grid {
      display: grid;
      grid-template-columns: 52px minmax(0, 1fr) 178px;
      align-items: stretch;
    }
    @media (max-width: 720px) {
      .vb-slip-grid {
        grid-template-columns: 40px minmax(0, 1fr);
      }
      .vb-rail {
        grid-column: 1 / -1;
        border-left: none !important;
        border-top: 1px solid var(--b-border);
        flex-direction: row !important;
        justify-content: space-between !important;
      }
    }
    .vb-index {
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      background: #EFE6D6;
      border-right: 1px solid var(--b-border);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.82rem;
      font-weight: 700;
      color: var(--b-muted);
      padding: 0.5rem 0.2rem;
    }
    .vb-flip-zone {
      padding: 0;
    }
    .vb-slip-face {
      padding: 0.85rem 1.05rem;
      cursor: pointer;
      min-height: 112px;
    }
    .vb-slip-front {
      background: var(--b-paper);
    }
    .vb-slip-front:hover {
      background: #FFFDF8;
    }
    .vb-slip-back {
      background: var(--b-paper-back);
    }
    .vb-slip-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      align-items: center;
      margin-bottom: 0.35rem;
    }
    .vb-topic-tag {
      font-size: 0.7rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--b-saguaro);
      background: #DFECE0;
      padding: 0.12rem 0.46rem;
      border-radius: 4px;
    }
    .vb-personal-tag {
      font-size: 0.69rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      background: #F6DFC4;
      color: #8C4711;
      padding: 0.12rem 0.46rem;
      border-radius: 4px;
    }
    .vb-title {
      margin: 0 0 0.28rem;
      font-size: 1.04rem;
      font-weight: 700;
      line-height: 1.32;
      color: var(--b-ink);
    }
    .vb-byline {
      margin: 0;
      font-size: 0.82rem;
      color: var(--b-muted);
      display: flex;
      justify-content: space-between;
      gap: 0.5rem;
      flex-wrap: wrap;
    }
    .vb-rolodex-hint {
      font-size: 0.74rem;
      font-weight: 700;
      color: var(--b-terracotta);
    }
    .vb-brief-prose {
      margin: 0.25rem 0 0;
      font-family: Georgia, "Palatino Linotype", serif;
      font-size: 0.92rem;
      line-height: 1.5;
      color: #211712;
    }
    /* Non-flipping dedicated right rail — zero accidental flips! */
    .vb-rail {
      background: var(--b-rail);
      border-left: 1px solid var(--b-border);
      padding: 0.7rem 0.75rem;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 0.45rem;
    }
    .vb-rail-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 0.3rem;
      font-size: 0.72rem;
      font-weight: 700;
      color: var(--b-muted);
    }
    .vb-unfold-btn {
      border: 1px solid #BEA98D;
      background: var(--b-paper);
      color: var(--b-ink);
      border-radius: 6px;
      padding: 0.3rem 0.5rem;
      font-size: 0.74rem;
      font-weight: 700;
      cursor: pointer;
      text-align: center;
    }
    .vb-unfold-btn.is-open {
      background: var(--b-ink);
      color: #FFFDF9;
      border-color: var(--b-ink);
    }
    .vb-rail-links {
      display: flex;
      gap: 0.3rem;
      flex-wrap: wrap;
    }
    .vb-rail-link {
      font-size: 0.7rem;
      font-weight: 700;
      color: var(--b-saguaro);
      text-decoration: none;
      background: rgba(255, 253, 249, 0.75);
      border: 1px solid #C8B79E;
      border-radius: 4px;
      padding: 0.12rem 0.38rem;
      cursor: pointer;
    }
    /* Inline Extended Summary Tray below the slip */
    .vb-inline-ext {
      border-top: 1px solid var(--b-border);
      background: #FFFDF9;
      padding: 1.15rem 1.35rem 1.25rem;
    }
    .vb-ext-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.95rem 1.25rem;
      margin-top: 0.75rem;
    }
    @media (max-width: 680px) {
      .vb-ext-grid { grid-template-columns: 1fr; }
    }
    .vb-ext-item.is-wide {
      grid-column: 1 / -1;
      background: #F4ECE0;
      padding: 0.7rem 0.9rem;
      border-radius: 6px;
    }
    .vb-ext-item h4 {
      margin: 0 0 0.22rem;
      font-size: 0.73rem;
      text-transform: uppercase;
      letter-spacing: 0.07em;
      color: var(--b-terracotta);
    }
    .vb-ext-item p {
      margin: 0;
      font-family: Georgia, serif;
      font-size: 0.89rem;
      line-height: 1.54;
    }

    /* =========================================================================
       VARIANT C — CHIHUAHUAN SPLIT WORKBENCH
       Dark canyon-walnut left sidebar (#281F1A) + Dune main canvas (#F1E9DD)
       + 2-column flip deck (back LOCKS on flip so text is selectable; explicit
       "Front" pill flips back; Feedback only appears AFTER flipping to Brief!)
       + Docked right-hand Extended Summary Inspector Pane.
       ========================================================================= */
    body[data-variant="C"] {
      --c-walnut: #281F1A;
      --c-walnut-mid: #382C25;
      --c-walnut-text: #F3EAD9;
      --c-walnut-muted: #BCA995;
      --c-agave: #7EA882;
      --c-canvas: #F1E9DD;
      --c-card: #FFFDF9;
      --c-card-back: #F6EBDC;
      --c-border: #D5C5B0;
      --c-ink: #251B15;
      --c-muted: #6A5749;
      --c-sienna: #BF5630;
      background: var(--c-canvas);
      color: var(--c-ink);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    }
    .vc-workbench {
      display: grid;
      grid-template-columns: 248px minmax(0, 1fr) 390px;
      min-height: 100vh;
    }
    .vc-workbench.no-inspector {
      grid-template-columns: 248px minmax(0, 1fr);
    }
    @media (max-width: 900px) {
      .vc-workbench, .vc-workbench.no-inspector {
        grid-template-columns: 1fr;
      }
      .vc-sidebar {
        padding: 1rem 1.1rem;
        gap: 0.85rem;
      }
      .vc-deck {
        grid-template-columns: 1fr !important;
      }
      .vc-inspector {
        position: fixed;
        top: 0;
        right: 0;
        bottom: 0;
        width: min(460px, 94vw);
        z-index: 850;
        box-shadow: -10px 0 30px rgba(25, 16, 11, 0.28);
      }
    }
    .fb-readonly-badge {
      display: inline-flex;
      align-items: center;
      gap: 0.2rem;
      font-size: 0.71rem;
      font-weight: 700;
      padding: 0.12rem 0.48rem;
      border-radius: 999px;
    }
    .fb-readonly-badge.is-up {
      background: #DFEADF;
      color: #385B43;
    }
    .fb-readonly-badge.is-down {
      background: #F6DFD4;
      color: #8F3818;
    }
    .vc-sidebar {
      background: var(--c-walnut);
      color: var(--c-walnut-text);
      padding: 1.35rem 1.1rem 6rem;
      display: flex;
      flex-direction: column;
      gap: 1.35rem;
    }
    .vc-logo {
      font-family: Georgia, "Palatino Linotype", serif;
      font-size: 1.2rem;
      font-weight: 700;
      margin: 0;
      color: #FFF9F0;
    }
    .vc-logo-sub {
      font-size: 0.76rem;
      color: var(--c-walnut-muted);
      margin-top: 0.2rem;
    }
    .vc-profile-box {
      background: var(--c-walnut-mid);
      border: 1px solid #4D3D34;
      border-radius: 10px;
      padding: 0.75rem 0.85rem;
    }
    .vc-profile-label {
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--c-agave);
      font-weight: 700;
    }
    .vc-profile-name {
      font-size: 0.92rem;
      font-weight: 700;
      margin: 0.2rem 0 0.45rem;
    }
    .vc-auth-btn {
      width: 100%;
      border: 1px solid #635044;
      background: #201814;
      color: var(--c-walnut-text);
      border-radius: 6px;
      padding: 0.34rem 0.6rem;
      font-size: 0.77rem;
      font-weight: 700;
      cursor: pointer;
    }
    .vc-nav-group h3 {
      margin: 0 0 0.45rem;
      font-size: 0.7rem;
      text-transform: uppercase;
      letter-spacing: 0.09em;
      color: var(--c-walnut-muted);
    }
    .vc-nav-btn {
      display: flex;
      justify-content: space-between;
      align-items: center;
      width: 100%;
      border: none;
      background: transparent;
      color: #E2D4C3;
      font-size: 0.81rem;
      font-weight: 600;
      padding: 0.38rem 0.55rem;
      border-radius: 6px;
      cursor: pointer;
      text-align: left;
      margin-bottom: 0.15rem;
    }
    .vc-nav-btn:hover { background: rgba(255, 255, 255, 0.06); }
    .vc-nav-btn.is-active {
      background: var(--c-sienna);
      color: #FFFDF9;
    }
    .vc-main {
      padding: 1.4rem 1.45rem 6.5rem;
      overflow-y: auto;
    }
    .vc-main-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.6rem;
      margin-bottom: 1.1rem;
      padding-bottom: 0.75rem;
      border-bottom: 1px solid var(--c-border);
    }
    .vc-main-bar h2 {
      margin: 0;
      font-family: Georgia, serif;
      font-size: 1.35rem;
    }
    .vc-hint-note {
      font-size: 0.79rem;
      color: var(--c-muted);
    }
    .vc-deck {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.95rem;
    }
    @media (max-width: 640px) {
      .vc-deck { grid-template-columns: 1fr; }
    }
    .vc-card .flip-face {
      border-radius: 10px;
      border: 1px solid var(--c-border);
      padding: 0.95rem 1.05rem;
      min-height: 224px;
    }
    .vc-card.is-inspected .flip-face {
      border-color: var(--c-sienna);
      box-shadow: 0 0 0 2px rgba(191, 86, 48, 0.25);
    }
    .vc-front {
      background: var(--c-card);
      cursor: pointer;
    }
    .vc-front:hover { border-color: #A68A6D; }
    /* Back also flips back on whole-card click (outside [data-no-flip] controls), with explicit Copy Brief button! */
    .vc-back {
      background: var(--c-card-back);
      cursor: pointer;
    }
    .vc-back:focus-visible, .vc-front:focus-visible {
      outline: 2px solid var(--c-sienna);
      outline-offset: 2px;
    }
    /* In-app reader layout preference switcher (Field Grid <-> Workbench) */
    .layout-pref-switch {
      display: inline-flex;
      align-items: center;
      background: #E8DEC9;
      border: 1px solid #CBB89E;
      border-radius: 999px;
      padding: 0.2rem;
      gap: 0.15rem;
    }
    .layout-pref-btn {
      border: none;
      background: transparent;
      color: #6C5849;
      font-size: 0.76rem;
      font-weight: 700;
      padding: 0.24rem 0.62rem;
      border-radius: 999px;
      cursor: pointer;
    }
    .layout-pref-btn.is-active {
      background: #C25E36;
      color: #FFFDF9;
    }
    .vc-layout-switch {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.25rem;
      background: #1D1612;
      border: 1px solid #4D3D34;
      border-radius: 8px;
      padding: 0.22rem;
    }
    .vc-layout-btn {
      border: none;
      background: transparent;
      color: var(--c-walnut-muted);
      font-size: 0.75rem;
      font-weight: 700;
      padding: 0.32rem 0.4rem;
      border-radius: 6px;
      cursor: pointer;
    }
    .vc-layout-btn.is-active {
      background: var(--c-sienna);
      color: #FFFDF9;
    }
    .vc-ribbon {
      display: inline-block;
      background: #F4D8C7;
      color: #8F3818;
      font-size: 0.68rem;
      font-weight: 800;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      padding: 0.13rem 0.48rem;
      border-radius: 4px;
    }
    .vc-topic {
      display: inline-block;
      background: #E2ECE1;
      color: #385B43;
      font-size: 0.7rem;
      font-weight: 700;
      padding: 0.13rem 0.48rem;
      border-radius: 4px;
    }
    .vc-title {
      margin: 0.5rem 0 0.35rem;
      font-family: Georgia, "Palatino Linotype", serif;
      font-size: 1.03rem;
      line-height: 1.34;
    }
    .vc-inspector {
      background: #FCF9F4;
      border-left: 1px solid var(--c-border);
      padding: 1.35rem 1.35rem 6rem;
      overflow-y: auto;
      height: 100vh;
      position: sticky;
      top: 0;
    }
    .vc-inspector-empty {
      color: var(--c-muted);
      font-size: 0.88rem;
      padding: 2rem 0.5rem;
      text-align: center;
    }

    /* =========================================================================
       FLOATING PROTOTYPE SWITCHER (UI.md Step 4 + SKILL.md Rule 5 State Bar)
       Visually distinct dark slate pill so it is unmistakably NOT part of the design.
       ========================================================================= */
    .proto-bar {
      position: fixed;
      left: 50%;
      bottom: 14px;
      transform: translateX(-50%);
      z-index: 1200;
      display: flex;
      align-items: center;
      gap: 0.55rem;
      background: #14171F;
      color: #F8FAFC;
      border: 1px solid #334155;
      border-radius: 999px;
      padding: 0.42rem 0.75rem;
      box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.76rem;
      max-width: calc(100vw - 20px);
      flex-wrap: wrap;
      justify-content: center;
    }
    .proto-arrow {
      border: 1px solid #475569;
      background: #1E293B;
      color: #F8FAFC;
      width: 28px;
      height: 28px;
      border-radius: 999px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
    }
    .proto-arrow:hover { background: #334155; }
    .proto-variant-label {
      font-weight: 700;
      color: #FDE68A;
      padding: 0 0.3rem;
      white-space: nowrap;
    }
    .proto-sep {
      width: 1px;
      height: 16px;
      background: #334155;
    }
    .proto-auth-toggle {
      border: 1px solid #475569;
      background: #1E293B;
      color: #E2E8F0;
      border-radius: 999px;
      padding: 0.22rem 0.62rem;
      cursor: pointer;
      font-size: 0.73rem;
      font-weight: 700;
    }
    .proto-auth-toggle.is-authed {
      border-color: #34D399;
      color: #A7F3D0;
    }
    .proto-state-readout {
      color: #94A3B8;
      font-size: 0.71rem;
      white-space: nowrap;
    }
    .proto-toast {
      position: fixed;
      bottom: 66px;
      left: 50%;
      transform: translateX(-50%);
      background: #1E293B;
      color: #F8FAFC;
      padding: 0.45rem 0.9rem;
      border-radius: 8px;
      font-size: 0.8rem;
      z-index: 1250;
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.28);
    }
  </style>
</head>
<body data-variant="A">
  <div id="prototype-root"></div>
  <div id="prototype-toast" class="proto-toast" hidden></div>

  <div id="prototype-switcher" class="proto-bar" role="region" aria-label="UI Prototype Variant Switcher">
    <button type="button" class="proto-arrow" id="proto-prev" title="Previous variant (Left Arrow)" aria-label="Previous variant">&larr;</button>
    <span class="proto-variant-label" id="proto-label">A (Sonora Field Grid)</span>
    <button type="button" class="proto-arrow" id="proto-next" title="Next variant (Right Arrow)" aria-label="Next variant">&rarr;</button>
    <span class="proto-sep" aria-hidden="true"></span>
    <button type="button" class="proto-auth-toggle" id="proto-auth" title="Toggle Public vs Authenticated Profile state"></button>
    <span class="proto-sep" aria-hidden="true"></span>
    <span class="proto-state-readout" id="proto-state" aria-live="polite"></span>
  </div>

  <script>
    (function () {
      const DATA = __PROTOTYPE_DATA_JSON__;
      const VARIANTS = [
        { key: "A", name: "Sonora Field Grid & Drawer" },
        { key: "B", name: "Mojave Editorial Ledger" },
        { key: "C", name: "Chihuahuan Split Workbench" }
      ];

      const params = new URLSearchParams(window.location.search);
      if (params.get("prod") === "1") {
        document.getElementById("prototype-switcher").hidden = true;
      }

      const savedLayoutPref = (function () {
        try { return window.localStorage && window.localStorage.getItem("drl_proto_layout"); }
        catch (_e) { return null; }
      })();
      const initialVariant = ["A", "B", "C"].includes((params.get("variant") || "").toUpperCase())
        ? params.get("variant").toUpperCase()
        : (["A", "C"].includes(savedLayoutPref) ? savedLayoutPref : "C");
      const initialAuth = params.get("auth") === "public" ? "public" : "profile";

      const state = {
        variant: initialVariant,
        profileDefaultLayout: "C", // Stored on Profile ("C" Workbench default; Profile can set "A" Field Grid)
        auth: initialAuth, // "profile" | "public"
        activeDate: DATA.digestDate,
        topicFilter: "",
        variantBTab: "personal", // "personal" | "shared" | "all"
        variantCScope: "all", // "all" | "personal" | "shared"
        flippedIds: new Set(),
        copiedPaperId: null,
        extendedPaperId: null, // Drawer in A, inline row in B, docked inspector in C
        feedback: {
          "pers-01": "up"
        }
      };

      const allPapersMap = new Map();
      DATA.personalPapers.forEach(function (p) { allPapersMap.set(p.paper_id, p); });
      DATA.sharedPapers.forEach(function (p) { allPapersMap.set(p.paper_id, p); });

      function esc(str) {
        return String(str == null ? "" : str)
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;")
          .replace(/'/g, "&#39;");
      }

      function syncUrl() {
        const next = new URLSearchParams(window.location.search);
        next.set("variant", state.variant);
        next.set("auth", state.auth);
        const newRelative = window.location.pathname + "?" + next.toString();
        try {
          window.history.replaceState(null, "", newRelative);
        } catch (_err) {
          // Ignore file:// security quirks on strict browsers
        }
      }

      let toastTimer = null;
      function showToast(message) {
        const el = document.getElementById("prototype-toast");
        el.textContent = message;
        el.hidden = false;
        if (toastTimer) clearTimeout(toastTimer);
        toastTimer = setTimeout(function () { el.hidden = true; }, 2400);
      }

      function toggleFlip(paperId) {
        if (state.flippedIds.has(paperId)) {
          state.flippedIds.delete(paperId);
        } else {
          state.flippedIds.add(paperId);
        }
        render();
      }

      function setFeedback(paperId, vote) {
        if (state.feedback[paperId] === vote) {
          delete state.feedback[paperId];
        } else {
          state.feedback[paperId] = vote;
        }
        render();
      }

      function setVariant(nextKey, persistLayoutPref) {
        state.variant = nextKey;
        if (persistLayoutPref && (nextKey === "A" || nextKey === "C")) {
          try {
            if (window.localStorage) window.localStorage.setItem("drl_proto_layout", nextKey);
          } catch (_e) {}
        }
        if (state.variant === "C" && !state.extendedPaperId) {
          state.extendedPaperId = state.auth === "profile" ? "pers-01" : "shr-01";
        } else if (state.variant === "A" && !persistLayoutPref) {
          // Keep drawer closed on initial switch unless explicitly opened
          state.extendedPaperId = null;
        }
        syncUrl();
        render();
      }

      let copyResetTimer = null;
      function copyBriefText(paperId) {
        const paper = allPapersMap.get(paperId);
        if (!paper) return;
        const text = paper.title + " (" + paper.short_authors + ")\n" + paper.brief;
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).catch(function () {});
        } else {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          try { document.execCommand("copy"); } catch (_e) {}
          document.body.removeChild(ta);
        }
        state.copiedPaperId = paperId;
        if (copyResetTimer) clearTimeout(copyResetTimer);
        copyResetTimer = setTimeout(function () {
          state.copiedPaperId = null;
          render();
        }, 1800);
        showToast("Copied Brief text to clipboard");
        render();
      }

      function cycleVariant(delta) {
        const idx = VARIANTS.findIndex(function (v) { return v.key === state.variant; });
        const nextIdx = (idx + delta + VARIANTS.length) % VARIANTS.length;
        setVariant(VARIANTS[nextIdx].key);
      }

      function toggleAuth() {
        state.auth = state.auth === "profile" ? "public" : "profile";
        if (state.auth === "public") {
          if (state.extendedPaperId && state.extendedPaperId.indexOf("pers-") === 0) {
            state.extendedPaperId = state.variant === "C" ? "shr-01" : null;
          }
        }
        state.topicFilter = "";
        syncUrl();
        render();
      }

      function collectTopics(papers) {
        const counts = new Map();
        papers.forEach(function (p) {
          p.matched_topics.forEach(function (t) {
            counts.set(t, (counts.get(t) || 0) + 1);
          });
        });
        return Array.from(counts.entries());
      }

      function filterByTopic(papers) {
        if (!state.topicFilter) return papers;
        return papers.filter(function (p) {
          return p.matched_topics.indexOf(state.topicFilter) !== -1;
        });
      }

      function renderReadOnlyFeedbackBadge(paperId) {
        if (state.auth !== "profile") return "";
        const current = state.feedback[paperId] || "";
        if (current === "up") return '<span class="fb-readonly-badge is-up">&#9650; Rated Helpful</span>';
        if (current === "down") return '<span class="fb-readonly-badge is-down">&#9660; Rated Less</span>';
        return "";
      }

      function renderFeedbackControls(paperId) {
        if (state.auth !== "profile") return "";
        const current = state.feedback[paperId] || "";
        return (
          '<div class="fb-group" data-no-flip="1">' +
            '<button type="button" class="fb-btn ' + (current === "up" ? "is-up" : "") + '" ' +
              'data-action="feedback" data-paper-id="' + esc(paperId) + '" data-vote="up" ' +
              'aria-pressed="' + (current === "up" ? "true" : "false") + '" ' +
              'title="Thumbs-up Feedback (more like this in Personal Digest)">&#9650; Helpful</button>' +
            '<button type="button" class="fb-btn ' + (current === "down" ? "is-down" : "") + '" ' +
              'data-action="feedback" data-paper-id="' + esc(paperId) + '" data-vote="down" ' +
              'aria-pressed="' + (current === "down" ? "true" : "false") + '" ' +
              'title="Thumbs-down Feedback (less like this in Personal Digest)">&#9660; Less</button>' +
          '</div>'
        );
      }

      /* =====================================================================
         VARIANT A: SONORA FIELD GRID & SLIDE-OVER DRAWER
         ===================================================================== */
      function renderVariantACard(paper) {
        const isFlipped = state.flippedIds.has(paper.paper_id);
        const topicsHtml = paper.matched_topics.map(function (t) {
          return '<span class="va-topic-pill">' + esc(t) + '</span>';
        }).join("");
        const oaLink = paper.open_access_url
          ? '<a class="va-mini-link" data-no-flip="1" href="' + esc(paper.open_access_url) + '" target="_blank" rel="noopener noreferrer">OA PDF &#8599;</a>'
          : "";
        const localLink = paper.has_local_pdf
          ? '<button type="button" class="va-mini-link" data-no-flip="1" data-action="local-pdf" data-paper-id="' + esc(paper.paper_id) + '">Cached PDF</button>'
          : "";

        return (
          '<article class="va-card flip-scene ' + (isFlipped ? "is-flipped-y" : "") + '">' +
            '<div class="flip-inner">' +
              '<div class="va-face va-face-front flip-face flip-face-front" ' +
                   'role="button" tabindex="' + (isFlipped ? "-1" : "0") + '" ' +
                   'aria-label="Flip Paper card for Brief: ' + esc(paper.title) + '" ' +
                   'data-action="flip" data-paper-id="' + esc(paper.paper_id) + '">' +
                '<div>' +
                  '<div class="va-card-top">' +
                    topicsHtml +
                    '<span class="va-score-stamp">' + paper.relevance_score + '/10</span>' +
                  '</div>' +
                  '<h3 class="va-title">' + esc(paper.title) + '</h3>' +
                  '<p class="va-authors">' + esc(paper.short_authors) + '</p>' +
                  '<p class="va-source-line">' + esc(paper.source) + ' &middot; ' + esc(paper.synthesis_basis) + '</p>' +
                '</div>' +
                '<div class="va-card-foot">' +
                  renderReadOnlyFeedbackBadge(paper.paper_id) +
                  '<span class="va-flip-cue" aria-hidden="true">Flip for Brief &#8635;</span>' +
                '</div>' +
              '</div>' +
              '<div class="va-face va-face-back flip-face flip-face-back flip-face-back-y" ' +
                   'role="button" tabindex="' + (isFlipped ? "0" : "-1") + '" ' +
                   'aria-label="Flip back to Paper title: ' + esc(paper.title) + '" ' +
                   'data-action="flip" data-paper-id="' + esc(paper.paper_id) + '">' +
                '<div>' +
                  '<div class="va-back-header">' +
                    '<span class="va-back-label">Selection Brief</span>' +
                    '<span class="va-basis-pill">' + esc(paper.synthesis_basis) + '</span>' +
                    '<div style="display:inline-flex;gap:0.3rem;margin-left:auto;" data-no-flip="1">' +
                      '<button type="button" class="va-unflip-btn" data-action="copy-brief" data-paper-id="' + esc(paper.paper_id) + '">' +
                        (state.copiedPaperId === paper.paper_id ? "&#10003; Copied" : "Copy Brief") +
                      '</button>' +
                      '<button type="button" class="va-unflip-btn" data-action="flip" data-paper-id="' + esc(paper.paper_id) + '">&#8634; Front</button>' +
                    '</div>' +
                  '</div>' +
                  '<p class="va-brief-text">' + esc(paper.brief) + '</p>' +
                '</div>' +
                '<div class="va-back-actions" data-no-flip="1">' +
                  '<button type="button" class="va-ext-btn" data-action="open-ext" data-paper-id="' + esc(paper.paper_id) + '">Read Extended Summary &rarr;</button>' +
                  '<div class="va-back-subrow">' +
                    '<div class="va-mini-links">' +
                      '<a class="va-mini-link" href="' + esc(paper.canonical_url) + '" target="_blank" rel="noopener noreferrer">Source &#8599;</a>' +
                      oaLink + localLink +
                    '</div>' +
                    renderFeedbackControls(paper.paper_id) +
                  '</div>' +
                '</div>' +
              '</div>' +
            '</div>' +
          '</article>'
        );
      }

      function renderVariantADrawer() {
        if (!state.extendedPaperId) return "";
        const paper = allPapersMap.get(state.extendedPaperId);
        if (!paper) return "";
        const ext = paper.extended_summary;
        const topics = paper.matched_topics.map(function (t) {
          return '<span class="va-topic-pill">' + esc(t) + '</span>';
        }).join(" ");
        return (
          '<div class="va-drawer-backdrop" data-action="backdrop-close">' +
            '<aside class="va-drawer" role="dialog" aria-modal="true" aria-label="Extended Summary">' +
              '<div class="va-drawer-top">' +
                '<div>' +
                  '<div>' + topics + ' <span class="va-basis-pill">' + esc(paper.synthesis_basis) + ' &middot; Triage ' + paper.relevance_score + '/10</span></div>' +
                  '<h2>' + esc(paper.title) + '</h2>' +
                  '<p class="va-drawer-authors"><strong>Authors:</strong> ' + esc(paper.authors.join(", ")) + ' &middot; ' + esc(paper.source) + '</p>' +
                '</div>' +
                '<button type="button" class="va-drawer-close" data-action="close-ext">Close &times;</button>' +
              '</div>' +
              '<div class="va-drawer-brief"><strong>Brief:</strong> ' + esc(paper.brief) + '</div>' +
              '<section class="va-ext-sec"><h3>1. Problem &amp; Motivation</h3><p>' + esc(ext.problem_and_motivation) + '</p></section>' +
              '<section class="va-ext-sec"><h3>2. Methodology &amp; Approach</h3><p>' + esc(ext.methodology_and_approach) + '</p></section>' +
              '<section class="va-ext-sec"><h3>3. Key Findings</h3><p>' + esc(ext.key_findings) + '</p></section>' +
              '<section class="va-ext-sec"><h3>4. Limitations &amp; Caveats</h3><p>' + esc(ext.limitations_and_caveats) + '</p></section>' +
              '<section class="va-ext-sec"><h3>5. Relevance to ' + esc(paper.matched_topics.join(", ")) + '</h3><p>' + esc(ext.topic_relevance) + '</p></section>' +
              '<div class="va-drawer-actions">' +
                '<a class="va-action-primary" href="' + esc(paper.canonical_url) + '" target="_blank" rel="noopener noreferrer">Visit Canonical Source &#8599;</a>' +
                (paper.open_access_url ? '<a class="va-action-secondary" href="' + esc(paper.open_access_url) + '" target="_blank" rel="noopener noreferrer">Open Access PDF &#8599;</a>' : '') +
                (paper.has_local_pdf ? '<button type="button" class="va-action-secondary" data-action="local-pdf" data-paper-id="' + esc(paper.paper_id) + '">Open Cached Local PDF</button>' : '') +
                renderFeedbackControls(paper.paper_id) +
              '</div>' +
            '</aside>' +
          '</div>'
        );
      }

      function renderVariantA() {
        const archiveHtml = DATA.archiveDates.map(function (d) {
          return '<button type="button" class="va-archive-btn ' + (state.activeDate === d ? "is-active" : "") + '" data-action="date" data-date="' + esc(d) + '">' + esc(d) + '</button>';
        }).join("");

        const personalSection = state.auth === "profile" ? (
          '<section class="va-personal-shelf" aria-label="Personal Digest">' +
            '<div class="va-section-head">' +
              '<h2>Personal Digest <span class="va-count-badge">3 Papers &middot; ' + esc(DATA.profile.handle) + '</span></h2>' +
              '<p class="va-section-note">Curated from <code>' + esc(DATA.profile.topics_file) + '</code> &amp; conditioned on your prior Feedback</p>' +
            '</div>' +
            '<div class="va-grid">' + DATA.personalPapers.map(renderVariantACard).join("") + '</div>' +
          '</section>'
        ) : "";

        const topicEntries = collectTopics(DATA.sharedPapers);
        const filteredShared = filterByTopic(DATA.sharedPapers);
        const topicButtons = [
          '<button type="button" class="va-topic-filter ' + (!state.topicFilter ? "is-active" : "") + '" data-action="topic" data-topic="">All Shared Topics (' + DATA.sharedPapers.length + ')</button>'
        ].concat(topicEntries.map(function (pair) {
          return '<button type="button" class="va-topic-filter ' + (state.topicFilter === pair[0] ? "is-active" : "") + '" data-action="topic" data-topic="' + esc(pair[0]) + '">' + esc(pair[0]) + ' (' + pair[1] + ')</button>';
        })).join("");

        return (
          '<div class="va-shell">' +
            '<header class="va-masthead">' +
              '<div class="va-brand">' +
                '<div class="va-brand-eyebrow">Sonora Edition &middot; Daily Literature Digest</div>' +
                '<h1>Daily Reading List</h1>' +
                '<p class="va-subtitle">Edition ' + esc(state.activeDate) + ' &middot; Click any Paper card to flip for its selection Brief</p>' +
              '</div>' +
              '<div class="va-header-controls">' +
                '<div class="layout-pref-switch" role="group" aria-label="Layout Preference">' +
                  '<button type="button" class="layout-pref-btn" data-action="set-layout" data-layout="C" title="Switch to Split Workbench layout">Workbench</button>' +
                  '<button type="button" class="layout-pref-btn is-active" data-action="set-layout" data-layout="A" title="Field Grid layout">Field Grid</button>' +
                '</div>' +
                (state.auth === "profile" ? (
                  '<button type="button" class="va-unflip-btn" data-action="save-profile-layout" data-layout="A">' +
                    (state.profileDefaultLayout === "A" ? "&#10003; Profile Default" : "Set as Profile Default") +
                  '</button>'
                ) : '') +
                '<nav class="va-archive-pills" aria-label="Digest Archive">' + archiveHtml + '</nav>' +
                '<button type="button" class="va-profile-pill ' + (state.auth === "profile" ? "is-authed" : "") + '" data-action="toggle-auth">' +
                  (state.auth === "profile" ? '&#9679; Profile: ' + esc(DATA.profile.handle) + ' (Topics &middot; Sign Out)' : 'Profile Sign In &rarr;') +
                '</button>' +
              '</div>' +
            '</header>' +
            personalSection +
            '<section aria-label="Shared Digest">' +
              '<div class="va-section-head">' +
                '<h2>Shared Digest <span class="va-count-badge is-shared">' + filteredShared.length + ' Papers</span></h2>' +
                '<p class="va-section-note">Public daily edition curated from global <code>topics.json</code></p>' +
              '</div>' +
              '<div class="va-topic-bar">' + topicButtons + '</div>' +
              '<div class="va-grid">' + filteredShared.map(renderVariantACard).join("") + '</div>' +
            '</section>' +
          '</div>' +
          renderVariantADrawer()
        );
      }

      /* =====================================================================
         VARIANT B: MOJAVE EDITORIAL LEDGER (TABBED + HORIZONTAL SLIPS + INLINE UNFOLD)
         ===================================================================== */
      function renderVariantB() {
        let activeTab = state.variantBTab;
        if (state.auth === "public") activeTab = "shared";

        let basePapers = DATA.sharedPapers;
        if (state.auth === "profile") {
          if (activeTab === "personal") basePapers = DATA.personalPapers;
          else if (activeTab === "all") basePapers = DATA.personalPapers.concat(DATA.sharedPapers);
          else basePapers = DATA.sharedPapers;
        }
        const topicEntries = collectTopics(basePapers);
        const visiblePapers = filterByTopic(basePapers);

        const tabsHtml = state.auth === "profile" ? (
          '<div class="vb-tabs" role="tablist" aria-label="Digest Scope">' +
            '<button type="button" class="vb-tab ' + (activeTab === "personal" ? "is-active" : "") + '" data-action="vb-tab" data-tab="personal">Personal Digest (3)</button>' +
            '<button type="button" class="vb-tab ' + (activeTab === "shared" ? "is-active" : "") + '" data-action="vb-tab" data-tab="shared">Shared Digest (12)</button>' +
            '<button type="button" class="vb-tab ' + (activeTab === "all" ? "is-active" : "") + '" data-action="vb-tab" data-tab="all">Combined Ledger (15)</button>' +
          '</div>'
        ) : (
          '<div style="font-size:0.84rem;font-weight:700;color:var(--b-muted);">Public Shared Digest &middot; 12 Papers</div>'
        );

        const topicHtml = [
          '<button type="button" class="vb-topic-chip ' + (!state.topicFilter ? "is-active" : "") + '" data-action="topic" data-topic="">All Topics (' + basePapers.length + ')</button>'
        ].concat(topicEntries.map(function (pair) {
          return '<button type="button" class="vb-topic-chip ' + (state.topicFilter === pair[0] ? "is-active" : "") + '" data-action="topic" data-topic="' + esc(pair[0]) + '">' + esc(pair[0]) + ' (' + pair[1] + ')</button>';
        })).join("");

        const rowsHtml = visiblePapers.map(function (paper, idx) {
          const isFlipped = state.flippedIds.has(paper.paper_id);
          const isExpanded = state.extendedPaperId === paper.paper_id;
          const num = String(idx + 1).padStart(2, "0");
          const ext = paper.extended_summary;
          const scopeBadge = paper.digest_scope === "personal"
            ? '<span class="vb-personal-tag">Personal Digest</span>'
            : "";
          const topicTags = paper.matched_topics.map(function (t) {
            return '<span class="vb-topic-tag">' + esc(t) + '</span>';
          }).join("");

          const inlineExtHtml = isExpanded ? (
            '<div class="vb-inline-ext">' +
              '<div style="font-size:0.82rem;color:var(--b-muted);"><strong>Full Authors:</strong> ' + esc(paper.authors.join(", ")) + ' &middot; <strong>Basis:</strong> ' + esc(paper.synthesis_basis) + '</div>' +
              '<div class="vb-ext-grid">' +
                '<div class="vb-ext-item"><h4>Problem &amp; Motivation</h4><p>' + esc(ext.problem_and_motivation) + '</p></div>' +
                '<div class="vb-ext-item"><h4>Methodology &amp; Approach</h4><p>' + esc(ext.methodology_and_approach) + '</p></div>' +
                '<div class="vb-ext-item"><h4>Key Findings</h4><p>' + esc(ext.key_findings) + '</p></div>' +
                '<div class="vb-ext-item"><h4>Limitations &amp; Caveats</h4><p>' + esc(ext.limitations_and_caveats) + '</p></div>' +
                '<div class="vb-ext-item is-wide"><h4>Relevance to ' + esc(paper.matched_topics.join(", ")) + '</h4><p>' + esc(ext.topic_relevance) + '</p></div>' +
              '</div>' +
            '</div>'
          ) : "";

          return (
            '<article class="vb-row" data-scope="' + esc(paper.digest_scope) + '" data-basis="' + esc(paper.synthesis_basis) + '">' +
              '<div class="vb-slip-grid">' +
                '<div class="vb-index">' + num + '</div>' +
                '<div class="vb-flip-zone flip-scene ' + (isFlipped ? "is-flipped-x" : "") + '">' +
                  '<div class="flip-inner">' +
                    '<div class="vb-slip-face vb-slip-front flip-face flip-face-front" ' +
                         'role="button" tabindex="' + (isFlipped ? "-1" : "0") + '" ' +
                         'data-action="flip" data-paper-id="' + esc(paper.paper_id) + '">' +
                      '<div class="vb-slip-meta">' + scopeBadge + topicTags + '</div>' +
                      '<h3 class="vb-title">' + esc(paper.title) + '</h3>' +
                      '<p class="vb-byline">' +
                        '<span>' + esc(paper.short_authors) + ' &middot; <em>' + esc(paper.source) + '</em></span>' +
                        '<span class="vb-rolodex-hint">Flip slip for Brief &#8597;</span>' +
                      '</p>' +
                    '</div>' +
                    '<div class="vb-slip-face vb-slip-back flip-face flip-face-back flip-face-back-x" ' +
                         'role="button" tabindex="' + (isFlipped ? "0" : "-1") + '" ' +
                         'data-action="flip" data-paper-id="' + esc(paper.paper_id) + '">' +
                      '<div class="vb-slip-meta">' +
                        '<span class="vb-personal-tag">Selection Brief</span>' +
                        '<span style="font-size:0.74rem;color:var(--b-muted);font-weight:700;">' + esc(paper.title) + '</span>' +
                        '<span class="vb-rolodex-hint" style="margin-left:auto;">&#8597; Flip to title</span>' +
                      '</div>' +
                      '<p class="vb-brief-prose">' + esc(paper.brief) + '</p>' +
                    '</div>' +
                  '</div>' +
                '</div>' +
                '<div class="vb-rail">' +
                  '<div class="vb-rail-top">' +
                    '<span>Triage ' + paper.relevance_score + '/10</span>' +
                    '<span>' + (paper.synthesis_basis === "Full Text" ? "Full" : "Abstr.") + '</span>' +
                  '</div>' +
                  '<button type="button" class="vb-unfold-btn ' + (isExpanded ? "is-open" : "") + '" ' +
                          'data-action="toggle-inline-ext" data-paper-id="' + esc(paper.paper_id) + '">' +
                    (isExpanded ? "&#9652; Hide Extended" : "&#9662; Extended Summary") +
                  '</button>' +
                  '<div class="vb-rail-links">' +
                    '<a class="vb-rail-link" href="' + esc(paper.canonical_url) + '" target="_blank" rel="noopener noreferrer">Source &#8599;</a>' +
                    (paper.open_access_url ? '<a class="vb-rail-link" href="' + esc(paper.open_access_url) + '" target="_blank" rel="noopener noreferrer">OA &#8599;</a>' : '') +
                    (paper.has_local_pdf ? '<button type="button" class="vb-rail-link" data-action="local-pdf" data-paper-id="' + esc(paper.paper_id) + '">PDF</button>' : '') +
                  '</div>' +
                  renderFeedbackControls(paper.paper_id) +
                '</div>' +
              '</div>' +
              inlineExtHtml +
            '</article>'
          );
        }).join("");

        return (
          '<div class="vb-shell">' +
            '<header class="vb-header">' +
              '<div>' +
                '<h1 class="vb-masthead-title">DAILY READING LIST &mdash; MOJAVE LEDGER</h1>' +
                '<div class="vb-masthead-meta">Edition ' + esc(state.activeDate) + ' &middot; Horizontal catalog slips with separated right-hand action rail</div>' +
              '</div>' +
              '<button type="button" class="va-profile-pill ' + (state.auth === "profile" ? "is-authed" : "") + '" data-action="toggle-auth">' +
                (state.auth === "profile" ? 'Profile: ' + esc(DATA.profile.handle) + ' &middot; Sign Out' : 'Profile Sign In') +
              '</button>' +
            '</header>' +
            '<div class="vb-top-bar">' +
              tabsHtml +
              '<div style="font-size:0.8rem;color:var(--b-muted);">Archive: ' +
                DATA.archiveDates.map(function (d) {
                  return '<button type="button" style="border:none;background:none;cursor:pointer;font-weight:' + (state.activeDate === d ? "800;text-decoration:underline" : "500") + ';color:inherit;" data-action="date" data-date="' + esc(d) + '">' + esc(d.slice(5)) + '</button>';
                }).join(" / ") +
              '</div>' +
            '</div>' +
            '<div class="vb-topic-strip">' + topicHtml + '</div>' +
            '<div class="vb-ledger">' + rowsHtml + '</div>' +
          '</div>'
        );
      }

      /* =====================================================================
         VARIANT C: CHIHUAHUAN SPLIT WORKBENCH
         ===================================================================== */
      function renderVariantC() {
        let stream = DATA.sharedPapers;
        if (state.auth === "profile") {
          if (state.variantCScope === "personal") stream = DATA.personalPapers;
          else if (state.variantCScope === "shared") stream = DATA.sharedPapers;
          else stream = DATA.personalPapers.concat(DATA.sharedPapers);
        }
        const topicEntries = collectTopics(stream);
        const visible = filterByTopic(stream);
        const inspected = state.extendedPaperId ? allPapersMap.get(state.extendedPaperId) : null;

        const cardsHtml = visible.map(function (paper) {
          const isFlipped = state.flippedIds.has(paper.paper_id);
          const isInspected = inspected && inspected.paper_id === paper.paper_id;
          return (
            '<article class="vc-card flip-scene ' + (isFlipped ? "is-flipped-y " : "") + (isInspected ? "is-inspected" : "") + '">' +
              '<div class="flip-inner">' +
                '<div class="vc-front flip-face flip-face-front" ' +
                     'role="button" tabindex="' + (isFlipped ? "-1" : "0") + '" ' +
                     'data-action="flip" data-paper-id="' + esc(paper.paper_id) + '">' +
                  '<div>' +
                    '<div style="display:flex;flex-wrap:wrap;gap:0.32rem;align-items:center;">' +
                      (paper.digest_scope === "personal" ? '<span class="vc-ribbon">&#9733; Personal Digest</span>' : '') +
                      paper.matched_topics.map(function (t) { return '<span class="vc-topic">' + esc(t) + '</span>'; }).join("") +
                    '</div>' +
                    '<h3 class="vc-title">' + esc(paper.title) + '</h3>' +
                    '<p style="margin:0;font-size:0.82rem;color:var(--c-muted);">' + esc(paper.short_authors) + '</p>' +
                  '</div>' +
                  '<div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;padding-top:0.65rem;border-top:1px solid #ECE2D4;font-size:0.75rem;color:var(--c-muted);">' +
                    '<span>' + esc(paper.source) + ' &middot; ' + paper.relevance_score + '/10</span>' +
                    renderReadOnlyFeedbackBadge(paper.paper_id) +
                    '<span style="font-weight:700;color:var(--c-sienna);margin-left:auto;">Turn card &rarr;</span>' +
                  '</div>' +
                '</div>' +
                /* Back now flips back on click anywhere outside [data-no-flip] controls, with dedicated Copy Brief button! */
                '<div class="vc-back flip-face flip-face-back flip-face-back-y" ' +
                     'role="button" tabindex="' + (isFlipped ? "0" : "-1") + '" ' +
                     'aria-label="Flip back to Paper title: ' + esc(paper.title) + '" ' +
                     'data-action="flip" data-paper-id="' + esc(paper.paper_id) + '">' +
                  '<div>' +
                    '<div style="display:flex;justify-content:space-between;align-items:center;gap:0.35rem;margin-bottom:0.45rem;">' +
                      '<span style="font-size:0.71rem;font-weight:800;text-transform:uppercase;letter-spacing:0.07em;color:var(--c-sienna);">Selection Brief</span>' +
                      '<div style="display:inline-flex;gap:0.3rem;margin-left:auto;" data-no-flip="1">' +
                        '<button type="button" class="va-unflip-btn" data-action="copy-brief" data-paper-id="' + esc(paper.paper_id) + '">' +
                          (state.copiedPaperId === paper.paper_id ? "&#10003; Copied" : "Copy Brief") +
                        '</button>' +
                        '<button type="button" class="va-unflip-btn" data-action="flip" data-paper-id="' + esc(paper.paper_id) + '">&#8634; Front</button>' +
                      '</div>' +
                    '</div>' +
                    '<p style="margin:0;font-size:0.86rem;line-height:1.48;">' + esc(paper.brief) + '</p>' +
                  '</div>' +
                  '<div data-no-flip="1" style="display:flex;flex-direction:column;gap:0.45rem;margin-top:0.75rem;padding-top:0.55rem;border-top:1px solid #DFCEB9;cursor:default;">' +
                    '<div style="display:flex;gap:0.4rem;align-items:center;justify-content:space-between;flex-wrap:wrap;">' +
                      '<button type="button" class="va-ext-btn" style="width:auto;flex:1;background:#281F1A;" data-action="open-ext" data-paper-id="' + esc(paper.paper_id) + '">Inspect Extended Summary &#8677;</button>' +
                      '<a class="va-mini-link" href="' + esc(paper.canonical_url) + '" target="_blank" rel="noopener noreferrer">Source &#8599;</a>' +
                      (paper.open_access_url ? '<a class="va-mini-link" href="' + esc(paper.open_access_url) + '" target="_blank" rel="noopener noreferrer">OA &#8599;</a>' : '') +
                      (paper.has_local_pdf ? '<button type="button" class="va-mini-link" data-action="local-pdf" data-paper-id="' + esc(paper.paper_id) + '">PDF</button>' : '') +
                    '</div>' +
                    (state.auth === "profile" ? (
                      '<div style="display:flex;justify-content:space-between;align-items:center;">' +
                        '<span style="font-size:0.71rem;color:var(--c-muted);">Feedback:</span>' +
                        renderFeedbackControls(paper.paper_id) +
                      '</div>'
                    ) : '') +
                  '</div>' +
                '</div>' +
              '</div>' +
            '</article>'
          );
        }).join("");

        const inspectorHtml = inspected ? (
          '<aside class="vc-inspector" aria-label="Extended Summary Inspector">' +
            '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">' +
              '<span style="font-size:0.72rem;font-weight:800;text-transform:uppercase;letter-spacing:0.08em;color:var(--c-sienna);">Extended Summary Inspector</span>' +
              '<button type="button" class="va-unflip-btn" data-action="close-ext">Hide Pane &times;</button>' +
            '</div>' +
            '<h3 style="margin:0 0 0.35rem;font-family:Georgia,serif;font-size:1.18rem;line-height:1.3;">' + esc(inspected.title) + '</h3>' +
            '<p style="margin:0 0 0.75rem;font-size:0.8rem;color:var(--c-muted);">' + esc(inspected.authors.join(", ")) + ' &middot; ' + esc(inspected.synthesis_basis) + '</p>' +
            '<div style="display:flex;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.95rem;">' +
              '<a class="va-mini-link" href="' + esc(inspected.canonical_url) + '" target="_blank" rel="noopener noreferrer">Canonical Source &#8599;</a>' +
              (inspected.open_access_url ? '<a class="va-mini-link" href="' + esc(inspected.open_access_url) + '" target="_blank" rel="noopener noreferrer">OA PDF &#8599;</a>' : '') +
              (inspected.has_local_pdf ? '<button type="button" class="va-mini-link" data-action="local-pdf" data-paper-id="' + esc(inspected.paper_id) + '">Cached PDF</button>' : '') +
              renderFeedbackControls(inspected.paper_id) +
            '</div>' +
            '<div class="va-ext-sec"><h3>Problem &amp; Motivation</h3><p>' + esc(inspected.extended_summary.problem_and_motivation) + '</p></div>' +
            '<div class="va-ext-sec"><h3>Methodology &amp; Approach</h3><p>' + esc(inspected.extended_summary.methodology_and_approach) + '</p></div>' +
            '<div class="va-ext-sec"><h3>Key Findings</h3><p>' + esc(inspected.extended_summary.key_findings) + '</p></div>' +
            '<div class="va-ext-sec"><h3>Limitations &amp; Caveats</h3><p>' + esc(inspected.extended_summary.limitations_and_caveats) + '</p></div>' +
            '<div class="va-ext-sec"><h3>Topic Relevance</h3><p>' + esc(inspected.extended_summary.topic_relevance) + '</p></div>' +
          '</aside>'
        ) : "";

        return (
          '<div class="vc-workbench ' + (inspected ? "" : "no-inspector") + '">' +
            '<aside class="vc-sidebar">' +
              '<div>' +
                '<h1 class="vc-logo">Daily Reading List</h1>' +
                '<div class="vc-logo-sub">Chihuahuan Research Workbench</div>' +
                '<div class="vc-layout-switch" role="group" aria-label="Layout Preference" style="margin-top:0.65rem;">' +
                  '<button type="button" class="vc-layout-btn is-active" data-action="set-layout" data-layout="C">Workbench</button>' +
                  '<button type="button" class="vc-layout-btn" data-action="set-layout" data-layout="A">Field Grid</button>' +
                '</div>' +
                (state.auth === "profile" ? (
                  '<button type="button" class="vc-auth-btn" style="margin-top:0.4rem;" data-action="save-profile-layout" data-layout="C">' +
                    (state.profileDefaultLayout === "C" ? "&#10003; Profile Default: Workbench" : "Set Workbench as Profile Default") +
                  '</button>'
                ) : '') +
              '</div>' +
              '<div class="vc-profile-box">' +
                '<div class="vc-profile-label">' + (state.auth === "profile" ? "Invite-Only Profile" : "Public Visitor") + '</div>' +
                '<div class="vc-profile-name">' + (state.auth === "profile" ? esc(DATA.profile.display_name) + " (@" + esc(DATA.profile.handle) + ")" : "Shared Digest Only") + '</div>' +
                '<button type="button" class="vc-auth-btn" data-action="toggle-auth">' +
                  (state.auth === "profile" ? "Sign Out to Public View" : "Sign In as msinclair") +
                '</button>' +
              '</div>' +
              (state.auth === "profile" ? (
                '<div class="vc-nav-group">' +
                  '<h3>Digest Stream</h3>' +
                  '<button type="button" class="vc-nav-btn ' + (state.variantCScope === "all" ? "is-active" : "") + '" data-action="vc-scope" data-scope="all"><span>Unified Stream</span><span>15</span></button>' +
                  '<button type="button" class="vc-nav-btn ' + (state.variantCScope === "personal" ? "is-active" : "") + '" data-action="vc-scope" data-scope="personal"><span>&#9733; Personal Digest</span><span>3</span></button>' +
                  '<button type="button" class="vc-nav-btn ' + (state.variantCScope === "shared" ? "is-active" : "") + '" data-action="vc-scope" data-scope="shared"><span>Shared Digest</span><span>12</span></button>' +
                '</div>'
              ) : '') +
              '<div class="vc-nav-group">' +
                '<h3>Topics</h3>' +
                '<button type="button" class="vc-nav-btn ' + (!state.topicFilter ? "is-active" : "") + '" data-action="topic" data-topic=""><span>All Topics</span><span>' + stream.length + '</span></button>' +
                topicEntries.map(function (pair) {
                  return '<button type="button" class="vc-nav-btn ' + (state.topicFilter === pair[0] ? "is-active" : "") + '" data-action="topic" data-topic="' + esc(pair[0]) + '"><span>' + esc(pair[0]) + '</span><span>' + pair[1] + '</span></button>';
                }).join("") +
              '</div>' +
              '<div class="vc-nav-group">' +
                '<h3>Archive Editions</h3>' +
                DATA.archiveDates.map(function (d) {
                  return '<button type="button" class="vc-nav-btn ' + (state.activeDate === d ? "is-active" : "") + '" data-action="date" data-date="' + esc(d) + '"><span>' + esc(d) + '</span><span>' + (d === DATA.digestDate ? "Latest" : "") + '</span></button>';
                }).join("") +
              '</div>' +
            '</aside>' +
            '<main class="vc-main">' +
              '<div class="vc-main-bar">' +
                '<h2>' + esc(state.activeDate) + ' Edition (' + visible.length + ' Papers)</h2>' +
                '<span class="vc-hint-note">Click anywhere on card to flip front/back &middot; Use Copy Brief to copy prose</span>' +
              '</div>' +
              '<div class="vc-deck">' + cardsHtml + '</div>' +
            '</main>' +
            inspectorHtml +
          '</div>'
        );
      }

      function updatePrototypeBar() {
        const meta = VARIANTS.find(function (v) { return v.key === state.variant; }) || VARIANTS[0];
        document.getElementById("proto-label").textContent = meta.key + " (" + meta.name + ")";
        const authBtn = document.getElementById("proto-auth");
        authBtn.textContent = state.auth === "profile" ? "Auth: Profile (msinclair)" : "Auth: Public Visitor";
        authBtn.classList.toggle("is-authed", state.auth === "profile");

        let up = 0;
        let down = 0;
        Object.keys(state.feedback).forEach(function (k) {
          if (state.feedback[k] === "up") up += 1;
          if (state.feedback[k] === "down") down += 1;
        });
        document.getElementById("proto-state").textContent =
          "Flipped:" + state.flippedIds.size +
          " | Ext:" + (state.extendedPaperId || "none") +
          " | Feedback:+" + up + "/-" + down;
      }

      function render() {
        document.body.setAttribute("data-variant", state.variant);
        const root = document.getElementById("prototype-root");
        if (state.variant === "A") root.innerHTML = renderVariantA();
        else if (state.variant === "B") root.innerHTML = renderVariantB();
        else root.innerHTML = renderVariantC();
        updatePrototypeBar();
      }

      /* Delegated event handling with strict anti-accidental-flip guards */
      document.getElementById("prototype-root").addEventListener("click", function (e) {
        const actionEl = e.target.closest("[data-action]");
        if (!actionEl) return;

        // If user clicked a link inside a card, never intercept or flip
        if (e.target.closest("a[href]")) return;

        const action = actionEl.getAttribute("data-action");
        const paperId = actionEl.getAttribute("data-paper-id");

        // Guard: if a nested control inside a flip face was clicked, don't bubble to flip
        if (action === "flip" && e.target.closest("[data-no-flip]") && !actionEl.classList.contains("va-unflip-btn")) {
          return;
        }

        if (action === "flip" && paperId) {
          toggleFlip(paperId);
        } else if (action === "copy-brief" && paperId) {
          e.stopPropagation();
          copyBriefText(paperId);
        } else if (action === "set-layout") {
          const targetLayout = actionEl.getAttribute("data-layout") || "C";
          setVariant(targetLayout, true);
          showToast("Switched layout to " + (targetLayout === "A" ? "Field Grid" : "Workbench"));
        } else if (action === "save-profile-layout") {
          const pref = actionEl.getAttribute("data-layout") || state.variant;
          state.profileDefaultLayout = pref;
          showToast("Saved Profile default layout: " + (pref === "A" ? "Field Grid" : "Workbench") + " (in-memory)");
          render();
        } else if (action === "feedback" && paperId) {
          e.stopPropagation();
          const vote = actionEl.getAttribute("data-vote");
          setFeedback(paperId, vote);
          showToast("Recorded " + (vote === "up" ? "thumbs-up" : "thumbs-down") + " Feedback for Personal Digest Triage (in-memory)");
        } else if (action === "open-ext" && paperId) {
          e.stopPropagation();
          state.extendedPaperId = paperId;
          render();
        } else if (action === "toggle-inline-ext" && paperId) {
          e.stopPropagation();
          state.extendedPaperId = state.extendedPaperId === paperId ? null : paperId;
          render();
        } else if (action === "close-ext") {
          state.extendedPaperId = null;
          render();
        } else if (action === "backdrop-close" && e.target === actionEl) {
          state.extendedPaperId = null;
          render();
        } else if (action === "toggle-auth") {
          toggleAuth();
        } else if (action === "topic") {
          state.topicFilter = actionEl.getAttribute("data-topic") || "";
          render();
        } else if (action === "date") {
          state.activeDate = actionEl.getAttribute("data-date") || DATA.digestDate;
          showToast("Switched Digest Archive edition to " + state.activeDate + " (prototype sample data)");
          render();
        } else if (action === "vb-tab") {
          state.variantBTab = actionEl.getAttribute("data-tab") || "personal";
          state.topicFilter = "";
          render();
        } else if (action === "vc-scope") {
          state.variantCScope = actionEl.getAttribute("data-scope") || "all";
          state.topicFilter = "";
          render();
        } else if (action === "local-pdf" && paperId) {
          e.stopPropagation();
          showToast("Prototype stub: would serve cached output/pdfs/" + paperId + ".pdf");
        }
      });

      /* Keyboard accessibility: Enter/Space on flip faces, Escape to close Extended Summary, Left/Right for variants */
      document.addEventListener("keydown", function (e) {
        const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
        const isInput = tag === "input" || tag === "textarea" || tag === "select" || (e.target && e.target.isContentEditable);
        if (isInput) return;

        if ((e.key === "Enter" || e.key === " ") && e.target && e.target.getAttribute("data-action") === "flip") {
          e.preventDefault();
          toggleFlip(e.target.getAttribute("data-paper-id"));
          return;
        }
        if (e.key === "Escape" && state.extendedPaperId && state.variant !== "C") {
          state.extendedPaperId = null;
          render();
          return;
        }
        if (e.key === "ArrowLeft" && !e.metaKey && !e.ctrlKey && !e.altKey) {
          e.preventDefault();
          cycleVariant(-1);
        } else if (e.key === "ArrowRight" && !e.metaKey && !e.ctrlKey && !e.altKey) {
          e.preventDefault();
          cycleVariant(1);
        }
      });

      document.getElementById("proto-prev").addEventListener("click", function () { cycleVariant(-1); });
      document.getElementById("proto-next").addEventListener("click", function () { cycleVariant(1); });
      document.getElementById("proto-auth").addEventListener("click", toggleAuth);

      if (state.variant === "C" && !state.extendedPaperId) {
        state.extendedPaperId = state.auth === "profile" ? "pers-01" : "shr-01";
      }
      syncUrl();
      render();
    })();
  </script>
</body>
</html>
"""


class _PrototypeHandler(BaseHTTPRequestHandler):
    html_bytes: bytes = b""

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path not in ("/", "/index.html", "/prototype", "/prototype-desert-digest.html"):
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(self.html_bytes)))
        self.end_headers()
        self.wfile.write(self.html_bytes)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def main() -> int:
    parser = argparse.ArgumentParser(description="Run throwaway desert Digest UI prototype.")
    parser.add_argument("--port", type=int, default=8765, help="Local HTTP port (default: 8765).")
    parser.add_argument(
        "--write-only",
        action="store_true",
        help="Write output/prototype-desert-digest.html and exit without serving HTTP.",
    )
    args = parser.parse_args()

    html_content = build_prototype_html()
    DEFAULT_HTML_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_HTML_OUT.write_text(html_content, encoding="utf-8")
    print(f"Wrote static prototype HTML: {DEFAULT_HTML_OUT}")

    if args.write_only:
        return 0

    _PrototypeHandler.html_bytes = html_content.encode("utf-8")
    port = args.port
    server: ThreadingHTTPServer | None = None
    for candidate_port in range(port, port + 10):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate_port), _PrototypeHandler)
            port = candidate_port
            break
        except OSError:
            continue
    if server is None:
        print("Could not bind local HTTP port; open the HTML file above directly.")
        return 1

    base = f"http://127.0.0.1:{port}"
    print(f"\nServing Desert Digest UI Prototype at {base}")
    print(f"  Variant A (Sonora Field Grid & Drawer): {base}/?variant=A&auth=profile")
    print(f"  Variant B (Mojave Editorial Ledger):    {base}/?variant=B&auth=profile")
    print(f"  Variant C (Chihuahuan Split Workbench): {base}/?variant=C&auth=profile")
    print(f"  Public (logged-out) comparison:         {base}/?variant=A&auth=public")
    print("\nPress Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped prototype server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
