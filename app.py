import py_compile
from google.colab import files

# Using raw string r'''...''' preserves all \n and \t escape sequences intact
app_code = r'''import io
import math
import zipfile
import streamlit as st
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, FilterCatalog
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
import dimorphite_dl

st.set_page_config(
    page_title="MarDockPrep | Marine Natural Product Library Preparation",
    page_icon="🌊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom Deep Burgundy & Academic Card Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F7F8FA;
        color: #1E293B;
    }
    header[data-testid="stHeader"] {
        display: none !important;
    }
    .block-container {
        padding-top: 0.8rem !important;
        padding-bottom: 3rem !important;
        max-width: 1280px;
    }

    /* Centered Top Navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {
        justify-content: center;
        gap: 2.2rem;
        background-color: #FFFFFF;
        padding: 0.75rem 1.5rem 0 1.5rem;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 10px 10px 0 0;
        margin-bottom: 0 !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1.02rem;
        font-weight: 600;
        color: #334155;
        padding-bottom: 0.85rem;
        border-bottom: 3px solid transparent;
    }
    .stTabs [aria-selected="true"] {
        color: #6B1D2F !important;
        border-bottom: 3px solid #6B1D2F !important;
        background-color: transparent !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #6B1D2F !important;
    }

    /* Full-Width Deep Burgundy Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #4A1220 0%, #6B1D2F 55%, #88253C 100%);
        color: #FFFFFF;
        text-align: center;
        padding: 2.8rem 1.5rem;
        border-radius: 0 0 12px 12px;
        margin-bottom: 2rem;
        box-shadow: 0 6px 18px rgba(107, 29, 47, 0.18);
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        font-size: 2.65rem;
        font-weight: 700;
        margin: 0 0 0.5rem 0;
        letter-spacing: -0.5px;
    }
    .hero-banner p {
        color: #F8E7EB !important;
        font-size: 1.12rem;
        font-weight: 400;
        margin: 0 auto;
        max-width: 760px;
    }

    /* White Elevated Cards */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        padding: 1.35rem !important;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .card-header {
        color: #6B1D2F;
        font-size: 1.35rem;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }

    /* Primary & Secondary Burgundy Buttons */
    .stButton > button[kind="primary"] {
        background-color: #6B1D2F !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.25rem !important;
        transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #4A1220 !important;
        box-shadow: 0 4px 12px rgba(107, 29, 47, 0.25);
    }
    .stButton > button[kind="secondary"], .stDownloadButton > button {
        background-color: #FDF2F4 !important;
        color: #6B1D2F !important;
        border: 1px solid #D9A7B2 !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
    }
    .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
        background-color: #6B1D2F !important;
        color: #FFFFFF !important;
    }

    textarea {
        font-family: "JetBrains Mono", "Fira Code", monospace !important;
        font-size: 0.88rem !important;
        background-color: #FAFAFB !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Core 14-Step MarDockPrep Engine
# ---------------------------------------------------------------------------
def run_mardockprep_web(
    records: list[tuple[str, str]],
    filter_mode: str = "bro5",
    max_isomers: int = 8,
    run_3d: bool = True,
    num_confs: int = 5,
    rmsd_cutoff: float = 0.5,
):
    audit = [{"Step": "0. Raw Input", "Count": len(records)}]

    # Step 1: Stereospecific InChIKey Deduplication
    seen_keys = set()
    deduped = []
    for cid, smi in records:
        mol = Chem.MolFromSmiles(smi, sanitize=False)
        if mol is None:
            continue
        try:
            temp = Chem.Mol(mol)
            Chem.SanitizeMol(temp)
            ik = Chem.MolToInchiKey(temp)
            if ik not in seen_keys:
                seen_keys.add(ik)
                deduped.append((cid, mol))
        except Exception:
            continue
    audit.append({"Step": "1. Stereospecific Deduplication", "Count": len(deduped)})

    # Step 2: Valency & Aromaticity Sanitization
    sanitized = []
    for cid, mol in deduped:
        try:
            Chem.SanitizeMol(mol)
            sanitized.append((cid, mol))
        except Exception:
            continue
    audit.append({"Step": "2. Valency & Aromaticity Sanitization", "Count": len(sanitized)})

    # Step 3: Counter-Ion & Solvent Stripping
    lfc = rdMolStandardize.LargestFragmentChooser()
    desalted = []
    for cid, mol in sanitized:
        try:
            parent = lfc.choose(mol)
            if parent is not None and parent.GetNumAtoms() > 0:
                desalted.append((cid, parent))
        except Exception:
            continue
    audit.append({"Step": "3. Fragment Removal & Desalting", "Count": len(desalted)})

    # Step 4: Functional Group Normalization & Tautomer Canonicalization
    te = rdMolStandardize.TautomerEnumerator()
    standardized = []
    for cid, mol in desalted:
        try:
            clean = rdMolStandardize.Cleanup(mol)
            canon = te.Canonicalize(clean)
            standardized.append((cid, canon))
        except Exception:
            continue
    audit.append({"Step": "4. Functional & Tautomer Standardization", "Count": len(standardized)})

    # Step 5: Bioavailability Filtering (bRo5 vs. Ro5)
    filtered = []
    for cid, mol in standardized:
        mw = Descriptors.MolWt(mol)
        clogp = Descriptors.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        tpsa = Descriptors.TPSA(mol)
        rotb = Descriptors.NumRotatableBonds(mol)
        if filter_mode == "bro5":
            passed = (
                mw <= 800
                and -2.0 <= clogp <= 7.0
                and hbd <= 6
                and hba <= 15
                and tpsa <= 200
                and rotb <= 20
            )
        else:
            passed = (
                mw <= 500
                and clogp <= 5.0
                and hbd <= 5
                and hba <= 10
                and tpsa <= 140
                and rotb <= 10
            )
        if passed:
            filtered.append((cid, mol))
    audit.append({"Step": f"5. {filter_mode.upper()} Bioavailability Filter", "Count": len(filtered)})

    # Step 6: PAINS A/B/C Substructure Exclusion
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    catalog = FilterCatalog.FilterCatalog(params)
    pains_clean = [(cid, mol) for cid, mol in filtered if not catalog.HasMatch(mol)]
    audit.append({"Step": "6. PAINS Interference Exclusion", "Count": len(pains_clean)})

    # Step 7: Physiological Ionization at pH 7.4 ± 0.2
    ionized = []
    for cid, mol in pains_clean:
        smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        prot_smiles = dimorphite_dl.protonate_smiles(smi, ph_min=7.2, ph_max=7.6, precision=1.0)
        if not prot_smiles:
            prot_smiles = [smi]
        for idx, p_smi in enumerate(prot_smiles):
            p_mol = Chem.MolFromSmiles(p_smi)
            if p_mol is not None:
                ionized.append((f"{cid}_prot{idx+1}", p_mol))
    audit.append({"Step": "7. Physiological Protonation (pH 7.4)", "Count": len(ionized)})

    # Step 8: Stereochemical Enumeration
    opts = StereoEnumerationOptions(
        tryEmbedding=True, unique=True, maxIsomers=max_isomers, rand=42
    )
    stereo_expanded = []
    for cid, mol in ionized:
        isomers = list(EnumerateStereoisomers(mol, options=opts))
        for idx, iso in enumerate(isomers):
            stereo_expanded.append((f"{cid}_iso{idx+1}", iso))
    audit.append({"Step": "8. Stereochemical Enumeration", "Count": len(stereo_expanded)})

    # Steps 9–14: 3D ETKDGv3 Embedding, Valence Audit, Charges, MMFF94s Minimization, RMSD Pruning
    final_mols = []
    rows = []
    if not run_3d:
        for cid, mol in stereo_expanded:
            mol.SetProp("_Name", cid)
            final_mols.append(mol)
            rows.append(
                {
                    "ID": cid,
                    "SMILES": Chem.MolToSmiles(mol, isomericSmiles=True),
                    "Confs_Retained": 0,
                    "Min_Energy_kcal": None,
                }
            )
        audit.append({"Step": "14. Final 2D Prepared Output", "Count": len(final_mols)})
        return final_mols, pd.DataFrame(rows), pd.DataFrame(audit)

    embedded_count = 0
    valence_ok_count = 0
    minimized_count = 0

    for cid, mol in stereo_expanded:
        mol_h = Chem.AddHs(mol)
        etkdg = AllChem.ETKDGv3()
        etkdg.useExpTorsionAnglePrefs = True
        etkdg.useMacrocycleTorsions = True
        etkdg.useBasicKnowledge = True
        etkdg.enforceChirality = True
        etkdg.randomSeed = 42
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=etkdg))
        if not cids:
            etkdg.useRandomCoords = True
            etkdg.maxIterations = 1000
            cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=etkdg))
        if not cids:
            continue
        embedded_count += 1

        problems = Chem.DetectChemistryProblems(mol_h)
        if any(p.GetType() in ("AtomValenceException", "KekulizeException") for p in problems):
            continue
        valence_ok_count += 1

        AllChem.ComputeGasteigerCharges(mol_h)
        for atom in mol_h.GetAtoms():
            raw_q = float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
            clean_q = 0.0 if (math.isnan(raw_q) or math.isinf(raw_q)) else raw_q
            atom.SetProp("_PartialCharge", f"{clean_q:.6f}")

        mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
        energies = []
        for conf_id in cids:
            if mmff_props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=conf_id)
                if ff is not None:
                    ff.Minimize(maxIts=500)
                    energies.append((conf_id, ff.CalcEnergy()))
                    continue
            uff = AllChem.UFFGetMoleculeForceField(mol_h, confId=conf_id)
            if uff is not None:
                uff.Minimize(maxIts=500)
                energies.append((conf_id, uff.CalcEnergy()))
            else:
                energies.append((conf_id, 0.0))
        minimized_count += 1

        energies.sort(key=lambda x: x[1])
        kept = []
        mol_no_h = Chem.RemoveHs(mol_h)
        for conf_id, energy in energies:
            if all(
                AllChem.GetBestRMS(mol_no_h, mol_no_h, prbId=conf_id, refId=k_id) >= rmsd_cutoff
                for k_id, _ in kept
            ):
                kept.append((conf_id, energy))

        for k_idx, (conf_id, energy) in enumerate(kept):
            single = Chem.Mol(mol_h, True)
            conf_copy = Chem.Conformer(mol_h.GetConformer(conf_id))
            single.AddConformer(conf_copy, assignId=True)
            rec_id = f"{cid}_conf{k_idx+1}"
            single.SetProp("_Name", rec_id)
            single.SetProp("MMFF94s_Energy_kcal", f"{energy:.3f}")
            final_mols.append(single)

        rows.append(
            {
                "ID": cid,
                "SMILES": Chem.MolToSmiles(mol, isomericSmiles=True),
                "Confs_Retained": len(kept),
                "Min_Energy_kcal": round(kept[0][1], 2) if kept else None,
            }
        )

    audit.append({"Step": "9. 3D ETKDGv3 Embedded Isomers", "Count": embedded_count})
    audit.append({"Step": "10. Post-Inflation Valence Audit", "Count": valence_ok_count})
    audit.append({"Step": "11–13. Charged & Minimized Isomers", "Count": minimized_count})
    audit.append({"Step": "14. Final Docking-Ready Conformers", "Count": len(final_mols)})
    return final_mols, pd.DataFrame(rows), pd.DataFrame(audit)


# ---------------------------------------------------------------------------
# Centered Navigation Bar
# ---------------------------------------------------------------------------
tab_home, tab_3d, tab_about, tab_contrib, tab_cite = st.tabs(
    [
        "Homepage",
        "Gen3D & Ensembles",
        "About",
        "Contributors",
        "Citations & License",
    ]
)

DEMO_MARINE_SMILES = "\n".join([
    "Brc1ccc2[nH]cc(-c3ccccc3)c2c1.Cl\tBrominated_Indole_Salt",
    "CC(N)Cc1c[nH]c2ccc(Br)cc12\tMarine_Bromoalkaloid",
    "CC1=CC(=O)C2=C(O)C=CC=C2C1=O\tMarine_Naphthoquinone_PAINS",
    "CC1CC(=O)OC(C)CC(O)C(C)C(=O)C(C)CC(O)C1C\tMarine_Macrolide_bRo5",
])

if "smiles_box" not in st.session_state:
    st.session_state["smiles_box"] = DEMO_MARINE_SMILES


# === TAB 1: HOMEPAGE (2D CURATION & STANDARDIZATION) ===
with tab_home:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>MarDockPrep</h1>
            <p>An automated 14-step cheminformatics suite for preparing complex marine natural product libraries.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left_card, right_card = st.columns(2, gap="large")

    with left_card:
        with st.container(border=True):
            st.markdown('<div class="card-header">Input SMILES</div>', unsafe_allow_html=True)
            smiles_input = st.text_area(
                "Input SMILES",
                value=st.session_state["smiles_box"],
                height=190,
                label_visibility="collapsed",
            )

            opt_c1, opt_c2, opt_c3 = st.columns(3)
            with opt_c1:
                filter_mode = st.selectbox("Filter Mode", ["bro5", "ro5"], index=0)
            with opt_c2:
                max_isomers = st.number_input("Max Isomers", min_value=1, max_value=32, value=8)
            with opt_c3:
                include_names = st.checkbox("Include IDs", value=True)

            uploaded_file = st.file_uploader(
                "Upload .SDF or .SMI (Max 500 molecules)", type=["sdf", "smi"], label_visibility="collapsed"
            )

            btn_c1, btn_c2 = st.columns(2)
            with btn_c1:
                if st.button("Load Marine Demo", type="secondary", use_container_width=True):
                    st.session_state["smiles_box"] = DEMO_MARINE_SMILES
                    st.rerun()
            with btn_c2:
                process_2d = st.button("Process Library (Steps 1–8)", type="primary", use_container_width=True)

    with right_card:
        with st.container(border=True):
            st.markdown('<div class="card-header">Processed SMILES & Audit</div>', unsafe_allow_html=True)
            if process_2d:
                records = []
                if uploaded_file is not None and uploaded_file.name.endswith(".sdf"):
                    suppl = Chem.ForwardSDMolSupplier(io.BytesIO(uploaded_file.getvalue()))
                    for i, m in enumerate(suppl):
                        if m is not None:
                            cid = m.GetProp("_Name") if m.HasProp("_Name") and m.GetProp("_Name") else f"MNP_{i+1}"
                            records.append((cid, Chem.MolToSmiles(m)))
                else:
                    raw_text = uploaded_file.getvalue().decode("utf-8") if uploaded_file is not None else smiles_input
                    for i, line in enumerate(raw_text.strip().splitlines()):
                        parts = line.strip().split()
                        if parts:
                            records.append((parts[1] if len(parts) > 1 else f"MNP_{i+1}", parts[0]))

                if len(records) > 500:
                    st.error("Web limit is 500 molecules. Use the CLI for full-scale libraries.")
                else:
                    with st.spinner("Running 2D standardization, bRo5/PAINS filtering, and pH 7.4 expansion..."):
                        _, df_2d, audit_2d = run_mardockprep_web(
                            records, filter_mode=filter_mode, max_isomers=max_isomers, run_3d=False
                        )

                    out_lines = [
                        f"{row['SMILES']}\t{row['ID']}" if include_names else row["SMILES"]
                        for _, row in df_2d.iterrows()
                    ]
                    out_text = "\n".join(out_lines)
                    st.text_area("Processed Output", value=out_text, height=190, label_visibility="collapsed")
                    st.dataframe(audit_2d, use_container_width=True, hide_index=True)

                    st.download_button(
                        label="Download Processed SMILES (.SMI)",
                        data=out_text,
                        file_name="mardockprep_2d_curated.smi",
                        mime="text/plain",
                        use_container_width=True,
                    )
            else:
                st.text_area(
                    "Processed Output",
                    value="Click 'Process Library (Steps 1–8)' on the left to generate standardized, pH 7.4 ionized, and stereochemically enumerated SMILES...",
                    height=190,
                    disabled=True,
                    label_visibility="collapsed",
                )
                st.caption("Awaiting input execution. Switch to the **Gen3D & Ensembles** tab for full 3D conformer generation.")


# === TAB 2: GEN3D & ENSEMBLES (FULL 14-STEP 3D PIPELINE) ===
with tab_3d:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>MarDockPrep Gen3D</h1>
            <p>Macrocyclic ETKDGv3 3D coordinate generation, valence auditing, MMFF94s minimization, and RMSD pruning (Steps 1–14).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c3d_left, c3d_right = st.columns(2, gap="large")
    with c3d_left:
        with st.container(border=True):
            st.markdown('<div class="card-header">3D Input & Ensemble Parameters</div>', unsafe_allow_html=True)
            smiles_3d = st.text_area(
                "3D Input SMILES",
                value=st.session_state["smiles_box"],
                height=170,
                label_visibility="collapsed",
            )
            p1, p2, p3 = st.columns(3)
            with p1:
                f_mode_3d = st.selectbox("Filter", ["bro5", "ro5"], key="f3d")
            with p2:
                num_confs = st.number_input("Conformers / Isomer", min_value=1, max_value=20, value=5)
            with p3:
                rmsd_cut = st.number_input("RMSD Cutoff (Å)", min_value=0.1, max_value=2.0, value=0.5, step=0.1)

            run_full_3d = st.button("Generate 3D Docking Library (Steps 1–14)", type="primary", use_container_width=True)

    with c3d_right:
        with st.container(border=True):
            st.markdown('<div class="card-header">3D Conformer Ensemble Results</div>', unsafe_allow_html=True)
            if run_full_3d:
                records_3d = []
                for i, line in enumerate(smiles_3d.strip().splitlines()):
                    parts = line.strip().split()
                    if parts:
                        records_3d.append((parts[1] if len(parts) > 1 else f"MNP_{i+1}", parts[0]))

                if len(records_3d) > 200:
                    st.error("3D ensemble web generation is capped at 200 parent molecules per batch.")
                else:
                    with st.spinner("Embedding 3D macrocycles (ETKDGv3), minimizing with MMFF94s, and pruning..."):
                        mols_3d, df_3d, audit_3d = run_mardockprep_web(
                            records_3d,
                            filter_mode=f_mode_3d,
                            max_isomers=8,
                            run_3d=True,
                            num_confs=num_confs,
                            rmsd_cutoff=rmsd_cut,
                        )

                    st.success(f"Generated {len(mols_3d)} docking-ready 3D conformers from {len(records_3d)} input records.")
                    st.dataframe(df_3d, use_container_width=True, hide_index=True)

                    sdf_io = io.StringIO()
                    writer = Chem.SDWriter(sdf_io)
                    for m in mols_3d:
                        writer.write(m)
                    writer.close()

                    zip_buf = io.BytesIO()
                    with zipfile.ZipFile(zip_buf, "w") as zf:
                        zf.writestr("mardockprep_3d_ensembles.sdf", sdf_io.getvalue())
                        zf.writestr("mardockprep_3d_summary.csv", df_3d.to_csv(index=False))
                        zf.writestr("mardockprep_14step_audit.csv", audit_3d.to_csv(index=False))

                    st.download_button(
                        label="Download 3D .SDF Ensembles + Audit Package (.ZIP)",
                        data=zip_buf.getvalue(),
                        file_name="mardockprep_3d_library.zip",
                        mime="application/zip",
                        use_container_width=True,
                    )
            else:
                st.info("Configure your conformer count and RMSD pruning cutoff on the left, then click **Generate 3D Docking Library**.")


# === TAB 3: ABOUT ===
with tab_about:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>About MarDockPrep</h1>
            <p>Bridging marine chemical diversity and physics-based molecular docking through deterministic 14-step standardization.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.subheader("Phase 1–2: 2D Curation & Marine-Aware Filtering")
            st.markdown(
                """
                - **Step 1 — Stereospecific Deduplication:** Canonical `InChIKey` hashing preserving stereochemical identity.
                - **Step 2 — Valency & Aromaticity Sanitization:** Automated kekulization and explicit valence verification (`SanitizeMol`).
                - **Step 3 — Fragment & Salt Stripping:** Counter-ion and solvent removal via `LargestFragmentChooser`.
                - **Step 4 — Functional & Tautomer Normalization:** Nitro/sulfoxide standardization and canonical tautomer selection.
                - **Step 5 — Beyond-Rule-of-5 (bRo5) Gating:** Preserves macrocyclic marine scaffolds ($\\text{MW} \\le 800\\text{ Da}$, $-2 \\le \\text{cLog}P \\le 7$, $\\text{TPSA} \\le 200\\text{ \\AA}^2$).
                - **Step 6 — PAINS Exclusion:** Removes pan-assay interference substructures across RDKit `PAINS` A, B, and C catalogs.
                """
            )
        with c2:
            st.subheader("Phase 3–4: Chemical Expansion & 3D Ensemble Refinement")
            st.markdown(
                """
                - **Step 7 — Physiological Protonation:** Microspecies enumeration at $\\text{pH } 7.4 \\pm 0.2$ via `Dimorphite-DL`.
                - **Step 8 — Stereochemical Enumeration:** Combinatorial resolution of unassigned chiral centers and $E/Z$ double bonds.
                - **Step 9 — Macrocyclic 3D Embedding:** Distance geometry embedding (`ETKDGv3`) with experimental macrocycle torsions.
                - **Step 10 — Valence Audit:** Post-hydrogenation geometry audit (`DetectChemistryProblems`).
                - **Step 11 — Partial Charge Assignment:** Gasteiger charges (web) or semi-empirical AM1-BCC charges (CLI/OpenFF).
                - **Steps 12–14 — Minimization & RMSD Pruning:** `MMFF94s`/`UFF` energy relaxation followed by $0.5\\text{ \\AA}$ heavy-atom RMSD rotamer pruning.
                """
            )


# === TAB 4: CONTRIBUTORS ===
with tab_contrib:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Contributors & Affiliations</h1>
            <p>Developed within the EU-CONEXUS Erasmus Mundus Joint Master Programme in Marine Biotechnology.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(
            """
            ### Lead Developer & Corresponding Author
            - **Mohammed Emon**  
              *EU-CONEXUS Erasmus Mundus Joint Master Programme in Marine Biotechnology (JMPMB)*  
              - **Genetics & darkDNA Lab**, Department of Biotechnology, Agricultural University of Athens, Greece  
              - **BSB Group (LIENSs)**, Department of Biotechnology, La Rochelle University, France  
              - **ORCID:** [0000-0002-2150-967X](https://orcid.org/0000-0002-2150-967X)  
              - **GitHub:** [github.com/aakilkhanemon](https://github.com/aakilkhanemon)  

            ### Host & Collaborating Research Laboratories
            - **Agricultural University of Athens (AUA), Greece** — Department of Biotechnology  
            - **La Rochelle University, France** — CNRS LIENSs Laboratory (Structural Bioinformatics & Cheminformatics)  
            """
        )


# === TAB 5: CITATIONS & LICENSE ===
with tab_cite:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Citations & Pre-Publication License</h1>
            <p>Intellectual property terms, pre-publication status, and methodological references.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.warning(
            "**Pre-Publication Status:** The MarDockPrep manuscript is currently in final internal review prior to "
            "ChemRxiv preprint submission. This web server is provided strictly for academic evaluation, PhD committee review, "
            "and peer-review verification."
        )

        st.subheader("How to Reference This Work")
        st.code(
            "Emon, M., et al. (2026). MarDockPrep: An Automated 14-Step Cheminformatics Pipeline for "
            "Preparing Complex Marine Chemical Libraries (Manuscript in Final Preparation / Pre-Preprint).",
            language="text",
        )

        st.subheader("Strict Academic Evaluation License & Intellectual Property Terms")
        st.markdown(
            """
            - **Software & Source Code (`MarDockPrep`):** Copyright © 2026 Mohammed Emon. All Rights Reserved under a **Strict Academic Evaluation License (Pre-Publication)**.
              - **Permitted Use:** Academic researchers, prospective PhD supervisors, and peer reviewers may execute this web interface and evaluate outputs solely for non-commercial academic review.
              - **Prohibited Actions:** Copying, redistributing, mirroring, reverse-engineering, commercial exploitation, or incorporating this pipeline or its outputs into third-party publications, preprints, or patent filings is strictly prohibited without prior written permission from the Copyright Holder.
            - **Preprint & Figures (Upcoming ChemRxiv Release):** Will be licensed under **CC BY-NC-ND 4.0** (Attribution-NonCommercial-NoDerivatives) upon ChemRxiv DOI assignment.
            """
        )

        st.subheader("Core Methodological References")
        st.markdown(
            """
            1. **RDKit:** Landrum, G. *RDKit: Open-Source Cheminformatics Software*. [rdkit.org](https://www.rdkit.org)
            2. **ETKDGv3 Macrocycles:** Wang, S., et al. (2020). *J. Chem. Inf. Model.*, 60(4), 2044–2058.
            3. **Dimorphite-DL:** Ropp, P. J., et al. (2019). *J. Cheminform.*, 11, 14.
            4. **PAINS Filters:** Baell, J. B., & Holloway, G. A. (2010). *J. Med. Chem.*, 53(7), 2719–2740.
            """
        )
'''

with open("app.py", "w") as f:
    f.write(app_code)

# Syntax check before downloading
py_compile.compile("app.py", doraise=True)
print("Syntax verified (0 errors)! Downloading clean app.py...")
files.download("app.py")
