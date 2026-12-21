"""Display labels of the 21 configurations: the modalities are joined by ' + ' and the sources of one modality are
grouped in brackets, so the number of ' + ' terms is the number of data modalities.
Rad = CT radiomics (one source per lesion site); Path = pathology (IHC-A or IHC-G features, PD-L1 TPS);
Gen = genomics (TMB and ten alteration indicators as one source; Gen(MutAmp, TMB) = the same variables as two sources);
Clin = clinical source (numeric labs, or the NLP encoding in the +NLP columns).
The result files keep the old keys; only the printed names change (applied to the generated .tex tables)."""
import re

LABEL = {
    "TMB": "Gen(TMB)", "PDL1": "Path(PDL1)", "IHC-A": "Path(IHC-A)", "Gen": "Gen", "Rad": "Rad", "Rad-LU": "Rad-LU",
    "TMB+PDL1": "Gen(TMB) + Path(PDL1)", "PDL1+Gen": "Path(PDL1) + Gen",
    "Rad+IHC-A": "Rad + Path(IHC-A)", "Rad+IHC-G": "Rad + Path(IHC-G)", "Rad+Gen": "Rad + Gen",
    "IHC-A+Gen": "Path(IHC-A) + Gen", "IHC-G+Gen": "Path(IHC-G) + Gen",
    "Rad+IHC-A+Gen": "Rad + Path(IHC-A) + Gen", "Rad+IHC-G+Gen": "Rad + Path(IHC-G) + Gen",
    "Rad+IHC-A+MutAmp": "Rad + Path(IHC-A, PDL1) + Gen(MutAmp)",
    "Rad+IHC-A+Gen+PDL1": "Rad + Path(IHC-A, PDL1) + Gen",
    "Rad+IHC-G+Gen+PDL1": "Rad + Path(IHC-G, PDL1) + Gen",
    "Rad+IHC-A+Gen+TMB+PDL1": "Rad + Path(IHC-A, PDL1) + Gen(MutAmp, TMB)",
    "Rad+IHC-A+Gen+PDL1+Labs": "Rad + Path(IHC-A, PDL1) + Gen + Clin",
    "Rad+IHC-G+Gen+PDL1+Labs": "Rad + Path(IHC-G, PDL1) + Gen + Clin",
}
_PAT = re.compile(r"(&\s*)(" + "|".join(re.escape(k) for k in sorted(LABEL, key=len, reverse=True)) + r")(?=\s*(?:&|\\\\))")


def relabel(tex):
    """replace a table cell that holds exactly an old configuration name by its display label"""
    return relabel_terms(_PAT.sub(lambda m: m.group(1) + LABEL[m.group(2)], tex))


# ---- model and clinical-data names (supervisor review, 2026-12-18): one name per model across manuscript and Supp.
# DyAM = cooperative attention; DyAM-OvO = OvO attention; DyAM-NLP = cooperative + clinical embedding; NOAM = OvO + embedding.
TERMS = [
    ("DyAM (cooperative) & OvO (competitive) & DyAM+NLP & OvO+NLP", "DyAM & DyAM-OvO & DyAM-NLP & NOAM"),
    ("DyAM (cooperative) & OvO (competitive)", "DyAM & DyAM-OvO"),
    ("& DyAM & OvO & DyAM+NLP & OvO+NLP", "& DyAM & DyAM-OvO & DyAM-NLP & NOAM"),
    ("DyAM = OvO", "DyAM = DyAM-OvO"),
    ("$p$ (OvO vs DyAM)", "$p$ (DyAM-OvO vs DyAM)"),
    ("$p$ (NLP vs Labs)", "$p$ (embedding vs variables)"),
    ("$p$ (OvO+NLP vs DyAM)", "$p$ (NOAM vs DyAM)"),
    ("OvO against DyAM, NLP against Labs (DyAM / OvO) and OvO+NLP against DyAM with Labs",
     "DyAM-OvO against DyAM, clinical embedding against clinical variables (DyAM-NLP against DyAM, NOAM against DyAM-OvO) and NOAM against DyAM"),
    ("+ Labs (13 clinical variables)", "+ Clinical variables (13)"),
    ("+ NLP raw (384-dim)           ", "+ Clinical embedding (384-dim)"),
    ("+ NLP raw (384-dim)", "+ Clinical embedding (384-dim)"),
    ("+ Labs + NLP-PCA16", "+ Clinical variables + NLP-PCA16"),
    ("+ Labs + NLP", "+ Clinical variables + embedding"),
    ("+ Labs", "+ Clinical variables"),
    ("+ NLP raw", "+ Clinical embedding"),
    ("vs labs", "vs variables"),
    ("difference from Labs", "difference from the clinical variables"),
    ("(three modalities + clinical variables, Labs)", "(three modalities + clinical data)"),
    ("The +NLP entries", "The DyAM-NLP and NOAM entries"),
    ("where NLP replaces the numeric labs", "where the clinical embedding replaces the clinical variables"),
    ("(best of the original publication)", "(best DyAM result)"),
    ("of the original publication", "of DyAM"),
    ("of DyAM and OvO attention", "of DyAM and DyAM-OvO"),
    ("$\\Delta$, OvO minus DyAM", "$\\Delta$, DyAM-OvO minus DyAM"),
    ("numeric labs", "the clinical variables"),
    ("(one source) OvO and DyAM coincide", "(one source) DyAM-OvO and DyAM coincide"),
    ("(the clinical variables in the DyAM and OvO columns, the NLP encoding in the +NLP columns)",
     "(the clinical variables in the DyAM and DyAM-OvO columns, the clinical embedding in the DyAM-NLP and NOAM columns)"),
    ("OvO+NLP", "NOAM"),
    ("DyAM+NLP", "DyAM-NLP"),
    ("NLP raw", "clinical embedding"),
    # final wording of the paper tables (2026-12)
    ("Clinical source: NLP encoding", "Clinical source: the clinical embedding"),
    ("comparison of the NLP encoding with the clinical variables of the main text: whether the NLP encoding adds",
     "comparison of the clinical embedding with the clinical variables of the main text: whether the clinical embedding adds"),
    ("domain-specific encoder (Supplementary Note~S2) improves", "domain-specific encoder (Bio\\_ClinicalBERT, above) improves"),
    ("\\begin{tabular}{@{}rlcrrrrccc@{}}", "\\begin{tabular}{@{}rlcccccccc@{}}"),
    ("& $p$ (DyAM-OvO vs DyAM) & $p$ (embedding vs variables) & $p$ (NOAM vs DyAM) \\\\",
     "& \\shortstack{$p$, DyAM-OvO\\\\vs DyAM} & \\shortstack{$p$, embedding\\\\vs variables} & \\shortstack{$p$, NOAM\\\\vs DyAM} \\\\"),
]
_OVO_CELL = re.compile(r"(&\s*)OvO(\s*&)")


def relabel_terms(tex):
    for a, b in TERMS:
        tex = tex.replace(a, b)
    return _OVO_CELL.sub(r"\1DyAM-OvO\2", tex)
