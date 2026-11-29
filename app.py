# --- Interface & Visualisation ---
import gzip, io, warnings, zipfile, gc, hashlib, json, time, re, os, shutil, subprocess, tempfile
from collections import Counter
from io import BytesIO
from urllib.parse import quote
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
try:
    import google.generativeai as genai
except ImportError:
    genai = None
from plotly.subplots import make_subplots
from scipy import stats
from scipy.special import gammaln
from scipy.optimize import minimize_scalar
from scipy.stats import t as t_dist
from scipy.cluster.hierarchy import linkage, to_tree, leaves_list, dendrogram
from scipy.spatial.distance import squareform
from sklearn.decomposition import NMF, PCA
from sklearn.manifold import MDS as SklearnMDS
try:
    from Bio import Align
    HAS_BIO = True
except ImportError:
    HAS_BIO = False

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Détection binaires externes
HAS_ADMIXTURE = shutil.which("admixture") is not None
HAS_PLINK     = shutil.which("plink") is not None
HAS_SNEP      = shutil.which("snep") is not None or shutil.which("sNeP") is not None

st.set_page_config(page_title="🧬 Helixa | 8 populations dromadaire",
                   page_icon="🧬", layout="wide", initial_sidebar_state="expanded")

DEMO = str(st.query_params.get("demo", "")) == "1"
SITE_URL = "https://helixa.rahim-slimane.workers.dev/#contact"

# ═══════════════════════════════════════════════════════════════════════════
# CSS GLOBAL
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""<style>
    html, body, [class*="css"], .stMarkdown, p, h1, h2, h3, h4, h5, h6, label, div {font-family: 'Inter', sans-serif !important;}
    h1, h2, h3, h4, h5, h6 {color: #e8eaf6 !important;}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #04050d !important;
        background-image: radial-gradient(900px 500px at 85% -10%, rgba(138,43,226,.16), transparent 60%),
                          radial-gradient(800px 500px at -10% 30%, rgba(0,191,255,.10), transparent 60%) !important;
        color: #e8eaf6 !important;
    }
    [data-testid="stSidebar"] {background-color: #080a18 !important; border-right: 1px solid rgba(255,255,255,0.1) !important;}
    .stButton>button {background: linear-gradient(110deg, #8a2be2 0%, #00bfff 50%, #ff69b4 100%) !important;
                      color: white !important; border: none !important; border-radius: 999px !important; font-weight: 600 !important;}
    .stButton>button:hover {transform: translateY(-2px) !important; box-shadow: 0 8px 20px rgba(0,191,255,0.4) !important;}
    #MainMenu, footer, [data-testid="stToolbar"] {visibility: hidden;}
</style>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG ESPÈCES — 8 populations de dromadaire algérien
# ═══════════════════════════════════════════════════════════════════════════
ALGERIAN_8_POPS = [
    "OULED_SIDI_CHEIKH", "CHAAMBI", "REGUIBI", "LAGUAT",
    "TARGUI", "AJJER", "HMAD", "SOUFI"
]

SPECIES_CONFIG = {
    "Camelin (Dromadaire)": {
        "taxon": "9838", "vep_species": "camelus_dromedarius", "prefix": "camel",
        "autosomes": [str(i) for i in range(1, 37)],
        "ars": {"1":124.7,"2":123.8,"3":120.7,"4":68.3,"5":97.5,"6":97.5,"7":91.2,"8":89.4,
                "9":86.7,"10":84.1,"11":81.5,"12":78.9,"13":76.3,"14":73.8,"15":71.2,"16":68.6,
                "17":66.1,"18":63.5,"19":60.9,"20":58.4,"21":55.8,"22":53.2,"23":50.7,"24":48.1,
                "25":45.5,"26":43.0,"27":40.4,"28":37.8,"29":35.3,"30":32.7,"31":30.1,"32":27.6,
                "33":25.0,"34":22.4,"35":19.9,"36":17.3,"X":140.0,"Y":45.0,"MT":16.6},
        "groupes": {
            "Populations_Algeriennes": {p: [p, p.replace("_","")] for p in ALGERIAN_8_POPS},
            "Production laitière": {"HAUTE_LAITIERE": ["MOJAHEEM","MAGHATEER","WADAH","AWARIK"],
                                    "FAIBLE_LAITIERE": ["BIKANERI","JAISALMERI"]},
            "Sous-espèce": {"DROMADAIRE": ["MOJAHEEM","MAGHATEER","WADAH","BIKANERI"],
                            "BACTRIANE": ["KAZAKH_BACTRIAN","ARVANA"]}
        }
    },
    "Bovin (Taurin/Zébu)": {
        "taxon": "9913", "vep_species": "bos_taurus", "prefix": "bovine",
        "autosomes": [str(i) for i in range(1, 30)],
        "ars": {"1":158.5,"2":136.2,"3":121.0,"4":120.0,"5":120.1,"6":117.8,"7":110.7,"8":113.4,
                "9":105.7,"10":103.3,"11":107.3,"12":91.2,"13":84.2,"14":84.6,"15":85.2,"16":81.7,
                "17":75.2,"18":66.1,"19":64.1,"20":72.0,"21":71.6,"22":61.4,"23":52.5,"24":62.4,
                "25":43.0,"26":51.7,"27":46.8,"28":46.3,"29":51.3,"X":148.8,"Y":57.8,"MT":16.3},
        "groupes": {
            "Production": {"LAIT": ["NAR","NBD","PTP","PRS"], "VIANDE": ["LJR","SHO","YBS"]},
            "Sous-espèce": {"ZEBU": ["PTP","PRS"], "TAURUS": ["LJR","SHO","NAR","NBD"]}
        }
    }
}

def make_group_map(gd):
    return {r.upper(): g for g, rs in gd.items() for r in rs}

def apply_group_mapping(ind_df, gm, default="AUTRE"):
    df = ind_df.copy()
    df["FID"] = df["FID"].astype(str).str.upper()
    df["FID_GROUPE"] = df["FID"].map(gm).fillna(default)
    return df

# ═══════════════════════════════════════════════════════════════════════════
# UTILS — hash, cache, imputation, tri, helpers
# ═══════════════════════════════════════════════════════════════════════════
def _ha(x):
    if not isinstance(x, np.ndarray) or x.size == 0:
        return "empty"
    if x.dtype.kind in ("U", "S", "O"):
        return f"a|{x.shape}|{hashlib.blake2b('|'.join(map(str,x.ravel())).encode('utf-8','replace'), digest_size=16).hexdigest()}"
    return f"{x.shape}|{x.dtype}|{hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=16).hexdigest()}"

def _hn(x):
    try:
        return _ha(np.asarray(x))
    except Exception:
        return f"{type(x).__name__}|{len(x) if hasattr(x,'__len__') else 0}"

HF = {np.ndarray: _ha, pd.Series: _hn, pd.Index: _hn}
for _n in ("ArrowStringArray","StringArray","IntegerArray","FloatingArray","BooleanArray",
           "NumpyExtensionArray","PandasArray","DatetimeArray","TimedeltaArray",
           "PeriodArray","IntervalArray","Categorical"):
    _c = getattr(pd.arrays, _n, None) or getattr(pd.core.arrays, _n, None)
    if _c:
        HF[_c] = _hn

def cache_data(func=None, **kw):
    def _d(f):
        return st.cache_data(show_spinner=False, hash_funcs=HF, **kw)(f)
    return _d if func is None else _d(func)

def impute_mean(gt):
    g = gt.astype(np.float32, copy=True)
    cm = np.nanmean(g, axis=0)
    cm = np.where(np.isnan(cm), 0.0, cm)
    nm = np.isnan(g)
    if nm.any():
        g[nm] = np.take(cm, np.where(nm)[1])
    return g

def _std_geno(gt):
    X = impute_mean(gt)
    X = X - X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-8] = 1.0
    return X / sd

def _autw(ars, autosomes):
    L = np.array([ars[c] for c in autosomes], dtype=float)
    return L / L.sum()

def _chk(c):
    s = str(c).upper().replace("CHROMOSOME","").replace("CHR","")
    if s.isdigit():
        return (0, int(s), "")
    sp = {"X": 100, "Y": 101, "MT": 102, "M": 102}
    return (1, sp[s], "") if s in sp else (2, 0, s)

def _chk_num(c):
    t = _chk(c)
    return t[0] * 1000 + t[1]

def _norm_chr(s):
    return s.astype(str).str.strip().str.replace(r"^(?i:chr)", "", regex=True)

def _rt(raw):
    if len(raw) >= 2 and raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw).decode("utf-8", errors="replace")
    return raw.decode("utf-8", errors="replace")

def _ca(a):
    a = str(a).strip() if a is not None else "0"
    return "0" if a in ("", ".", "-", "NA", "nan", "None", "0", "00") else a

def _split_line(l):
    if "\t" in l:
        return [x.strip() for x in l.split("\t") if x.strip()]
    if "," in l and l.count(",") > l.count(" "):
        return [x.strip() for x in l.split(",") if x.strip()]
    return l.split()

def _sample_blocks(n, max_snp, block=200, seed=42):
    if n <= max_snp:
        return np.arange(n)
    nb = int(np.ceil(n / block))
    k = max(1, max_snp // block)
    ch = np.sort(np.random.default_rng(seed).choice(nb, size=min(k, nb), replace=False))
    return np.concatenate([np.arange(b*block, min((b+1)*block, n)) for b in ch])

def sample_fid_iid(s, fp=2):
    n = str(s).strip()
    for e in (".CEL", ".cel", ".TXT", ".txt", ".gz", ".GZ"):
        if n.endswith(e):
            n = n[:-len(e)]
    n = n.replace("(","_").replace(")","").replace("[","_").replace("]","_").replace(" ","_").replace("/","_")
    while "__" in n:
        n = n.replace("__","_")
    p = n.strip("_").split("_")
    return ("_".join(p[:fp]) if len(p) >= fp else p[0]), n

# ═══════════════════════════════════════════════════════════════════════════
# PARSERS — PED, MAP, AXIOM, VCF, GFF3, PHENO
# ═══════════════════════════════════════════════════════════════════════════
def diagnose_ped(raw_bytes, fn=""):
    try:
        lines = [l for l in _rt(raw_bytes).splitlines() if l.strip()]
        if not lines:
            return {"error": "Fichier vide"}
        first = _split_line(lines[0])
        is_hdr = first and first[0].lower() in ("fid","sample","sample_id","sampleid","iid","animal","id","family","individual")
        dl = lines[1:] if is_hdr else lines
        df = _split_line(dl[0])
        is_plink = False
        if len(df) >= 6:
            try:
                int(df[2]); int(df[3]); int(df[4])
                is_plink = True
            except (ValueError, IndexError):
                pass
        start = 6 if is_plink else 1
        n_snp = (len(df) - start) // 2
        if n_snp < 1:
            return {"error": f"Colonnes: {len(df)}"}
        sep = "tab" if "\t" in lines[0] else "comma" if "," in lines[0] else "space"
        return {"format": "PLINK" if is_plink else "IID+GT",
                "n_individuals": len(dl), "n_snps": n_snp, "separator": sep,
                "has_header": is_hdr,
                "first_id": df[1] if is_plink and len(df) > 1 else df[0],
                "first_genotypes": df[start:start+6]}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

def diagnose_map(raw_bytes, fn=""):
    try:
        lines = [l for l in _rt(raw_bytes).splitlines() if l.strip()]
        if not lines:
            return {"error": "Fichier vide"}
        first = _split_line(lines[0])
        is_hdr = first and first[0].lower().lstrip("#") in ("chr","chrom","chromosome","snp","marker","id")
        dl = lines[1:] if is_hdr else lines
        df = _split_line(dl[0])
        is_std = False
        if len(df) >= 4:
            try:
                float(df[2]); int(float(df[3]))
                is_std = True
            except (ValueError, IndexError):
                pass
        sep = "tab" if "\t" in lines[0] else "comma" if "," in lines[0] else "space"
        return {"format": "PLINK standard" if is_std else "variante",
                "n_lines_data": len(dl), "n_columns": len(df),
                "separator": sep, "has_header": is_hdr, "first_line_tokens": df[:6]}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}

def preview_lines(raw_bytes, n=4):
    try:
        return [l for l in _rt(raw_bytes).splitlines() if l.strip()][:n]
    except Exception as e:
        return [f"❌ {e}"]

def repair_ped_streaming(raw_bytes):
    raw = gzip.decompress(raw_bytes) if (len(raw_bytes) >= 2 and raw_bytes[:2] == b"\x1f\x8b") else raw_bytes
    lines_in = raw.decode("utf-8", errors="replace").splitlines()
    def is_allele(t):
        return t in ("A","C","G","T","a","c","g","t","0","N")
    def find_gstart(toks, mn=10):
        for i in range(len(toks) - mn):
            if all(is_allele(t) for t in toks[i:i+mn]):
                return i
        return None
    def extract_breed(nm):
        cl = re.sub(r"\([^)]*\)", "", nm.replace(".CEL","").replace(".cel",""))
        parts = [p for p in cl.split("_") if p]
        if not parts:
            return "UNKNOWN"
        return re.sub(r"[^A-Z0-9]", "_", (parts[1] if parts[0].upper() == "DZA" and len(parts) >= 2 else parts[0]).upper()).strip("_") or "UNKNOWN"
    n_total = n_kept = n_fixed = n_err = 0
    breeds = {}
    out = []
    issues = []
    for line in lines_in:
        if not line.strip():
            continue
        n_total += 1
        toks = line.split()
        if not toks:
            continue
        fid, iid = toks[0], (toks[1] if len(toks) > 1 else toks[0])
        normal = (len(toks) >= 6 and all(toks[j] in ("0","1","-9","1.0","0.0") or toks[j].lstrip("-").replace(".","").isdigit() for j in range(2, 6)))
        if normal and is_allele(toks[6]) and is_allele(toks[7]):
            new = toks; n_kept += 1
        else:
            s = find_gstart(toks[2:])
            if s is None:
                issues.append(f"L{n_total}"); n_err += 1; continue
            s += 2
            new = [fid, iid, "0", "0", "0", "-9"] + toks[s:]
            n_fixed += 1
        b = extract_breed(fid)
        breeds[b] = breeds.get(b, 0) + 1
        out.append("\t".join([b, iid] + new[2:]))
    cleaned = ("\n".join(out) + "\n").encode("utf-8")
    lens = set(len(l.split("\t")) if "\t" in l else len(l.split()) for l in out[:500])
    return cleaned, {"n_total": n_total, "n_kept": n_kept, "n_fixed": n_fixed, "n_errors": n_err,
                     "issues": issues[:10],
                     "breeds": dict(sorted(breeds.items(), key=lambda x: -x[1])),
                     "n_breeds": len(breeds), "line_lengths": sorted(lens),
                     "coherent": len(lens) == 1}

def _parse_call(cell):
    s = str(cell).strip().upper()
    if not s or s in (".","-","0","00","NA","N/A","NAN","NONE","NC","NOCALL","--","?"):
        return ("0", "0")
    for sep in ("/","_","|",":"):
        if sep in s:
            p = [x.strip() for x in s.split(sep)]
            if len(p) == 2 and p[0] and p[1]:
                return (_ca(p[0]), _ca(p[1]))
            return ("0", "0")
    try:
        v = int(float(s))
        return {"0": ("A","A"), "1": ("A","B"), "2": ("B","B")}.get(str(v), ("0","0"))
    except (ValueError, TypeError):
        pass
    if len(s) == 2 and all(c in "ACGT" for c in s):
        return (s[0], s[1])
    if len(s) == 1 and s in "ACGT":
        return (s, s)
    return ("0", "0")

def parse_axiom(raw_bytes, fn=""):
    raw = gzip.decompress(raw_bytes) if (fn.endswith(".gz") or raw_bytes[:2] == b"\x1f\x8b") else raw_bytes
    lines = [l.rstrip("\r\n") for l in raw.decode("utf-8", errors="replace").splitlines()
             if l.strip() and not l.startswith("#")]
    if not lines:
        raise ValueError("Fichier vide")
    def _sp(l):
        return l.split("\t") if "\t" in l else l.split(",") if "," in l else l.split()
    first = _sp(lines[0])
    hdr_kw = {"sample","sample_id","sampleid","sample filename","probeset_id","probe_set_id",
              "probe set id","marker","snp","snp_id","id","axiom_id","probeset"}
    is_hdr = first and first[0].lower() in hdr_kw
    header = _sp(lines[0]) if is_hdr else None
    dl = lines[1:] if is_hdr else lines
    if len(dl) < 2:
        raise ValueError("Pas assez de lignes")
    def looks_call(c):
        cc = str(c).strip().upper()
        if cc in ("AA","AB","BA","BB","A","B","H","N","NC","NOCALL","N/A","0","1","2","-1",".","--","?",""):
            return True
        if len(cc) == 2 and all(x in "ACGT" for x in cc):
            return True
        for sep in ("/","_","|",":"):
            if sep in cc and len(cc) <= 5:
                return True
        try:
            int(float(cc)); return True
        except Exception:
            return False
    sr = _sp(dl[0])[1:]
    nchk = min(len(sr), 30)
    ratio = sum(1 for c in sr[:nchk] if looks_call(c)) / max(nchk, 1)
    if ratio > 0.5:
        snp_ids, cb = [], []
        for l in dl:
            p = _sp(l)
            if len(p) < 2:
                continue
            snp_ids.append(p[0].strip())
            cb.append(p[1:])
        n_samp = len(cb[0]) if cb else 0
        if n_samp == 0:
            raise ValueError("Aucun SNP")
        names = header[1:] if (header and len(header) > 1) else [f"S{i+1:04d}" for i in range(n_samp)]
        names = names[:n_samp]
        for i in range(len(cb)):
            if len(cb[i]) < n_samp:
                cb[i] += ["."] * (n_samp - len(cb[i]))
            elif len(cb[i]) > n_samp:
                cb[i] = cb[i][:n_samp]
        gts = [[_parse_call(cb[j][i]) for j in range(len(snp_ids))] for i in range(n_samp)]
        return names, gts, len(snp_ids)
    else:
        smp, gts = [], []
        for l in dl:
            p = _sp(l)
            if len(p) < 2:
                continue
            smp.append(p[0].strip())
            gts.append([_parse_call(c) for c in p[1:]])
        if not smp:
            raise ValueError("Aucun échantillon")
        c = Counter([len(r) for r in gts]).most_common(1)[0][0]
        for i in range(len(gts)):
            if len(gts[i]) < c:
                gts[i] += [("0","0")] * (c - len(gts[i]))
            elif len(gts[i]) > c:
                gts[i] = gts[i][:c]
        return smp, gts, c

def parse_map(b):
    rows = []
    for l in _rt(b).splitlines():
        if not l.strip() or l.startswith("#"):
            continue
        p = _split_line(l)
        if not p or p[0].lower().lstrip("#") in ("chr","chrom","chromosome","snp","marker","id"):
            continue
        if len(p) >= 4:
            try:
                rows.append({"CHR": str(p[0]), "SNP": p[1],
                             "CM": float(p[2]) if p[2] not in ("0",".","NA","") else 0.0,
                             "BP": int(float(p[3]))})
                continue
            except Exception:
                pass
        if len(p) == 3:
            try:
                rows.append({"CHR": str(p[0]), "SNP": p[1], "CM": 0.0, "BP": int(float(p[2]))})
                continue
            except Exception:
                pass
    if not rows:
        raise ValueError(".map vide")
    df = pd.DataFrame(rows)
    df["CHR"] = _norm_chr(df["CHR"])
    if df["BP"].max() < 10000:
        df["BP"] = df["BP"] * 1_000_000
    return df

def parse_ped(b, n_map=None):
    lines = [l for l in _rt(b).splitlines() if l.strip()]
    if not lines:
        raise ValueError(".ped vide")
    first = _split_line(lines[0])
    is_hdr = first and first[0].lower() in ("fid","sample","sample_id","sampleid","iid","animal","id","family","individual")
    if is_hdr:
        lines = lines[1:]
    if not lines:
        raise ValueError(".ped vide après en-tête")
    fd = _split_line(lines[0])
    is_plink = False
    if len(fd) >= 6:
        try:
            int(fd[2]); int(fd[3]); int(fd[4])
            is_plink = True
        except Exception:
            pass
    if is_plink:
        n_ped = (len(fd) - 6) // 2
        start, id_i, fid_c = 6, 1, 0
    else:
        n_ped = (len(fd) - 1) // 2
        start, id_i, fid_c = 1, 0, None
    if n_ped < 1:
        raise ValueError(f"Colonnes: {len(fd)}")
    n = n_ped if n_map is None else min(n_map, n_ped)
    ec = start + 2 * n
    fids, iids, a2i, rows = [], [], {}, []
    for l in lines:
        p = _split_line(l)
        if len(p) < ec:
            p = p + ["0"] * (ec - len(p))
        fids.append(p[fid_c] if fid_c is not None else "FAM")
        iids.append(p[id_i])
        row = np.full(2 * n, -1, dtype=np.int32)
        for k, a in enumerate(p[start:start + 2 * n]):
            if a not in ("0", ".", "NA", "", "N", "N/N"):
                if a not in a2i:
                    a2i[a] = len(a2i)
                row[k] = a2i[a]
        rows.append(row)
    if not iids:
        raise ValueError("Aucun individu")
    mat = np.stack(rows)
    del rows
    a1, a2 = mat[:, 0::2], mat[:, 1::2]
    miss = (a1 == -1) | (a2 == -1)
    ok = ~miss
    K = len(a2i)
    if K == 0:
        raise ValueError("Aucun allèle")
    cnt = np.zeros((K, n), dtype=np.int32)
    for k in range(K):
        cnt[k] = ((a1 == k) & ok).sum(0) + ((a2 == k) & ok).sum(0)
    i2a = {v: k for k, v in a2i.items()}
    order = np.argsort(-cnt, axis=0, kind="stable")
    major = order[0]
    minor = order[1] if K > 1 else order[0]
    A1 = np.array([i2a[major[j]] if cnt[major[j], j] > 0 else "." for j in range(n)])
    A2 = np.array([i2a[minor[j]] if cnt[minor[j], j] > 0 else "." for j in range(n)])
    gt = ((a1 == minor[None, :]).astype(np.float32) + (a2 == minor[None, :]).astype(np.float32))
    gt[miss] = np.nan
    return gt, pd.DataFrame({"FID": fids, "IID": iids}), A1.tolist(), A2.tolist()

def parse_vcf(b):
    smp, rows, gts_l = [], [], []
    for l in _rt(b).splitlines():
        if l.startswith("#CHROM"):
            smp = l.split("\t")[9:]
        elif l.strip() and not l.startswith("#"):
            p = l.rstrip("\n").split("\t")
            if len(p) >= 10 and "," not in p[4]:
                fmt = p[8].split(":")
                if "GT" not in fmt:
                    continue
                gi = fmt.index("GT")
                gts = np.full(len(smp), np.nan, dtype=np.float32)
                for k, s in enumerate(p[9:9 + len(smp)]):
                    try:
                        al = s.split(":")[gi].replace("|", "/").split("/")
                        if not any(a in (".", "") for a in al):
                            gts[k] = sum(int(a) for a in al)
                    except Exception:
                        pass
                try:
                    bp = int(float(p[1]))
                except Exception:
                    continue
                rows.append({"CHR": str(p[0]),
                             "SNP": p[2] if p[2] not in ("", ".") else f"{p[0]}:{p[1]}",
                             "CM": 0.0, "BP": bp, "A1": p[3], "A2": p[4]})
                gts_l.append(gts)
    if not rows:
        raise ValueError("Aucun variant")
    gt = np.column_stack(gts_l).astype(np.float32)
    for j in range(gt.shape[1]):
        v = gt[:, j][~np.isnan(gt[:, j])]
        if len(v) > 0 and v.mean() / 2.0 > 0.5:
            gt[:, j] = 2.0 - gt[:, j]
            rows[j]["A1"], rows[j]["A2"] = rows[j]["A2"], rows[j]["A1"]
    df = pd.DataFrame(rows)
    df["CHR"] = _norm_chr(df["CHR"])
    return gt, pd.DataFrame({"FID": smp, "IID": smp}), df

def _gff_attr(a, k):
    for p in a.split(";"):
        p = p.strip()
        if p.startswith(k + "="):
            return p[len(k) + 1:]
    return None

def parse_gff3(b):
    genes = []
    for l in _rt(b).splitlines():
        if l.startswith("#") or not l.strip():
            continue
        p = l.split("\t")
        if len(p) < 9 or p[2] not in ("gene", "ncRNA_gene", "pseudogene"):
            continue
        a = p[8]
        nm = None
        if 'gene_name "' in a:
            nm = a.split('gene_name "')[1].split('"')[0]
        elif 'gene_id "' in a:
            nm = a.split('gene_id "')[1].split('"')[0]
        else:
            for k in ("Name", "gene", "gene_name", "ID"):
                nm = _gff_attr(a, k)
                if nm:
                    break
        if not nm:
            nm = "Unknown"
        for pre in ("gene:", "gene-"):
            if nm.startswith(pre):
                nm = nm[len(pre):]
        ch = p[0][3:] if p[0].lower().startswith("chr") else p[0]
        try:
            genes.append({"CHR": str(ch), "START": int(p[3]),
                          "END": int(p[4]), "GENE": nm})
        except Exception:
            continue
    return pd.DataFrame(genes, columns=["CHR","START","END","GENE"]).drop_duplicates().reset_index(drop=True)

@st.cache_data(show_spinner=False)
def load_gff(b):
    return parse_gff3(b)

def load_pheno(b, fn=""):
    raw = gzip.decompress(b) if fn.endswith(".gz") else b
    txt = raw.decode("utf-8", errors="replace")
    sep = "\t" if txt.count("\t") > txt.count(",") else ","
    return pd.read_csv(io.StringIO(txt), sep=sep, engine="python")

def match_pheno(ind_df, pheno_df, mapping_df=None):
    ind = ind_df.copy()
    ind["_k"] = ind["IID"].astype(str)
    if mapping_df is not None:
        p, m = pheno_df.copy(), mapping_df.copy()
        id_c = next((c for c in ["Animal","IID","id","ID"] if c in p.columns), None)
        if id_c is None:
            raise ValueError("Colonne ID absente")
        if id_c != "IID":
            p = p.drop(columns=["IID"], errors="ignore")
        p[id_c] = p[id_c].astype(str)
        map_a = next((c for c in m.columns if c != "IID"), None)
        if map_a is None or "IID" not in m.columns:
            raise ValueError("Mapping: IID + 1 colonne")
        m[map_a] = m[map_a].astype(str)
        m["IID"] = m["IID"].astype(str)
        pm = p.merge(m, left_on=id_c, right_on=map_a, how="left")
        pm["_k"] = pm["IID"].astype(str)
        pm = pm.drop_duplicates("_k")
        out = ind[["_k", "FID", "IID"]].merge(pm.drop(columns=["IID","FID"], errors="ignore"), on="_k", how="left")
        return out.drop(columns="_k"), id_c
    id_c = next((c for c in ["IID","id","ID","sample","Animal","animal"] if c in pheno_df.columns), None)
    if id_c is None:
        raise ValueError("Aucune colonne ID")
    p = pheno_df.copy()
    p["_k"] = p[id_c].astype(str)
    p = p.drop_duplicates("_k")
    out = ind[["_k", "FID", "IID"]].merge(p.drop(columns=[id_c, "FID"], errors="ignore"), on="_k", how="left")
    return out.drop(columns="_k"), id_c

def gen_demo(n_ind=150, n_snp=800, n_pop=8, seed=42, autosomes=None, ars=None):
    """Génère un jeu de démonstration avec 8 populations par défaut."""
    rng = np.random.default_rng(seed)
    if not autosomes or not ars:
        autosomes = [str(i) for i in range(1, 30)]
        ars = {c: 100.0 for c in autosomes}
    pops = [f"POP_{i}" for i in range(1, min(n_pop, 10) + 1)]
    pa = rng.beta(0.6, 0.6, n_snp)
    gt = np.zeros((n_ind, n_snp), dtype=np.float32)
    ir = []
    k = 0
    for pi_, p in enumerate(pops):
        pk = np.clip(pa + rng.normal(0, 0.15, n_snp), 0.02, 0.98)
        n_this = n_ind // len(pops) + (1 if pi_ < n_ind % len(pops) else 0)
        for i in range(n_this):
            gt[k] = (rng.random(n_snp) < pk).astype(np.int8) + (rng.random(n_snp) < pk).astype(np.int8)
            ir.append({"FID": p, "IID": f"{p}_{i+1:03d}"})
            k += 1
    gt[rng.random(gt.shape) < 0.02] = np.nan
    ch = rng.choice(autosomes, n_snp, p=_autw(ars, autosomes))
    bp = np.array([rng.integers(1, int(ars[c] * 1e6)) for c in ch], dtype=np.int64)
    snp = pd.DataFrame({"CHR": ch.astype(str),
                        "SNP": [f"rs{i:07d}" for i in range(n_snp)],
                        "CM": bp / 1e6, "BP": bp, "A1": "A", "A2": "G"})
    order = np.lexsort((bp, snp["CHR"].map(_chk_num).values))
    return gt[:, order], pd.DataFrame(ir), snp.iloc[order].reset_index(drop=True)

def rec_fid(ind):
    df = ind.copy()
    if df["FID"].nunique() <= 1:
        df["FID"] = df["IID"].astype(str).str.split("_").str[0]
    return df

def clean_ped_to_plink(raw_bytes, n_max_snp=None):
    gt, ind, a1, a2 = parse_ped(raw_bytes, n_max_snp)
    n, m = gt.shape
    lines = []
    for i in range(n):
        geno = []
        for j in range(m):
            v = gt[i, j]
            if np.isnan(v):
                geno += ["0", "0"]
            elif v == 0:
                geno += [a1[j], a1[j]]
            elif v == 1:
                geno += [a1[j], a2[j]]
            else:
                geno += [a2[j], a2[j]]
        lines.append("\t".join([str(ind.iloc[i]["FID"]), str(ind.iloc[i]["IID"]),
                                "0", "0", "0", "-9"] + geno))
    return "\n".join(lines) + "\n"

"""
Helixa v25 — PARTIE 2 : Algorithmes
Contient : QC, Shannon, FST, PCA/MDS, KING/GRM, ADMIXTURE, LD/Ne,
           ROH, iHS, Tajima, CSS, Reynolds/UPGMA, GWAS, GBLUP, Meta, Annotation.
"""

# ═══════════════════════════════════════════════════════════════════════════
# QC — Hétérozygotie, MAF, missing, HWE
# ═══════════════════════════════════════════════════════════════════════════
def miss_ind(g):
    return np.isnan(g).mean(axis=1)

def miss_snp(g):
    return np.isnan(g).mean(axis=0)

def maf(g):
    p = np.nanmean(g, axis=0) / 2.0
    return np.minimum(p, 1.0 - p)

def het(g):
    ok = ~np.isnan(g)
    n = ok.sum(1)
    return np.where(n > 0, ((g == 1) & ok).sum(1) / np.maximum(n, 1), np.nan)

def hwe_exact(nh, n0, n2):
    n = nh + n0 + n2
    if n == 0 or (nh == 0 and (n0 == 0 or n2 == 0)):
        return 1.0
    rare = 2 * min(n0, n2) + nh
    mid = (rare * (2 * n - rare)) // (2 * n)
    if mid % 2 != rare % 2:
        mid += 1
    pr = np.zeros(rare + 1)
    pr[mid] = 1.0
    s = 1.0
    ch, cr, cc = mid, (rare - mid) // 2, n - mid - (rare - mid) // 2
    while ch <= rare - 2:
        pr[ch + 2] = pr[ch] * 4 * cr * cc / ((ch + 2) * (ch + 1))
        s += pr[ch + 2]; ch += 2; cr -= 1; cc -= 1
    ch, cr, cc = mid, (rare - mid) // 2, n - mid - (rare - mid) // 2
    while ch >= 2:
        pr[ch - 2] = pr[ch] * ch * (ch - 1) / (4 * (cr + 1) * (cc + 1))
        s += pr[ch - 2]; ch -= 2; cr += 1; cc += 1
    po = pr[nh] if nh < len(pr) else 0.0
    return float(min(pr[pr <= po + 1e-7].sum() / s, 1.0))

@cache_data
def hwe_pvals(g):
    pv = np.full(g.shape[1], np.nan)
    n0 = ((g == 0) & ~np.isnan(g)).sum(0)
    n1 = ((g == 1) & ~np.isnan(g)).sum(0)
    n2 = ((g == 2) & ~np.isnan(g)).sum(0)
    nv = n0 + n1 + n2
    if g.shape[1] <= 20000:
        for j in range(g.shape[1]):
            if nv[j] >= 5:
                pv[j] = hwe_exact(int(n1[j]), int(n0[j]), int(n2[j]))
    else:
        p = (n1 + 2 * n2) / (2.0 * np.where(nv > 0, nv, np.nan))
        with np.errstate(invalid="ignore", divide="ignore"):
            eh = 2 * p * (1 - p) * nv
            ok = (eh >= 5) & np.isfinite(eh)
            chi2 = (np.abs(n1 - eh) - 0.5)**2 / eh
            pv[ok] = stats.chi2.sf(chi2[ok], df=1)
    return pv

@cache_data
def hwe_by_pop(gt, labels, min_n=10):
    labels = np.asarray(labels).astype(str)
    cols = {}
    for p in sorted(np.unique(labels)):
        m = labels == p
        if m.sum() < min_n:
            continue
        g = gt[m]
        ok = ~np.isnan(g)
        n0 = ((g == 0) & ok).sum(0)
        n1 = ((g == 1) & ok).sum(0)
        n2 = ((g == 2) & ok).sum(0)
        pv = np.full(g.shape[1], np.nan)
        for j in range(g.shape[1]):
            if n0[j] + n1[j] + n2[j] >= 5:
                pv[j] = hwe_exact(int(n1[j]), int(n0[j]), int(n2[j]))
        cols[p] = pv
    return pd.DataFrame(cols)

def sync_dims(gt, ind_df, snp_df):
    n = min(gt.shape[0], len(ind_df))
    m = min(gt.shape[1], len(snp_df))
    return gt[:n, :m], ind_df.iloc[:n].reset_index(drop=True), snp_df.iloc[:m].reset_index(drop=True)

def apply_qc(gt, ind_df, snp_df, params, autosomes, keep_autosomes=True, rem_out=True):
    gt, ind_df, snp_df = sync_dims(gt, ind_df, snp_df)
    n0, m0 = gt.shape
    tr = {}
    if keep_autosomes:
        auto = {str(a).upper() for a in autosomes}
        mask = snp_df["CHR"].astype(str).str.upper().str.replace(r"^CHR", "", regex=True).isin(auto).values
        gt = gt[:, mask]; snp_df = snp_df[mask].reset_index(drop=True)
        tr["autosomes"] = int(m0 - gt.shape[1])
    m = gt.shape[1]
    k = miss_snp(gt) <= params["geno"]
    gt = gt[:, k]; snp_df = snp_df[k].reset_index(drop=True)
    tr["geno"] = int(m - gt.shape[1]); m = gt.shape[1]
    k = miss_ind(gt) <= params["mind"]
    gt = gt[k]; ind_df = ind_df[k].reset_index(drop=True)
    tr["mind"] = int(n0 - gt.shape[0])
    mf = maf(gt)
    k = np.isfinite(mf) & (mf >= params["maf"])
    gt = gt[:, k]; snp_df = snp_df[k].reset_index(drop=True)
    tr["maf"] = int(m - gt.shape[1]); m = gt.shape[1]
    if gt.shape[1] == 0:
        raise ValueError("Tous SNPs exclus (MAF)")
    if params.get("hwe_pop"):
        pvd = hwe_by_pop(gt, ind_df["FID"].astype(str).values, int(params.get("hwe_min_n", 10)))
        if pvd.shape[1] == 0:
            raise ValueError("Aucune population pour HWE")
        k = (pvd.values < params["hwe"]).sum(1) < int(params.get("hwe_k", 1))
        tr["hwe_pops_testées"] = int(pvd.shape[1])
    else:
        pv = hwe_pvals(gt)
        k = np.isnan(pv) | (pv >= params["hwe"])
    gt = gt[:, k]; snp_df = snp_df[k].reset_index(drop=True)
    tr["hwe"] = int(m - gt.shape[1])
    if gt.shape[1] == 0:
        raise ValueError("Tous SNPs exclus (HWE)")
    n_pre = int(gt.shape[0])
    if rem_out:
        h = het(gt)
        kp = np.ones(len(h), dtype=bool)
        for f in ind_df["FID"].unique():
            msk = (ind_df["FID"] == f).values
            sub = h[msk]
            if len(sub) >= 5 and np.nanstd(sub) > 1e-9:
                z = (sub - np.nanmean(sub)) / np.nanstd(sub)
                idx = np.where(msk)[0]
                kp[idx[np.abs(z) > params["het_sd"]]] = False
        gt = gt[kp]; ind_df = ind_df[kp].reset_index(drop=True)
        tr["het"] = int(n_pre - len(ind_df))
    gc.collect()
    return gt, ind_df, snp_df, {
        "n_ind_init": int(n0), "n_snp_init": int(m0), "n_ind_pre": n_pre,
        "n_ind_final": int(gt.shape[0]), "n_snp_final": int(gt.shape[1]),
        "excluded_ind": int(n0 - gt.shape[0]), "excluded_snp": int(m0 - gt.shape[1]),
        "trace": tr
    }

# ═══════════════════════════════════════════════════════════════════════════
# DIVERSITÉ — Ho, He, Fis, PIC, Shannon (NOUVEAU)
# ═══════════════════════════════════════════════════════════════════════════
def shannon_entropy(freq_a, freq_b):
    """Shannon index H = -Σ p ln(p) par SNP. Retourne la moyenne par population."""
    p = np.asarray(freq_a, dtype=float)
    q = np.asarray(freq_b, dtype=float)
    mask = (p > 0) & (q > 0) & np.isfinite(p) & np.isfinite(q)
    if mask.sum() == 0:
        return 0.0
    H = -(p[mask] * np.log(p[mask]) + q[mask] * np.log(q[mask]))
    return float(np.mean(H))

@cache_data
def compute_diversity(gt, labels):
    """Diversité par population avec Fis corrigé et Shannon index."""
    labels = np.asarray(labels).astype(str)
    rows = []
    for p in np.unique(labels):
        sub = gt[labels == p]
        if sub.shape[0] < 3:
            continue
        ok = ~np.isnan(sub)
        n = ok.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            freq = np.where(n > 0, np.nansum(sub, 0) / (2 * n), np.nan)
            ho_snp = np.where(n > 0, ((sub == 1) & ok).sum(0) / n, np.nan)
        v = np.isfinite(freq)
        if not v.any():
            continue
        f = freq[v]
        q = 1 - f
        he_snp = 2 * f * q
        ho_snp_v = ho_snp[v]
        he = float(np.mean(he_snp))
        ho = float(np.nanmean(ho_snp_v))
        pic = float(np.mean(1 - (f**2 + q**2) - 2 * (f**2) * (q**2)))
        # Fis par SNP moyen
        with np.errstate(invalid="ignore", divide="ignore"):
            fis_snp = 1.0 - ho_snp_v / he_snp
        fis = float(np.nanmean(fis_snp[np.isfinite(fis_snp)])) if np.isfinite(fis_snp).any() else 0.0
        # Shannon
        shannon = shannon_entropy(f, q)
        rows.append({
            "Population": p, "N": int(sub.shape[0]),
            "H_Observee (Ho)": round(ho, 4),
            "H_Attendue (He)": round(he, 4),
            "Fis (Consanguinité)": round(fis, 4),
            "PIC": round(pic, 4),
            "Shannon_H": round(shannon, 4),
            "MAF_moyenne": round(float(np.mean(np.minimum(f, q))), 4),
            "SNPs_Polymorphes": int(((f > 0) & (f < 1)).sum())
        })
    return pd.DataFrame(rows)

# ═══════════════════════════════════════════════════════════════════════════
# FST — Weir & Cockerham (1984)
# ═══════════════════════════════════════════════════════════════════════════
def _wc_abc(gt, labels, min_n=2):
    labels = np.asarray(labels).astype(str)
    pops = np.unique(labels)
    m = gt.shape[1]
    n = np.zeros((len(pops), m))
    p = np.zeros_like(n)
    h = np.zeros_like(n)
    for k, pop in enumerate(pops):
        g = gt[labels == pop]
        ok = ~np.isnan(g)
        nn = ok.sum(0).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            pk = np.where(nn > 0, np.nansum(g, 0) / (2 * nn), 0.0)
            hk = np.where(nn > 0, ((g == 1) & ok).sum(0) / nn, 0.0)
        use = nn >= min_n
        n[k] = np.where(use, nn, 0.0)
        p[k] = np.where(use, pk, 0.0)
        h[k] = np.where(use, hk, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (n > 0).sum(0).astype(float)
        nsum = n.sum(0)
        nbar = nsum / r
        pbar = (n * p).sum(0) / nsum
        s2 = (n * (p - pbar)**2).sum(0) / (nbar * (r - 1))
        hbar = (n * h).sum(0) / nsum
        nc = (r * nbar - (n**2).sum(0) / (r * nbar)) / (r - 1)
        a = (nbar / nc) * (s2 - (1.0 / (nbar - 1)) * (pbar * (1 - pbar) - (r - 1) / r * s2 - hbar / 4))
        b = (nbar / (nbar - 1)) * (pbar * (1 - pbar) - (r - 1) / r * s2 - (2 * nbar - 1) / (4 * nbar) * hbar)
        den = a + b + hbar / 2.0
    valid = (r >= 2) & (nbar > 1) & (nc > 0) & np.isfinite(den) & np.isfinite(a)
    return np.where(valid, a, np.nan), np.where(valid, b, np.nan), np.where(valid, hbar / 2.0, np.nan)

def _wc_components(gt, labels, min_n=2):
    a, b, c = _wc_abc(gt, labels, min_n)
    return a, a + b + c

@cache_data
def fst_snp_wc(gt, labels):
    a, den = _wc_components(gt, labels)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = a / den
    return np.where(np.isfinite(f) & (den > 1e-9), np.clip(f, 0, None), np.nan)

def fst_global_wc(gt, labels):
    a, den = _wc_components(gt, labels)
    ok = np.isfinite(a) & np.isfinite(den)
    return float(max(0.0, a[ok].sum() / den[ok].sum())) if ok.any() and den[ok].sum() > 0 else np.nan

# ═══════════════════════════════════════════════════════════════════════════
# PCA, MDS
# ═══════════════════════════════════════════════════════════════════════════
@cache_data
def pca_analysis(gt, nc=10):
    X = impute_mean(gt)
    X = X - X.mean(0)
    n = min(nc, X.shape[0] - 1, X.shape[1])
    p = PCA(n_components=n)
    return p.fit_transform(X), p.explained_variance_ratio_ * 100.0

@cache_data
def mds_analysis(gt, nc=5):
    X = impute_mean(gt)
    n = X.shape[0]
    D = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        D[i] = np.abs(X - X[i]).sum(1) / X.shape[1]
    kw = dict(n_components=nc, random_state=42, n_init=1, max_iter=300)
    try:
        return SklearnMDS(dissimilarity="precomputed", normalized_stress=False, **kw).fit_transform(D)
    except Exception:
        return SklearnMDS(metric="precomputed", **kw).fit_transform(D)

# ═══════════════════════════════════════════════════════════════════════════
# KING, GRM
# ═══════════════════════════════════════════════════════════════════════════
@cache_data
def king_mat(gt):
    ok = ~np.isnan(gt)
    H = ((gt == 1) & ok).astype(np.float32)
    G0 = ((gt == 0) & ok).astype(np.float32)
    G2 = ((gt == 2) & ok).astype(np.float32)
    h = H.sum(1).astype(np.float64)
    BH = H @ H.T
    ibs0 = G0 @ G2.T + G2 @ G0.T
    d = h[:, None] + h[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        K = (BH - 2 * ibs0) / d
    K[~np.isfinite(K)] = 0.0
    np.fill_diagonal(K, 0.5)
    return K

@cache_data
def grm_vanraden(gt):
    X = impute_mean(gt)
    p = X.mean(0) / 2.0
    Z = X - 2 * p
    den = 2 * np.sum(p * (1 - p))
    if den <= 0:
        return np.eye(gt.shape[0])
    return ((Z @ Z.T) / den).astype(np.float64)

# ═══════════════════════════════════════════════════════════════════════════
# ADMIXTURE / NMF
# ═══════════════════════════════════════════════════════════════════════════
def _build_plink_tmp(gt, ind_df, snp_df, prefix):
    n, m = gt.shape
    nb = (n + 3) // 4
    code = np.full(gt.shape, 0b01, dtype=np.uint8)
    code[gt == 0] = 0b11
    code[gt == 1] = 0b10
    code[gt == 2] = 0b00
    code = np.vstack([code, np.zeros((nb * 4 - n, m), dtype=np.uint8)]).reshape(nb, 4, m)
    packed = code[:, 0, :] | (code[:, 1, :] << 2) | (code[:, 2, :] << 4) | (code[:, 3, :] << 6)
    with open(f"{prefix}.bed", "wb") as f:
        f.write(bytes([0x6C, 0x1B, 0x01]))
        f.write(np.ascontiguousarray(packed.T).tobytes())
    a1 = snp_df["A1"].astype(str).values[:m] if "A1" in snp_df.columns else np.array(["A"] * m)
    a2 = snp_df["A2"].astype(str).values[:m] if "A2" in snp_df.columns else np.array(["G"] * m)
    clean = lambda a: np.where(np.isin(a, ["", ".", "nan", "None"]), "0", a)
    pd.DataFrame({"c": snp_df["CHR"].values[:m], "s": snp_df["SNP"].values[:m],
                  "cm": snp_df["CM"].values[:m] if "CM" in snp_df.columns else 0,
                  "bp": snp_df["BP"].astype(int).values[:m],
                  "a1": clean(a1), "a2": clean(a2)}).to_csv(
        f"{prefix}.bim", sep="\t", header=False, index=False)
    with open(f"{prefix}.fam", "w") as f:
        for _, r in ind_df.iterrows():
            f.write(f"{r['FID']}\t{r['IID']}\t0\t0\t0\t-9\n")

@cache_data
def admixture_real_or_nmf(gt, ind_df, snp_df, K=3, seed=42):
    if HAS_ADMIXTURE and gt.shape[1] >= 100:
        try:
            with tempfile.TemporaryDirectory() as td:
                pre = os.path.join(td, "adm")
                _build_plink_tmp(gt, ind_df, snp_df, pre)
                cmd = ["admixture", "--cv", str(K), f"{pre}.bed", str(K)]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                qfile = f"{pre}.{K}.Q"
                if os.path.exists(qfile):
                    Q = np.loadtxt(qfile)
                    m = re.search(r"CV error \(K=\d+\):\s*([\d.]+)", r.stdout)
                    cv_err = float(m.group(1)) if m else np.nan
                    s = Q.sum(1, keepdims=True)
                    s[s == 0] = 1.0
                    return Q / s, {"method": "ADMIXTURE", "K": K, "cv_error": cv_err}
        except Exception:
            pass
    m = NMF(n_components=K, init="nndsvda", random_state=seed, max_iter=500)
    W = m.fit_transform(np.clip(impute_mean(gt), 0.0, 2.0))
    s = W.sum(1, keepdims=True)
    s[s == 0] = 1.0
    X = np.clip(impute_mean(gt), 0.0, 2.0)
    rmse = float(np.sqrt(np.mean((X - W @ m.components_)**2)))
    return W / s, {"method": "NMF (fallback)", "K": K, "rmse": rmse}

@cache_data
def choose_best_k(gt, ind_df, snp_df, k_min=2, k_max=8, seed=42):
    rows = []
    if HAS_ADMIXTURE and gt.shape[1] >= 100:
        with tempfile.TemporaryDirectory() as td:
            pre = os.path.join(td, "adm")
            _build_plink_tmp(gt, ind_df, snp_df, pre)
            for k in range(k_min, k_max + 1):
                try:
                    cmd = ["admixture", "--cv", str(k), f"{pre}.bed", str(k)]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                    m = re.search(r"CV error \(K=\d+\):\s*([\d.]+)", r.stdout)
                    if m:
                        rows.append({"K": k, "CV_error": float(m.group(1)), "method": "ADMIXTURE"})
                except Exception:
                    continue
    if not rows:
        X = np.clip(impute_mean(gt), 0.0, 2.0)
        for k in range(k_min, k_max + 1):
            m = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=400)
            W = m.fit_transform(X)
            rec_err = float(np.sqrt(np.mean((X - W @ m.components_)**2)))
            rows.append({"K": k, "CV_error": rec_err, "method": "NMF (approx)"})
    return pd.DataFrame(rows)

# ═══════════════════════════════════════════════════════════════════════════
# LD — pruning, decay
# ═══════════════════════════════════════════════════════════════════════════
@cache_data
def ld_pruning(gt, chrs, w=50, step=5, r2=0.2):
    n = gt.shape[1]
    keep = np.ones(n, dtype=bool)
    if n < 3:
        return keep
    chrs = np.asarray(chrs).astype(str)
    X = _std_geno(gt).astype(np.float32)
    N = X.shape[0]
    for c in pd.unique(chrs):
        idx = np.where(chrs == c)[0]
        for s in range(0, len(idx), step):
            win = idx[s:s + w]
            win = win[keep[win]]
            if len(win) < 2:
                continue
            R2 = ((X[:, win].T @ X[:, win]) / N)**2
            for a in range(len(win) - 1):
                if not keep[win[a]]:
                    continue
                hits = np.where(R2[a, a + 1:] > r2)[0] + a + 1
                keep[win[hits]] = False
    return keep

def _pair_r2(X, bp, chrs, win=100, max_bp=None):
    n = X.shape[1]
    N = X.shape[0]
    D, R = [], []
    for i in range(n - 1):
        j1 = min(i + 1 + win, n)
        same = chrs[i + 1:j1] == chrs[i]
        if not same.any():
            continue
        d = np.abs(bp[i + 1:j1] - bp[i])
        ok = same & (d > 0)
        if max_bp is not None:
            ok &= (d <= max_bp)
        if ok.any():
            r = (X[:, i + 1:j1][:, ok].T @ X[:, i]) / N
            D.append(d[ok])
            R.append(r.astype(np.float64)**2)
    return (np.concatenate(D), np.concatenate(R)) if D else (np.array([]), np.array([]))

def _sorted_snps(gt, snp_df):
    s = snp_df.reset_index(drop=True).copy()
    s["CHR"] = s["CHR"].astype(str)
    s["BP"] = s["BP"].astype(float)
    order = np.lexsort((s["BP"].values, s["CHR"].map(_chk_num).values))
    return gt[:, order], s.iloc[order].reset_index(drop=True)

@cache_data
def ld_decay(gt, snp_df, max_kb=1000, max_snp=20000):
    if gt.shape[1] < 10:
        return pd.DataFrame(columns=["dist_kb","r2","count"])
    gt, s = _sorted_snps(gt, snp_df)
    idx = _sample_blocks(gt.shape[1], max_snp)
    gt = gt[:, idx]
    s = s.iloc[idx].reset_index(drop=True)
    X = _std_geno(gt)
    dist, r2 = _pair_r2(X, s["BP"].values, s["CHR"].values, 100, max_kb * 1000)
    if len(dist) == 0:
        return pd.DataFrame(columns=["dist_kb","r2","count"])
    df = pd.DataFrame({"dist_kb": dist / 1000.0, "r2": r2})
    df["bin"] = pd.cut(df["dist_kb"], bins=np.linspace(0, max_kb, 30),
                       labels=False, include_lowest=True)
    return df.groupby("bin").agg(dist_kb=("dist_kb","mean"),
                                 r2=("r2","mean"),
                                 count=("r2","count")).dropna().sort_values("dist_kb").reset_index(drop=True)

# ═══════════════════════════════════════════════════════════════════════════
# Ne — SNeP + fallback LD-Ne
# ═══════════════════════════════════════════════════════════════════════════
@cache_data
def ne_snep_or_fallback(gt, snp_df, pop_name="POP"):
    if HAS_SNEP and gt.shape[1] >= 100:
        try:
            with tempfile.TemporaryDirectory() as td:
                pre = os.path.join(td, "ne")
                _build_plink_tmp(gt, pd.DataFrame({
                    "FID": [pop_name] * gt.shape[0],
                    "IID": [f"i{i}" for i in range(gt.shape[0])]
                }), snp_df, pre)
                out = os.path.join(td, "ne_out.txt")
                snep_bin = shutil.which("snep") or shutil.which("sNeP")
                cmd = [snep_bin, f"{pre}.bed", "--out", out, "--maf", "0.05"]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if os.path.exists(out):
                    df = pd.read_csv(out, sep="\t")
                    if "Ne" in df.columns and "nGen" in df.columns:
                        return df.rename(columns={"nGen": "GenAgo", "Ne": "Ne"})[["GenAgo","Ne"]], \
                               {"method": "SNeP"}
        except Exception:
            pass
    N = gt.shape[0]
    if N < 5 or gt.shape[1] < 20:
        return pd.DataFrame({"GenAgo": [], "Ne": []}), {"method": "—"}
    gt_s, s = _sorted_snps(gt, snp_df)
    idx = _sample_blocks(gt_s.shape[1], 10000)
    gt_s = gt_s[:, idx]
    s = s.iloc[idx].reset_index(drop=True)
    X = _std_geno(gt_s)
    d, r2 = _pair_r2(X, s["BP"].values, s["CHR"].values, 50, 50e6)
    d = d / 1e6
    m = (d >= 0.001) & (d <= 50)
    if m.sum() < 20:
        return pd.DataFrame({"GenAgo": [], "Ne": []}), {"method": "—"}
    d, r2 = d[m], r2[m]
    bins = np.logspace(np.log10(d.min()), np.log10(d.max()), 20)
    rows = []
    for k in range(len(bins) - 1):
        sel = (d >= bins[k]) & (d < bins[k + 1])
        if sel.sum() >= 10:
            rows.append((np.sqrt(bins[k] * bins[k + 1]), r2[sel].mean()))
    if len(rows) < 3:
        return pd.DataFrame({"GenAgo": [], "Ne": []}), {"method": "—"}
    dm, rm = np.array(rows).T
    c = dm * 0.01
    r2a = np.clip(rm - 1.0 / N, 1e-6, 0.999)
    ne = (1.0 / r2a - 1.0) / (4.0 * c)
    t = 1.0 / (2.0 * c)
    df = pd.DataFrame({"GenAgo": t, "Ne": ne}).replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["Ne"] > 0].sort_values("GenAgo").reset_index(drop=True)
    if len(df) > 3:
        df["Ne"] = df["Ne"].rolling(3, center=True, min_periods=1).mean()
    return df, {"method": "LD-Ne (fallback, 1cM/Mb)"}

@cache_data
def ne_all_populations(gt, snp_df, labels):
    """Ne pour CHAQUE population (8 populations)."""
    labels = np.asarray(labels).astype(str)
    results = {}
    for pop in sorted(np.unique(labels)):
        mask = labels == pop
        if mask.sum() < 10:
            continue
        df_ne, meta = ne_snep_or_fallback(gt[mask], snp_df, pop_name=pop)
        results[pop] = {"Ne_df": df_ne, "meta": meta, "n_ind": int(mask.sum())}
    return results

# ═══════════════════════════════════════════════════════════════════════════
# ROH
# ═══════════════════════════════════════════════════════════════════════════
@cache_data
def detect_roh(gt, chrs, bps, autosomes_sizes, min_snps=30, min_kb=500.0):
    chrs = np.asarray(chrs).astype(str)
    bps = np.asarray(bps, dtype=np.int64)
    n_ind = gt.shape[0]
    rohs = []
    fb = np.zeros(n_ind)
    total_auto_bp = sum(autosomes_sizes.get(c, 0) for c in autosomes_sizes) * 1e6
    for c in pd.unique(chrs):
        idxs = np.where(chrs == c)[0]
        if len(idxs) < min_snps:
            continue
        idxs = idxs[np.argsort(bps[idxs], kind="stable")]
        pos = bps[idxs]
        G = gt[:, idxs]
        for i in range(n_ind):
            bnd = np.concatenate(([-1], np.where(G[i] == 1)[0], [len(idxs)]))
            for a, b in zip(bnd[:-1], bnd[1:]):
                s_, e_ = a + 1, b - 1
                if e_ < s_:
                    continue
                nr = e_ - s_ + 1
                lkb = (pos[e_] - pos[s_]) / 1000.0
                if nr >= min_snps and lkb >= min_kb:
                    rohs.append({"IID_idx": i, "CHR": c,
                                 "start_bp": int(pos[s_]), "end_bp": int(pos[e_]),
                                 "n_snp": int(nr), "length_kb": float(lkb)})
                    fb[i] += pos[e_] - pos[s_]
    cols = ["IID_idx","CHR","start_bp","end_bp","n_snp","length_kb"]
    froh = fb / total_auto_bp if total_auto_bp > 0 else fb
    return pd.DataFrame(rohs, columns=cols), froh

# ═══════════════════════════════════════════════════════════════════════════
# iHS — implémentation EHH (NOUVEAU)
# ═══════════════════════════════════════════════════════════════════════════
def _ehh_decay(haps, core_idx, positions, flank="right", max_bp=1e6):
    """EHH decay depuis un SNP core, dans une direction donnée."""
    n_hap = haps.shape[0]
    core = haps[:, core_idx]
    g0 = np.where(core == 0)[0]
    g1 = np.where(core == 1)[0]
    if len(g0) < 3 or len(g1) < 3:
        return np.array([]), np.array([])
    if flank == "right":
        indices = range(core_idx + 1, haps.shape[1])
    else:
        indices = range(core_idx - 1, -1, -1)
    dists, ehhs = [], []
    for k in indices:
        if abs(positions[k] - positions[core_idx]) > max_bp:
            break
        if flank == "right":
            sub = haps[:, core_idx:k + 1]
        else:
            sub = haps[:, k:core_idx + 1]
        h0 = len(set(map(tuple, sub[g0])))
        h1 = len(set(map(tuple, sub[g1])))
        ehh = (h0 + h1) / (len(g0) + len(g1))
        dists.append(abs(positions[k] - positions[core_idx]))
        ehhs.append(ehh)
    return np.array(dists, dtype=float), np.array(ehhs, dtype=float)

@cache_data
def compute_ihs(gt, snp_df, min_maf=0.05, max_extend_kb=500):
    """
    iHS simplifié basé sur EHH (pseudo-haplotypes).
    Pour données non phasées : génotype 0 → (0,0), 1 → (0,1), 2 → (1,1).
    Standardisation par bins de MAF.
    """
    snp = snp_df.reset_index(drop=True).copy()
    gt_s, snp = _sorted_snps(gt, snp)
    n_ind, n_snp = gt_s.shape
    if n_snp < 20:
        return pd.DataFrame()
    haps = np.zeros((2 * n_ind, n_snp), dtype=np.int8)
    # Pseudo-phase
    gt_clean = np.nan_to_num(gt_s, nan=0)
    haps[0::2] = np.where(gt_clean == 2, 1, 0).astype(np.int8)
    haps[1::2] = np.where(gt_clean >= 1, 1, 0).astype(np.int8)
    maf_arr = maf(gt_s)
    valid_snp = np.where((maf_arr >= min_maf) & (maf_arr <= 1 - min_maf) &
                         np.isfinite(maf_arr))[0]
    results = []
    chr_vals = snp["CHR"].astype(str).values
    bp_vals = snp["BP"].values.astype(float)
    for j in valid_snp:
        chr_j = chr_vals[j]
        same_chr = np.where(chr_vals == chr_j)[0]
        start = max(same_chr.min(), j - 200)
        end = min(same_chr.max() + 1, j + 200)
        loc_idx = np.arange(start, end)
        loc_positions = bp_vals[loc_idx]
        local_core = j - start
        loc_haps = haps[:, loc_idx]
        dr, ehh_r = _ehh_decay(loc_haps, local_core, loc_positions,
                                "right", max_extend_kb * 1000)
        dl, ehh_l = _ehh_decay(loc_haps, local_core, loc_positions,
                                "left", max_extend_kb * 1000)
        if len(dr) < 3 or len(dl) < 3:
            continue
        iHH_r = float(np.trapezoid(ehh_r, dr))
        iHH_l = float(np.trapezoid(ehh_l, dl))
        if iHH_r > 0 and iHH_l > 0:
            ihs = np.log(iHH_r / iHH_l)
            results.append({"SNP": snp["SNP"].iloc[j], "CHR": str(chr_j),
                            "BP": int(bp_vals[j]), "MAF": float(maf_arr[j]),
                            "iHS": float(ihs),
                            "iHH_right": iHH_r, "iHH_left": iHH_l})
    df = pd.DataFrame(results)
    if df.empty:
        return df
    df["MAF_bin"] = pd.cut(df["MAF"], bins=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5],
                          include_lowest=True)
    df["iHS_std"] = df.groupby("MAF_bin", observed=True)["iHS"].transform(
        lambda x: (x - x.mean()) / x.std() if x.std() > 1e-9 else 0.0
    )
    return df.sort_values("iHS_std", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

# ═══════════════════════════════════════════════════════════════════════════
# FST pairwise, fenêtré, outliers
# ═══════════════════════════════════════════════════════════════════════════
@cache_data
def fst_pairwise(gt, labels, use_wc84=True):
    labels = np.asarray(labels).astype(str)
    pops = sorted(np.unique(labels))
    K = len(pops)
    M = np.full((K, K), np.nan)
    np.fill_diagonal(M, 0.0)
    for i in range(K):
        for j in range(i + 1, K):
            mi, mj = labels == pops[i], labels == pops[j]
            if use_wc84:
                v = fst_global_wc(gt[mi | mj], labels[mi | mj])
            else:
                g1, g2 = gt[mi], gt[mj]
                p1 = np.nanmean(g1, 0) / 2.0
                p2 = np.nanmean(g2, 0) / 2.0
                n1 = (~np.isnan(g1)).sum(0)
                n2 = (~np.isnan(g2)).sum(0)
                dn = np.where(n1 + n2 > 0, n1 + n2, np.nan)
                pb = (p1 * n1 + p2 * n2) / dn
                hs = (2 * p1 * (1 - p1) * n1 + 2 * p2 * (1 - p2) * n2) / dn
                ht = 2 * pb * (1 - pb)
                ok = np.isfinite(ht) & np.isfinite(hs)
                v = float(max(0.0, (ht[ok] - hs[ok]).sum() / ht[ok].sum())) \
                    if ok.any() and ht[ok].sum() > 0 else np.nan
            M[i, j] = M[j, i] = v
    return M, pops

@cache_data
def windowed_fst(gt, snp_df, labels, w=50, step=25):
    a, den = _wc_components(gt, labels)
    snp = snp_df.reset_index(drop=True).copy()
    n = min(len(snp), len(a))
    snp = snp.iloc[:n].copy()
    a = a[:n]
    den = den[:n]
    snp["_a"] = a
    snp["_d"] = den
    with np.errstate(invalid="ignore", divide="ignore"):
        snp["FST"] = np.where(np.isfinite(den) & (den > 1e-9), np.clip(a / den, 0, None), np.nan)
    res = []
    for c in snp["CHR"].astype(str).unique():
        sub = snp[snp["CHR"].astype(str) == c].sort_values("BP").reset_index(drop=True)
        if len(sub) < w:
            continue
        A, Dn, F, B, S = (sub["_a"].values, sub["_d"].values, sub["FST"].values,
                          sub["BP"].values, sub["SNP"].values)
        for i in range(0, len(sub) - w + 1, step):
            sl = slice(i, i + w)
            okm = np.isfinite(A[sl]) & np.isfinite(Dn[sl])
            if okm.sum() < 5:
                continue
            dd = Dn[sl][okm].sum()
            if dd <= 1e-9:
                continue
            f_sl = F[sl]
            top = int(np.nanargmax(f_sl)) if np.isfinite(f_sl).any() else 0
            res.append({"CHR": c, "START": int(B[sl].min()), "END": int(B[sl].max()),
                        "MID": int((B[sl].min() + B[sl].max()) / 2),
                        "N_SNP": w,
                        "MEAN_FST": float(max(0.0, A[sl][okm].sum() / dd)),
                        "MAX_FST": float(np.nanmax(f_sl)) if np.isfinite(f_sl).any() else np.nan,
                        "TOP_SNP": S[sl][top]})
    return pd.DataFrame(res, columns=["CHR","START","END","MID","N_SNP","MEAN_FST","MAX_FST","TOP_SNP"])

def _bh(p):
    p = np.asarray(p, dtype=float)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.clip(q, 0, 1)
    return out

@cache_data
def detect_outliers(win_df, z_thr=3.0):
    df = win_df.copy()
    if df.empty:
        df["Z_FST"] = []; df["OUTLIER"] = []; df["FDR"] = []; df["P_FST"] = []
        return df
    mu, sd = df["MEAN_FST"].mean(), df["MEAN_FST"].std()
    df["Z_FST"] = (df["MEAN_FST"] - mu) / sd if sd > 1e-9 else 0.0
    df["P_FST"] = 1.0 - stats.norm.cdf(df["Z_FST"])
    df["FDR"] = _bh(df["P_FST"].values)
    df["OUTLIER"] = (df["Z_FST"] >= z_thr) & (df["FDR"] < 0.05)
    return df.sort_values("MEAN_FST", ascending=False).reset_index(drop=True)

# ═══════════════════════════════════════════════════════════════════════════
# Tajima's D (fenêtré + global par population)
# ═══════════════════════════════════════════════════════════════════════════
@cache_data
def tajimas_window(genos):
    ni, ns = genos.shape
    if ns < 3 or ni < 4:
        return np.nan, 0, np.nan, np.nan
    S = 0
    piv = []
    thv = []
    for j in range(ns):
        col = genos[:, j]
        col = col[~np.isnan(col)]
        if len(col) < 2:
            continue
        p = col.mean() / 2.0
        N = 2 * len(col)
        if 0 < p < 1:
            S += 1
            piv.append(2 * p * (1 - p) * N / (N - 1))
            thv.append(1.0 / np.sum(1.0 / np.arange(1, N)))
    if S == 0 or not piv:
        return np.nan, int(S), np.nan, np.nan
    pi = float(np.sum(piv))
    th = float(np.sum(thv))
    n = ni * 2
    a1 = np.sum(1.0 / np.arange(1, n))
    a2 = np.sum(1.0 / (np.arange(1, n)**2))
    b1 = (n + 1) / (3 * (n - 1))
    b2 = 2 * (n**2 + n + 3) / (9 * n * (n - 1))
    c1 = b1 - 1 / a1
    c2 = b2 - (n + 2) / (a1 * n) + a2 / (a1**2)
    e1 = c1 / a1
    e2 = c2 / (a1**2 + a2)
    den = np.sqrt(e1 * S + e2 * S * (S - 1))
    if den <= 1e-12:
        return np.nan, int(S), pi, th
    return float((pi - S / a1) / den), int(S), pi, th

@cache_data
def tajimas_global_per_pop(gt, labels):
    """Tajima's D global pour chaque population."""
    labels = np.asarray(labels).astype(str)
    rows = []
    for pop in sorted(np.unique(labels)):
        mask = labels == pop
        if mask.sum() < 5:
            continue
        D, S, pi, th = tajimas_window(gt[mask])
        rows.append({"Population": pop, "N_ind": int(mask.sum()),
                     "S": int(S), "Tajima_D": round(D, 4) if np.isfinite(D) else None,
                     "Pi": round(pi, 4) if np.isfinite(pi) else None,
                     "Theta_W": round(th, 4) if np.isfinite(th) else None})
    return pd.DataFrame(rows)

@cache_data
def tajimas_scan(gt, snp_df, w=25, step=10):
    snp = snp_df.copy().reset_index(drop=True)
    n = min(gt.shape[1], len(snp))
    snp = snp.iloc[:n].reset_index(drop=True)
    gt = gt[:, :n]
    res = []
    for c in snp["CHR"].unique():
        idx = np.where(snp["CHR"].values == c)[0]
        if len(idx) < w:
            continue
        idx = idx[np.argsort(snp["BP"].values[idx])]
        for i in range(0, len(idx) - w + 1, step):
            wi = idx[i:i + w]
            D, S, pis, ths = tajimas_window(gt[:, wi])
            bpw = snp["BP"].values[wi]
            span_kb = max((bpw.max() - bpw.min()) / 1000.0, 1e-9)
            if not np.isnan(D):
                res.append({"CHR": str(c), "START": int(bpw.min()), "END": int(bpw.max()),
                            "MID": int((bpw.min() + bpw.max()) / 2), "N_SNP": len(wi),
                            "S": S, "TAJIMA_D": D,
                            "PI_PAR_SNP": pis / len(wi),
                            "THETA_W_PAR_SNP": ths / len(wi),
                            "PI_PAR_KB": pis / span_kb})
    return pd.DataFrame(res, columns=["CHR","START","END","MID","N_SNP","S","TAJIMA_D",
                                       "PI_PAR_SNP","THETA_W_PAR_SNP","PI_PAR_KB"])

# ═══════════════════════════════════════════════════════════════════════════
# CSS (Composite Selection Score)
# ═══════════════════════════════════════════════════════════════════════════
@cache_data
def composite_score(gt, snp_df, labels):
    fst = fst_snp_wc(gt, labels)
    ok = ~np.isnan(gt)
    n = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        hom = np.where(n > 0, (((gt == 0) | (gt == 2)) & ok).sum(0) / n, np.nan)
        mv = np.nanmean(gt, axis=0) / 2.0
    mv = np.minimum(mv, 1 - mv)
    df = snp_df.copy().reset_index(drop=True)
    m = min(len(df), len(fst))
    df = df.iloc[:m].reset_index(drop=True)
    df["FST"] = fst[:m]
    df["HOM"] = hom[:m]
    df["MAF"] = mv[:m]
    def norm(x):
        mu, sd = np.nanmean(x), np.nanstd(x)
        return (x - mu) / sd if sd > 1e-9 else np.zeros_like(x)
    df["Z_FST"] = norm(df["FST"].values)
    df["Z_HOM"] = norm(df["HOM"].values)
    df["CSS"] = np.abs(df["Z_FST"] * df["Z_HOM"])
    return df.sort_values("CSS", ascending=False).reset_index(drop=True)

def top_n_snps(results_df, n=20, gene_ann=None, score_col="CSS"):
    """Renvoie le top-N avec annotation génique (ou 'aucune')."""
    if results_df is None or results_df.empty:
        return pd.DataFrame()
    df = results_df.sort_values(score_col, ascending=False).head(n).copy()
    df["RANK"] = np.arange(1, len(df) + 1)
    if gene_ann is not None and not gene_ann.empty:
        df = df.merge(gene_ann[["SNP", "GENE"]].drop_duplicates("SNP"),
                      on="SNP", how="left")
    else:
        df["GENE"] = "—"
    return df

# ═══════════════════════════════════════════════════════════════════════════
# Reynolds, UPGMA
# ═══════════════════════════════════════════════════════════════════════════
def _reynolds_D(g, labels, pops):
    ph = {p: np.nanmean(g[labels == p], 0) / 2.0 for p in pops}
    K = len(pops)
    D = np.zeros((K, K))
    for i in range(K):
        for j in range(i + 1, K):
            pi_, pj = ph[pops[i]], ph[pops[j]]
            ok = np.isfinite(pi_) & np.isfinite(pj)
            num = np.sum((pi_[ok] - pj[ok])**2)
            dn = np.sum(pi_[ok] * (1 - pj[ok]) + pj[ok] * (1 - pi_[ok]))
            if dn > 0:
                D[i, j] = D[j, i] = -np.log(1.0 - min(num / dn, 0.999999))
    return D

@cache_data
def reynolds(gt, labels):
    labels = np.asarray(labels).astype(str)
    pops = sorted(np.unique(labels))
    return _reynolds_D(gt, labels, pops), pops

@cache_data
def upgma_bootstrap(gt, snp_df, labels, n_boot=100, seed=42):
    labels = np.asarray(labels).astype(str)
    pops = sorted(np.unique(labels))
    K = len(pops)
    n_snp = gt.shape[1]
    if K < 2:
        raise ValueError("Au moins 2 populations requises")
    Do = _reynolds_D(gt, labels, pops)
    Zo = linkage(squareform(Do, checks=False), method="average")
    nl = K
    def clusters(Z):
        cl = {}
        for k, row in enumerate(Z):
            i, j = int(row[0]), int(row[1])
            l = frozenset([i]) if i < nl else cl[i]
            r = frozenset([j]) if j < nl else cl[j]
            cl[nl + k] = frozenset(l | r)
        return cl
    co = clusters(Zo)
    sc = np.zeros(len(Zo))
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        idx = rng.choice(n_snp, n_snp, replace=True)
        Zb = linkage(squareform(_reynolds_D(gt[:, idx], labels, pops), checks=False),
                     method="average")
        cb = set(clusters(Zb).values())
        for k, cl in co.items():
            if cl in cb:
                sc[k - nl] += 1
    supp = (sc / n_boot * 100).round(0)
    tr = to_tree(Zo)
    def nw(node):
        if node.is_leaf():
            return f"{pops[node.id]}"
        l = nw(node.get_left())
        r = nw(node.get_right())
        return f"({l},{r}){int(supp[node.id-nl])}:{node.dist:.4f}" if node.id >= nl else f"({l},{r}):{node.dist:.4f}"
    return {"tree": tr, "Z": Zo, "newick": nw(tr) + ";",
            "support": supp, "D": Do, "pops": pops}

@cache_data
def midpoint_info(D, labels):
    D = np.asarray(D, dtype=float)
    n = len(labels)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    im, jm, md = 0, 1, 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] > md:
                md = D[i, j]; im, jm = i, j
    return {"leaf_i": labels[im], "leaf_j": labels[jm],
            "max_dist": float(md), "midpoint": float(md / 2)}

# ═══════════════════════════════════════════════════════════════════════════
# GWAS — LMM (quantitatif) + GLMM (binaire)
# ═══════════════════════════════════════════════════════════════════════════
def _logistic_irls(X, y, max_iter=25, tol=1e-6):
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-9
        H = (X.T * W) @ X + 1e-8 * np.eye(X.shape[1])
        try:
            step = np.linalg.solve(H, X.T @ (y - mu))
        except np.linalg.LinAlgError:
            return float(beta[-1]), None
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new; break
        beta = beta_new
    eta = np.clip(X @ beta, -30, 30)
    mu = 1.0 / (1.0 + np.exp(-eta))
    W = mu * (1 - mu) + 1e-9
    try:
        cov = np.linalg.inv((X.T * W) @ X + 1e-8 * np.eye(X.shape[1]))
        se = float(np.sqrt(cov[-1, -1]))
    except np.linalg.LinAlgError:
        return float(beta[-1]), None
    return float(beta[-1]), se

def _glmm_irls(X, y, K, max_iter=20, tol=1e-5):
    n = len(y)
    beta = np.zeros(X.shape[1])
    try:
        eig_max = float(np.linalg.eigvalsh(K).max())
    except Exception:
        eig_max = 1.0
    tau2 = 0.2 * max(eig_max, 1.0)
    K_inv_sqrt = None
    try:
        d, U = np.linalg.eigh(K + 1e-6 * np.eye(n))
        d = np.maximum(d, 1e-6)
        K_inv_sqrt = U @ np.diag(1.0 / np.sqrt(1.0 + tau2 * d)) @ U.T
    except Exception:
        pass
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1.0 / (1.0 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-9
        if K_inv_sqrt is not None:
            Xw = K_inv_sqrt @ (X * np.sqrt(W)[:, None])
            yw = K_inv_sqrt @ ((y - mu) * np.sqrt(W))
        else:
            Xw = X * np.sqrt(W)[:, None]
            yw = (y - mu) * np.sqrt(W)
        try:
            step = np.linalg.solve(Xw.T @ Xw + 1e-8 * np.eye(X.shape[1]), Xw.T @ yw)
        except Exception:
            break
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new; break
        beta = beta_new
    eta = np.clip(X @ beta, -30, 30)
    mu = 1.0 / (1.0 + np.exp(-eta))
    W = mu * (1 - mu) + 1e-9
    if K_inv_sqrt is not None:
        Xw = K_inv_sqrt @ (X * np.sqrt(W)[:, None])
    else:
        Xw = X * np.sqrt(W)[:, None]
    try:
        cov = np.linalg.inv(Xw.T @ Xw + 1e-8 * np.eye(X.shape[1]))
        se = float(np.sqrt(cov[-1, -1]))
    except Exception:
        return float(beta[-1]), None
    return float(beta[-1]), se

def _pairwise_core(gt, snp_df, groups, ga, gb, maf_min=0.05,
                    method="allelic", covs=None):
    groups = np.asarray(groups).astype(str)
    mask = np.isin(groups, [ga, gb])
    if mask.sum() < 20:
        raise ValueError(f"<20 individus pour {ga} vs {gb}")
    g = gt[mask]
    y = (groups[mask] == ga).astype(int)
    if (y == 1).sum() < 5 or (y == 0).sum() < 5:
        raise ValueError("Moins de 5 dans une classe")
    snp = snp_df.reset_index(drop=True)
    n = min(g.shape[1], len(snp))
    g = g[:, :n]
    snp = snp.iloc[:n].reset_index(drop=True)
    cv = covs[mask] if covs is not None else None
    gA, gB = g[y == 1], g[y == 0]
    nA = (~np.isnan(gA)).sum(0).astype(float)
    nB = (~np.isnan(gB)).sum(0).astype(float)
    sA = np.nansum(gA, 0)
    sB = np.nansum(gB, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pA = sA / (2 * nA)
        pB = sB / (2 * nB)
        tot = (sA + sB) / (2 * (nA + nB))
        mj = np.minimum(tot, 1 - tot)
        hs = (2 * pA * (1 - pA) * nA + 2 * pB * (1 - pB) * nB) / (nA + nB)
        pb = (pA * nA + pB * nB) / (nA + nB)
        ht = 2 * pb * (1 - pb)
        fv = np.where(ht > 1e-9, np.clip((ht - hs) / ht, 0, None), 0.0)
    valid = (nA >= 5) & (nB >= 5) & np.isfinite(mj) & (mj >= maf_min)
    if method == "allelic":
        a1, a0, b1, b0 = sA, 2 * nA - sA, sB, 2 * nB - sB
        N = a1 + a0 + b1 + b0
        with np.errstate(invalid="ignore", divide="ignore"):
            den = (a1 + a0) * (b1 + b0) * (a1 + b1) * (a0 + b0)
            chi2 = N * (a1 * b0 - a0 * b1)**2 / den
        valid &= np.isfinite(chi2) & (den > 0)
        pv = np.where(valid, stats.chi2.sf(np.where(valid, chi2, 0), 1), np.nan)
    else:
        chi2 = np.full(n, np.nan)
        pv = np.full(n, np.nan)
        for j in np.where(valid)[0]:
            X = np.column_stack([np.ones(len(y))] + ([cv] if cv is not None else []) + [g[:, j]])
            val = ~np.isnan(X).any(1)
            b_, se = _logistic_irls(X[val], y[val])
            if se is None or se <= 0:
                valid[j] = False; continue
            z = b_ / se
            chi2[j] = z**2
            pv[j] = float(2 * stats.norm.sf(abs(z)))
        valid &= np.isfinite(pv)
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return pd.DataFrame()
    df = pd.DataFrame({
        "SNP": snp["SNP"].values[idx], "CHR": snp["CHR"].astype(str).values[idx],
        "BP": snp["BP"].astype(int).values[idx],
        "freq_A": pA[idx].round(4), "freq_B": pB[idx].round(4),
        "delta_freq": (pA - pB)[idx].round(4),
        "MAF": mj[idx].round(4), "chi2": chi2[idx].round(4), "P": pv[idx],
        "FST_snp": fv[idx].round(4),
        "n_A": nA[idx].astype(int), "n_B": nB[idx].astype(int)
    })
    return df.sort_values("P").reset_index(drop=True)

@cache_data
def gwas_pairwise(gt, snp_df, labels, ra, rb, maf_min=0.05, method="allelic", covs=None):
    return _pairwise_core(gt, snp_df, labels, ra, rb, maf_min, method, covs)

@cache_data
def gwas_pairwise_group(gt, snp_df, groups, ga, gb, maf_min=0.05, method="allelic", covs=None):
    return _pairwise_core(gt, snp_df, groups, ga, gb, maf_min, method, covs)

@cache_data
def get_pairs(labels):
    r = sorted(pd.unique(labels).astype(str))
    return r, [(r[i], r[j]) for i in range(len(r)) for j in range(i + 1, len(r))]

def _vc_delta(Y, X0, K):
    n = len(Y)
    d, U = np.linalg.eigh(K)
    d = np.maximum(d, 0)
    Yt = U.T @ Y
    X0t = U.T @ X0
    def nll(dl):
        if dl <= 0:
            return 1e18
        w = 1.0 / np.sqrt(dl * d + 1.0)
        Yw = Yt * w
        Xw = X0t * w[:, None]
        try:
            b, *_ = np.linalg.lstsq(Xw, Yw, rcond=None)
        except Exception:
            return 1e18
        s2 = float(np.sum((Yw - Xw @ b)**2) / n)
        return 1e18 if s2 <= 0 else 0.5 * (n * np.log(s2) + np.sum(np.log(dl * d + 1.0)))
    grid = np.logspace(-3, 3, 30)
    lls = np.array([nll(dl) for dl in grid])
    ib = int(np.argmin(lls))
    try:
        return max(float(minimize_scalar(nll,
                    bounds=(grid[max(0, ib - 1)], grid[min(29, ib + 1)]),
                    method="bounded").x), 1e-6)
    except Exception:
        return max(float(grid[ib]), 1e-6)

_GWAS_COLS = ["SNP_idx","MAF","BETA","SE","T","P"]

@cache_data
def run_gwas(gt, pheno, K, covs, maf_min=0.05, miss_max=0.05,
             use_lmm=True, is_bin=False):
    pheno = np.asarray(pheno, dtype=float)
    valid = np.isfinite(pheno)
    if valid.sum() < 10:
        raise ValueError("<10 individus valides")
    Y = pheno[valid]
    gv = gt[valid]
    n = len(Y)
    miss = np.isnan(gv).mean(0)
    Gi = impute_mean(gv)
    p = Gi.mean(0) / 2.0
    mj = np.minimum(p, 1 - p)
    keep = np.where((miss <= miss_max) & (mj >= maf_min) & (Gi.std(0) > 1e-8))[0]
    if len(keep) == 0:
        return pd.DataFrame(columns=_GWAS_COLS)
    X0 = np.ones((n, 1))
    if covs is not None and np.size(covs) > 0:
        C = np.asarray(covs, dtype=float)[valid]
        C = C[:, np.nanstd(C, 0) > 1e-10]
        X0 = np.column_stack([X0, C])
    if is_bin:
        rows = []
        Kv = K[np.ix_(valid, valid)] if (isinstance(K, np.ndarray) and K.shape[0] == gt.shape[0]) else np.eye(n)
        for j in keep:
            X = np.column_stack([X0, Gi[:, j].astype(float)])
            if use_lmm and covs is not None:
                b_, se = _glmm_irls(X, Y.astype(int), Kv)
            else:
                b_, se = _logistic_irls(X, Y.astype(int))
            if se is None or se <= 0:
                continue
            tv = b_ / se
            rows.append({"SNP_idx": int(j), "MAF": float(mj[j]),
                         "BETA": b_, "SE": se, "T": float(tv),
                         "P": float(2 * stats.norm.sf(abs(tv)))})
        return pd.DataFrame(rows, columns=_GWAS_COLS)
    lmm = use_lmm and isinstance(K, np.ndarray) and K.shape[0] == gt.shape[0]
    if lmm:
        Kv = K[np.ix_(valid, valid)]
        dl = _vc_delta(Y, X0, Kv)
        d, U = np.linalg.eigh(Kv)
        d = np.maximum(d, 0)
        w = 1.0 / np.sqrt(dl * d + 1.0)
        Yt = (U.T @ Y) * w
        X0t = (U.T @ X0) * w[:, None]
    else:
        Yt, X0t, U, w = Y, X0, None, None
    dof = n - X0t.shape[1] - 1
    if dof < 5:
        raise ValueError("Trop peu d'individus")
    Q, _ = np.linalg.qr(X0t)
    Yr = Yt - Q @ (Q.T @ Yt)
    yy = float(Yr @ Yr)
    out = []
    for s in range(0, len(keep), 4000):
        idx = keep[s:s + 4000]
        Gc = Gi[:, idx].astype(np.float64)
        Gt = (U.T @ Gc) * w[:, None] if lmm else Gc
        Gr = Gt - Q @ (Q.T @ Gt)
        gg = (Gr**2).sum(0)
        ok = gg > 1e-10
        gg_s = np.where(ok, gg, 1.0)
        beta = (Gr.T @ Yr) / gg_s
        s2 = np.clip((yy - beta**2 * gg_s) / dof, 1e-300, None)
        se = np.sqrt(s2 / gg_s)
        tv = beta / se
        pv = 2 * t_dist.sf(np.abs(tv), df=dof)
        out.append(pd.DataFrame({"SNP_idx": idx[ok], "MAF": mj[idx][ok],
                                 "BETA": beta[ok], "SE": se[ok],
                                 "T": tv[ok], "P": pv[ok]}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=_GWAS_COLS)

def annotate_gwas(r, snp_df):
    if r.empty:
        return r
    idx = r["SNP_idx"].astype(int).values
    r = r.copy()
    r["SNP"] = snp_df["SNP"].astype(str).values[idx]
    r["CHR"] = snp_df["CHR"].astype(str).values[idx]
    r["BP"] = snp_df["BP"].astype(float).astype(np.int64).values[idx]
    r["CM"] = snp_df["CM"].astype(float).values[idx] if "CM" in snp_df.columns else 0.0
    return r[["SNP_idx","SNP","CHR","BP","CM","MAF","BETA","SE","T","P"]]

def lambda_gc(pvals):
    p = np.asarray(pvals)
    p = p[np.isfinite(p) & (p > 0) & (p <= 1)]
    if len(p) < 10:
        return np.nan
    return float(np.median(stats.chi2.isf(p, df=1)) / stats.chi2.ppf(0.5, df=1))

def postprocess_gwas(r, apply_gc=True):
    if r is None or r.empty:
        return r
    r = r.copy()
    r["FDR"] = _bh(r["P"].values)
    r["log10P"] = -np.log10(r["P"].clip(1e-300, 1))
    if apply_gc:
        lam = lambda_gc(r["P"].values)
        if np.isfinite(lam) and lam > 1.0:
            r["P_GC"] = stats.chi2.sf(stats.chi2.isf(r["P"].clip(1e-300, 1), df=1) / lam, df=1)
            r["log10P_GC"] = -np.log10(r["P_GC"].clip(1e-300, 1))
    return r.sort_values("P").reset_index(drop=True)

def fine_mapping(r, window_mb=1.0, w_prior=0.04):
    if r is None or r.empty:
        return pd.DataFrame()
    d = r[np.isfinite(r["BETA"]) & np.isfinite(r["SE"]) & (r["SE"] > 0)].copy()
    if d.empty:
        return d
    lead = d.sort_values("P").iloc[0]
    reg = d[(d["CHR"].astype(str) == str(lead["CHR"])) &
            ((d["BP"] - lead["BP"]).abs() <= window_mb * 1e6)].copy()
    V = reg["SE"]**2
    z2 = reg["BETA"]**2 / V
    reg["logABF"] = 0.5 * np.log(V / (V + w_prior)) + 0.5 * z2 * w_prior / (V + w_prior)
    reg["ABF"] = np.exp(reg["logABF"] - reg["logABF"].max())
    reg["PIP"] = reg["ABF"] / reg["ABF"].sum()
    reg = reg.sort_values("PIP", ascending=False).reset_index(drop=True)
    reg["CUM_PIP"] = reg["PIP"].cumsum()
    return reg

def run_gblup(gt, pheno, kf=5, ids=None, seed=42):
    pheno = np.asarray(pheno, dtype=float)
    valid = np.isfinite(pheno)
    if valid.sum() < 20:
        raise ValueError("<20 phénotypes")
    Y = pheno[valid]
    n = len(Y)
    kf = max(2, min(kf, n - 1))
    X = impute_mean(gt[valid])
    p = X.mean(0) / 2.0
    Z = X - 2 * p
    G = (Z @ Z.T) / (2 * np.sum(p * (1 - p))) + 1e-5 * np.eye(n)
    d, U = np.linalg.eigh(G)
    d = np.maximum(d, 0)
    mu = Y.mean()
    Yt = U.T @ (Y - mu)
    def ll(h2):
        lam = (1 - h2) / h2
        return -0.5 * (np.sum(np.log(d + lam)) + n * np.log(np.sum(Yt**2 / (d + lam))))
    grid = np.linspace(0.01, 0.99, 50)
    ib = int(np.argmax([ll(h) for h in grid]))
    try:
        h2 = float(minimize_scalar(lambda h: -ll(h),
                    bounds=(grid[max(0, ib - 1)], grid[min(49, ib + 1)]),
                    method="bounded").x)
    except Exception:
        h2 = float(grid[ib])
    lam = (1 - h2) / h2
    gebv = U @ (d / (d + lam) * Yt)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, kf)
    yp = np.zeros(n)
    for te in folds:
        tr = np.setdiff1d(idx, te)
        mtr = Y[tr].mean()
        yp[te] = mtr + G[np.ix_(te, tr)] @ np.linalg.solve(
            G[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Y[tr] - mtr)
    corr = float(np.corrcoef(Y, yp)[0, 1]) if n > 2 else 0.0
    names = np.asarray(ids)[valid] if ids is not None else np.where(valid)[0]
    return pd.DataFrame({"IID": names, "Phenotype": Y, "GEBV": gebv}), \
           {"h2": h2, "corr": corr, "r2": corr**2,
            "rmse": float(np.sqrt(np.mean((Y - yp)**2)))}

# ═══════════════════════════════════════════════════════════════════════════
# Méta-analyse
# ═══════════════════════════════════════════════════════════════════════════
def _merge_res(a, b):
    return a[["SNP", "CHR", "BP", "P"]].rename(columns={"P": "P_race"}).merge(
        b[["SNP", "P"]].rename(columns={"P": "P_group"}), on="SNP", how="inner")

def combine_pvalues_fisher(a, b):
    if a is None or b is None:
        return None
    m = _merge_res(a, b)
    if m.empty:
        return None
    m["P_combined"] = [stats.combine_pvalues(r, method="fisher")[1]
                       for r in m[["P_race", "P_group"]].values]
    m["logP_combined"] = -np.log10(m["P_combined"].clip(1e-300, 1))
    return m.sort_values("P_combined").reset_index(drop=True)

def combine_stouffer(a, b, n_race, n_group):
    if a is None or b is None:
        return None
    m = _merge_res(a, b)
    if m.empty:
        return None
    wr, wg = np.sqrt(n_race), np.sqrt(n_group)
    zr = stats.norm.isf(m["P_race"].clip(1e-300, 1).values / 2)
    zg = stats.norm.isf(m["P_group"].clip(1e-300, 1).values / 2)
    m["P_combined"] = 2 * stats.norm.sf(np.abs((wr * zr + wg * zg) / np.sqrt(wr**2 + wg**2)))
    m["logP_combined"] = -np.log10(m["P_combined"].clip(1e-300, 1))
    return m.sort_values("P_combined").reset_index(drop=True)

@cache_data
def permutation_test_race(gt, snp_df, labels, ra, rb, n_perm=100,
                          seed=42, max_snp=5000, maf_min=0.05):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels).astype(str)
    if len(snp_df) > max_snp:
        idx = np.sort(rng.choice(len(snp_df), max_snp, replace=False))
        snp_df = snp_df.iloc[idx].reset_index(drop=True)
        gt = gt[:, idx]
    original = _pairwise_core(gt, snp_df, labels, ra, rb, maf_min)
    if original.empty:
        return pd.DataFrame(), 1.0, 0, [], 1.0
    n_obs = int((original["P"] < 0.05 / len(original)).sum())
    min_obs = original["P"].min()
    mask = np.isin(labels, [ra, rb])
    lab_sub = labels[mask].copy()
    gt_sub = gt[mask]
    counts, minps = [], []
    for _ in range(n_perm):
        rng.shuffle(lab_sub)
        r = _pairwise_core(gt_sub, snp_df, lab_sub, ra, rb, maf_min)
        counts.append(int((r["P"] < 0.05 / len(r)).sum()) if not r.empty else 0)
        minps.append(float(r["P"].min()) if not r.empty else 1.0)
    return (original,
            float((np.sum(np.array(counts) >= n_obs) + 1) / (n_perm + 1)),
            n_obs, counts,
            float((np.sum(np.array(minps) <= min_obs) + 1) / (n_perm + 1)))

# ═══════════════════════════════════════════════════════════════════════════
# Annotation, VEP, NCBI, UniProt, AlphaFold
# ═══════════════════════════════════════════════════════════════════════════
_SEVERITY = {"HIGH": 4, "MODERATE": 3, "LOW": 2, "MODIFIER": 1}

def traduire_consequence_vep(c):
    c = str(c).lower()
    if any(k in c for k in ("stop_gained", "frameshift", "start_lost", "stop_lost")):
        return "⛔ Exon (Non-sens)"
    if "missense" in c:
        return "🔴 Exon (Faux-sens)"
    if "synonymous" in c:
        return "🟡 Exon (Silencieuse)"
    if "splice" in c:
        return "⚠️ Jonction Exon/Intron"
    if "intron" in c:
        return "🟢 Intron"
    if "3_prime_utr" in c:
        return "🔵 Région 3'UTR"
    if "5_prime_utr" in c:
        return "🔵 Région 5'UTR"
    if "upstream" in c:
        return "🟣 Régulateur (Promoteur)"
    if "downstream" in c:
        return "🟣 Régulateur (Aval)"
    if "regulatory" in c or "tf_binding" in c:
        return "🟣 Région régulatrice"
    return "⚪ Intergénique"

def run_vep_api(items, species, batch=200):
    if not items:
        return pd.DataFrame()
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    results = []
    def _post(url, payload, mapping):
        try:
            r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=90)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 2)))
                r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=90)
            if r.status_code != 200:
                st.warning(f"⚠️ VEP HTTP {r.status_code}")
                return
            for item in r.json():
                sid = mapping.get(item.get("input"), item.get("input", "N/A"))
                if item.get("transcript_consequences"):
                    cons = sorted(item["transcript_consequences"],
                                  key=lambda x: _SEVERITY.get(x.get("impact", "MODIFIER"), 0),
                                  reverse=True)[0]
                    results.append({
                        "SNP": sid,
                        "GENE": cons.get("gene_symbol", cons.get("gene_id", "N/A")),
                        "CONSEQUENCE": ", ".join(cons.get("consequence_terms", ["N/A"])),
                        "IMPACT": cons.get("impact", "N/A"),
                        "AMINO_ACID_CHANGE": cons.get("amino_acids", "N/A"),
                        "SIFT": cons.get("sift_prediction", "N/A"),
                        "POLYPHEN": cons.get("polyphen_prediction", "N/A")
                    })
                elif item.get("regulatory_feature_consequences"):
                    cons = item["regulatory_feature_consequences"][0]
                    results.append({
                        "SNP": sid, "GENE": "Région régulatrice",
                        "CONSEQUENCE": cons.get("consequence_terms", ["N/A"])[0],
                        "IMPACT": "MODIFIER", "AMINO_ACID_CHANGE": "N/A",
                        "SIFT": "N/A", "POLYPHEN": "N/A"
                    })
                else:
                    results.append({
                        "SNP": sid, "GENE": "Intergenic/Non-codant",
                        "CONSEQUENCE": item.get("most_severe_consequence", "N/A"),
                        "IMPACT": "MODIFIER", "AMINO_ACID_CHANGE": "N/A",
                        "SIFT": "N/A", "POLYPHEN": "N/A"
                    })
        except Exception as e:
            st.warning(f"⚠️ VEP : {e}")
    reg = [(s, v) for s, k, v in items if k == "region"]
    ids = [(s, v) for s, k, v in items if k == "id"]
    for i in range(0, len(reg), batch):
        ch = reg[i:i + batch]
        _post(f"https://rest.ensembl.org/vep/{species}/region?regulatory=1",
              {"variants": [v for _, v in ch]}, {v: s for s, v in ch})
        time.sleep(0.4)
    for i in range(0, len(ids), batch):
        ch = ids[i:i + batch]
        _post(f"https://rest.ensembl.org/vep/{species}/id?regulatory=1",
              {"ids": [v for _, v in ch]}, {v: s for s, v in ch})
        time.sleep(0.4)
    return pd.DataFrame(results)

def fetch_ncbi_gene_info(gene_list, taxon):
    results = []
    for gene in gene_list:
        url = f"https://api.ncbi.nlm.nih.gov/datasets/v2/gene/symbol/{quote(str(gene))}/taxon/{taxon}"
        try:
            r = requests.get(url, timeout=30, headers={"Accept": "application/json"})
            reports = (r.json().get("reports") or []) if r.status_code == 200 else []
            gi = (reports[0].get("gene") or {}) if reports else {}
            if not gi:
                results.append({"GENE": gene, "Nom complet": "Non trouvé",
                                "Chromosome": "N/A", "Résumé": "N/A"})
                continue
            summ = gi.get("summary")
            if isinstance(summ, list):
                summ = " ".join(x.get("description", "") for x in summ if isinstance(x, dict))
            results.append({
                "GENE": gene,
                "Nom complet": gi.get("description", "N/A"),
                "Chromosome": (gi.get("chromosomes") or ["N/A"])[0],
                "Résumé": (str(summ)[:200] + "...") if summ else "N/A"
            })
        except Exception as e:
            results.append({"GENE": gene, "Nom complet": "Erreur",
                            "Chromosome": "N/A", "Résumé": str(e)})
        time.sleep(0.4)
    return pd.DataFrame(results)

def fetch_uniprot_id(gene_name, taxon):
    q = f"gene:{gene_name} AND organism_id:{taxon}"
    url = f"https://rest.uniprot.org/uniprotkb/search?query={quote(q)}&format=json&size=1"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code == 200 and r.json().get("results"):
            return r.json()["results"][0].get("primaryAccession")
    except Exception:
        pass
    return None

def fetch_alphafold_pdb(uniprot_id):
    try:
        r = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}", timeout=30)
        if r.status_code == 200:
            recs = r.json()
            rec = next((x for x in recs if x.get("uniprotAccession") == uniprot_id),
                       recs[0] if recs else None)
            if rec and rec.get("pdbUrl"):
                pr = requests.get(rec["pdbUrl"], timeout=30)
                if pr.status_code == 200:
                    return pr.text
    except Exception:
        pass
    return None

def render_3d_structure(pdb_data, style="cartoon", color_scheme="spectrum", highlight_res=None):
    sty = {style: ({"color": "spectrum"} if color_scheme == "spectrum" else {"colorscheme": color_scheme})}
    hl = ""
    if highlight_res and str(highlight_res).strip().isdigit():
        hl = f"viewer.addStyle({{resi: {int(highlight_res)}}}, {{stick: {{colorscheme: 'redCarbon'}}}});"
    html = f"""<div id="viewport" style="width:100%;height:500px;position:relative;"></div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
      let viewer = $3Dmol.createViewer(document.getElementById("viewport"), {{backgroundColor: 'white'}});
      viewer.addModel({json.dumps(pdb_data)}, "pdb");
      viewer.setStyle({{}}, {json.dumps(sty)}); {hl}
      viewer.zoomTo(); viewer.render();
    </script>"""
    components.html(html, height=520)

def annotate_genes(snp_df, gff, wk=50):
    if gff is None or gff.empty:
        return pd.DataFrame()
    w = wk * 1000
    res = []
    gchr = gff["CHR"].astype(str).values
    for _, s in snp_df.iterrows():
        pos = int(s.get("BP", s.get("START", 0)))
        ch = str(s["CHR"])
        ng = gff[(gchr == ch) & (gff["START"] <= pos + w) & (gff["END"] >= pos - w)]
        for _, g in ng.iterrows():
            d = 0 if g["START"] <= pos <= g["END"] else min(abs(g["START"] - pos), abs(g["END"] - pos))
            res.append({"SNP": s.get("SNP", f"{ch}:{pos}"), "CHR": ch,
                        "SNP_POS": pos, "GENE": g["GENE"],
                        "GENE_START": g["START"], "GENE_END": g["END"],
                        "DIST_KB": round(d / 1000.0, 2)})
    return pd.DataFrame(res)

def annotate_genes_cm(snp_df, map_df, gff, window_cm=10, window_kb_fallback=100):
    if gff is None or gff.empty or snp_df is None or len(snp_df) == 0 or map_df is None:
        return pd.DataFrame()
    gff_chr = gff["CHR"].astype(str).values
    map_chr = map_df["CHR"].astype(str).values
    res = []
    for _, s in snp_df.iterrows():
        ch = str(s["CHR"])
        pos = int(s.get("BP", s.get("START", 0)))
        ng = gff[gff_chr == ch]
        if ng.empty:
            continue
        m = map_df[map_chr == ch].sort_values("BP")
        bp_arr = m["BP"].astype(float).values
        cm_arr = m["CM"].astype(float).values
        gs = ng["START"].astype(float).values
        ge = ng["END"].astype(float).values
        has_cm = len(m) >= 2 and float(np.ptp(cm_arr)) > 0
        if has_cm:
            snp_cm = float(np.interp(pos, bp_arr, cm_arr))
            gs_cm = np.interp(gs, bp_arr, cm_arr)
            ge_cm = np.interp(ge, bp_arr, cm_arr)
            d_cm = np.where((gs_cm <= snp_cm) & (snp_cm <= ge_cm), 0.0,
                            np.minimum(np.abs(gs_cm - snp_cm), np.abs(ge_cm - snp_cm)))
            keep = d_cm <= window_cm
            window = f"±{window_cm} cM"
        else:
            d_cm = np.full(len(ng), np.nan)
            keep = (gs <= pos + window_kb_fallback * 1000) & (ge >= pos - window_kb_fallback * 1000)
            window = f"±{window_kb_fallback} kb (pas de cM)"
        d_bp = np.where((gs <= pos) & (pos <= ge), 0.0,
                        np.minimum(np.abs(gs - pos), np.abs(ge - pos)))
        for k in np.where(keep)[0]:
            res.append({"SNP": s.get("SNP", f"{ch}:{pos}"), "CHR": ch,
                        "SNP_POS_BP": pos, "GENE": ng["GENE"].iloc[k],
                        "GENE_START": int(gs[k]), "GENE_END": int(ge[k]),
                        "DIST_KB": round(float(d_bp[k]) / 1000.0, 2),
                        "DIST_CM": None if np.isnan(d_cm[k]) else round(float(d_cm[k]), 3),
                        "WINDOW": window})
    return pd.DataFrame(res)

def run_enrichment(gene_list, gene_sets=None, organism="Human", outdir=None):
    try:
        import gseapy as gp
        genes = list({str(g).strip() for g in gene_list
                     if str(g).strip() and str(g) != "nan"})
        if len(genes) < 3:
            return pd.DataFrame()
        if gene_sets is None:
            gene_sets = ["GO_Biological_Process_2023", "KEGG_2021_Human"]
        enr = gp.enrichr(gene_list=genes, gene_sets=gene_sets,
                        organism=organism, outdir=outdir, cutoff=1.0)
        if enr is None or enr.results is None:
            return pd.DataFrame()
        df = enr.results.copy()
        for old, new in {"Term": "TERM", "Adjusted P-value": "FDR", "P-value": "PVAL",
                         "Overlap": "OVERLAP", "Genes": "GENES"}.items():
            if old in df.columns and new not in df.columns:
                df = df.rename(columns={old: new})
        return df
    except Exception:
        return pd.DataFrame()

  
# ═══════════════════════════════════════════════════════════════════════════
# 🗺️ SNP MAP avant/après pruning (NOUVEAU — demande explicite du prof)
# ═══════════════════════════════════════════════════════════════════════════
def plot_snp_map(snp_df, title, color="#00bfff", height=400):
    """SNP map : x=position (Mb), y=chromosome."""
    if snp_df is None or snp_df.empty:
        return go.Figure()
    df = snp_df.copy()
    df["BP_Mb"] = df["BP"].astype(float) / 1e6
    df["CHR_str"] = df["CHR"].astype(str)
    order = sorted(df["CHR_str"].unique(), key=_chk_num)
    fig = px.scatter(df, x="BP_Mb", y="CHR_str",
                     color_discrete_sequence=[color],
                     category_orders={"CHR_str": order},
                     labels={"BP_Mb": "Position (Mb)", "CHR_str": "Chromosome"},
                     title=title, opacity=0.7)
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(height=height, template="plotly_dark",
                      margin=dict(l=20, r=20, t=40, b=20),
                      showlegend=False)
    return fig

def plot_snp_map_before_after(snp_before, snp_after):
    """Deux panneaux côte à côte : avant vs après pruning."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["🔴 Avant pruning (N=" + str(len(snp_before)) + ")",
                                        "🟢 Après pruning (N=" + str(len(snp_after)) + ")"],
                        shared_yaxes=True)
    def _add(snp, col, color):
        df = snp.copy()
        df["BP_Mb"] = df["BP"].astype(float) / 1e6
        df["CHR_str"] = df["CHR"].astype(str)
        order = sorted(df["CHR_str"].unique(), key=_chk_num)
        y_map = {c: i for i, c in enumerate(order)}
        df["Y"] = df["CHR_str"].map(y_map)
        fig.add_trace(go.Scattergl(x=df["BP_Mb"], y=df["Y"], mode="markers",
                                    marker=dict(size=3, color=color, opacity=0.6),
                                    showlegend=False,
                                    text=df["CHR_str"], hoverinfo="x+y"),
                      row=1, col=col)
        fig.update_yaxes(tickvals=list(y_map.values()), ticktext=order,
                        title_text="Chromosome", row=1, col=col)
        fig.update_xaxes(title_text="Position (Mb)", row=1, col=col)
    _add(snp_before, 1, "#ff4d6d")
    _add(snp_after, 2, "#06d6a0")
    fig.update_layout(height=520, template="plotly_dark",
                      title_text="🗺️ SNP map — Avant vs Après pruning (LD)",
                      margin=dict(l=40, r=20, t=60, b=30))
    return fig

def plot_snp_density(snp_df, bin_mb=1.0):
    """Densité de SNP par Mb et par chromosome."""
    if snp_df is None or snp_df.empty:
        return go.Figure()
    df = snp_df.copy()
    df["CHR_str"] = df["CHR"].astype(str)
    df["BP_Mb"] = df["BP"].astype(float) / 1e6
    df["bin"] = (df["BP_Mb"] / bin_mb).astype(int) * bin_mb
    grp = df.groupby(["CHR_str", "bin"]).size().reset_index(name="n_snps")
    fig = px.bar(grp, x="bin", y="n_snps", facet_row=None,
                 color="CHR_str", labels={"bin": "Position (Mb)", "n_snps": "SNP/Mb"},
                 title="Densité de SNP par Mb")
    fig.update_layout(height=400, template="plotly_dark", showlegend=False)
    return fig

# ═══════════════════════════════════════════════════════════════════════════
# QC plots
# ═══════════════════════════════════════════════════════════════════════════
def plot_qc_hist(gt, ind_df):
    mi = miss_ind(gt)
    hs = het(gt)
    fig = make_subplots(rows=1, cols=2, subplot_titles=["Missing rate / ind",
                                                         "Hétérozygotie observée"])
    fig.add_trace(go.Histogram(x=mi, marker_color="#8a2be2", name="Missing"), row=1, col=1)
    fig.add_trace(go.Histogram(x=hs, marker_color="#00bfff", name="Ho"), row=1, col=2)
    fig.update_layout(height=320, template="plotly_dark", showlegend=False,
                      margin=dict(l=20, r=20, t=40, b=20))
    return fig

def plot_maf_hist(gt):
    mf = maf(gt)
    fig = px.histogram(x=mf, nbins=40, labels={"x": "MAF"},
                       title="Distribution MAF", color_discrete_sequence=["#ff69b4"])
    fig.update_layout(height=300, template="plotly_dark")
    return fig

# ═══════════════════════════════════════════════════════════════════════════
# PCA / MDS / ADMIXTURE / UPGMA
# ═══════════════════════════════════════════════════════════════════════════
def plot_pca(pcs, var, labels, title="PCA"):
    if pcs.shape[0] < 2:
        return go.Figure()
    df = pd.DataFrame({
        "PC1": pcs[:, 0], "PC2": pcs[:, 1] if pcs.shape[1] > 1 else np.zeros(len(pcs)),
        "Group": labels
    })
    fig = px.scatter(df, x="PC1", y="PC2", color="Group",
                     title=f"{title} — PC1 ({var[0]:.1f}%) vs PC2 ({var[1]:.1f}%)",
                     color_discrete_sequence=px.colors.qualitative.Bold)
    fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white")))
    fig.update_layout(height=500, template="plotly_dark")
    return fig

def plot_pca_variance(var):
    fig = px.bar(x=[f"PC{i+1}" for i in range(len(var))], y=var,
                 labels={"x": "Composante", "y": "% variance"},
                 title="Variance expliquée", color_discrete_sequence=["#8a2be2"])
    fig.update_layout(height=300, template="plotly_dark")
    return fig

def plot_mds(coords, labels):
    if coords.shape[0] < 2:
        return go.Figure()
    df = pd.DataFrame({"MDS1": coords[:, 0],
                       "MDS2": coords[:, 1] if coords.shape[1] > 1 else np.zeros(len(coords)),
                       "Group": labels})
    fig = px.scatter(df, x="MDS1", y="MDS2", color="Group",
                     title="MDS (distance Manhattan)",
                     color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=500, template="plotly_dark")
    return fig

def plot_admixture(Q, labels, K, title=None):
    df = pd.DataFrame(Q, columns=[f"K{i+1}" for i in range(K)])
    df["Sample"] = [f"S{i+1}" for i in range(len(Q))]
    df["Group"] = labels
    df = df.sort_values("Group").reset_index(drop=True)
    fig = go.Figure()
    cmap = px.colors.qualitative.Alphabet + px.colors.qualitative.Dark24
    for k in range(K):
        fig.add_trace(go.Bar(x=df["Sample"], y=df[f"K{k+1}"],
                            name=f"K{k+1}",
                            marker_color=cmap[k % len(cmap)]))
    fig.update_layout(barmode="stack", height=500, template="plotly_dark",
                     title=title or f"ADMIXTURE K={K}",
                     xaxis=dict(showticklabels=False))
    return fig

def plot_structure_dendrogram(upgma_result):
    Z = upgma_result["Z"]
    pops = upgma_result["pops"]
    fig = go.Figure()
    dendro = dendrogram(Z, no_plot=True, labels=pops)
    icoord = np.array(dendro["icoord"])
    dcoord = np.array(dendro["dcoord"])
    for xi, yi in zip(icoord, dcoord):
        fig.add_trace(go.Scatter(x=xi, y=yi, mode="lines",
                                 line=dict(color="#00bfff", width=2),
                                 showlegend=False, hoverinfo="skip"))
    fig.update_layout(height=450, template="plotly_dark",
                     title="UPGMA (Reynolds) — 100 bootstraps",
                     xaxis=dict(showticklabels=False),
                     yaxis_title="Distance de Reynolds")
    return fig

# ═══════════════════════════════════════════════════════════════════════════
# LD decay + Ne
# ═══════════════════════════════════════════════════════════════════════════
def plot_ld_decay(ld_df):
    if ld_df is None or ld_df.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ld_df["dist_kb"], y=ld_df["r2"],
                             mode="lines+markers",
                             line=dict(color="#8a2be2", width=3),
                             marker=dict(size=6),
                             name="r² moyen"))
    fig.update_layout(height=400, template="plotly_dark",
                     title="Déséquilibre de liaison (LD decay)",
                     xaxis_title="Distance (kb)", yaxis_title="r² moyen")
    return fig

def plot_ne_curves(ne_results):
    """Ne pour chaque population (8 courbes) - Version corrigée sans les artefacts récents."""
    fig = go.Figure()
    cmap = px.colors.qualitative.Bold
    for i, (pop, res) in enumerate(ne_results.items()):
        df = res.get("Ne_df")
        if df is None or df.empty:
            continue
        
        # On ignore les 100 premières générations (artefacts mathématiques)
        df_clean = df[df["GenAgo"] > 100].copy()
        
        fig.add_trace(go.Scatter(x=df_clean["GenAgo"], y=df_clean["Ne"],
                                 mode="lines+markers",
                                 name=f"{pop} (n={res.get('n_ind',0)})",
                                 line=dict(color=cmap[i % len(cmap)], width=2)))
                                 
    fig.update_layout(height=450, template="plotly_dark",
                     title="Ne par population — 8 populations algériennes",
                     xaxis_title="Générations passées",
                     yaxis_title="Ne (taille efficace)",
                     yaxis_type="log") # Échelle logarithmique pour bien voir les différences
    return fig

# ═══════════════════════════════════════════════════════════════════════════
# ROH
# ═══════════════════════════════════════════════════════════════════════════
def plot_froh(froh, ids):
    fig = px.bar(x=ids, y=froh, labels={"x": "Individu", "y": "FROH"},
                 title="FROH par individu (fraction du génome en ROH)",
                 color_discrete_sequence=["#00bfff"])
    fig.update_layout(height=400, template="plotly_dark",
                     xaxis=dict(showticklabels=False))
    return fig

# ═══════════════════════════════════════════════════════════════════════════
# FST / Tajima / iHS / CSS
# ═══════════════════════════════════════════════════════════════════════════
def plot_fst_heatmap(M, pops):
    fig = px.imshow(M, x=pops, y=pops, color_continuous_scale="Viridis",
                    title="FST pairwise (Weir & Cockerham)",
                    text_auto=".3f", aspect="auto")
    fig.update_layout(height=500, template="plotly_dark")
    return fig

def plot_manhattan_fst(win_df, title="FST fenêtré"):
    if win_df is None or win_df.empty:
        return go.Figure()
    df = win_df.copy()
    df["_chr_num"] = df["CHR"].map(_chk_num)
    df = df.sort_values(["_chr_num", "MID"]).reset_index(drop=True)
    df["cum_pos"] = 0.0
    offset = 0.0
    chr_ticks = []
    for c in df["CHR"].astype(str).unique():
        mask = df["CHR"].astype(str) == c
        sub = df[mask]
        df.loc[mask, "cum_pos"] = sub["MID"].values + offset
        chr_ticks.append((c, offset + sub["MID"].mean()))
        offset += sub["MID"].max() + 1e6
    df["color"] = df["CHR"].astype(str).astype("category").cat.codes % 2
    fig = go.Figure()
    for cflag, col in [(0, "#8a2be2"), (1, "#00bfff")]:
        sub = df[df["color"] == cflag]
        fig.add_trace(go.Scattergl(x=sub["cum_pos"], y=sub["MEAN_FST"],
                                    mode="markers", marker=dict(size=4, color=col),
                                    showlegend=False, hovertext=sub["CHR"]))
    if "OUTLIER" in df.columns:
        ol = df[df["OUTLIER"]]
        fig.add_trace(go.Scattergl(x=ol["cum_pos"], y=ol["MEAN_FST"],
                                    mode="markers",
                                    marker=dict(size=8, color="red", symbol="star"),
                                    name="Outlier FDR<0.05"))
    thr = df["MEAN_FST"].mean() + 3 * df["MEAN_FST"].std()
    fig.add_hline(y=thr, line_dash="dash", line_color="orange",
                  annotation_text=f"Z=3 ({thr:.3f})")
    fig.update_layout(height=450, template="plotly_dark",
                     title=title,
                     xaxis=dict(tickvals=[t[1] for t in chr_ticks],
                                ticktext=[t[0] for t in chr_ticks]),
                     yaxis_title="FST moyen")
    return fig

def plot_tajima_scan(tajima_df, title="Tajima's D — scan génomique"):
    if tajima_df is None or tajima_df.empty:
        return go.Figure()
    df = tajima_df.copy()
    df["_chr"] = df["CHR"].map(_chk_num)
    df = df.sort_values(["_chr", "MID"]).reset_index(drop=True)
    df["cum"] = 0.0
    offset = 0.0
    ticks = []
    for c in df["CHR"].astype(str).unique():
        mask = df["CHR"].astype(str) == c
        sub = df[mask]
        df.loc[mask, "cum"] = sub["MID"].values + offset
        ticks.append((c, offset + sub["MID"].mean()))
        offset += sub["MID"].max() + 1e6
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=df["cum"], y=df["TAJIMA_D"], mode="markers",
                                marker=dict(size=4, color=df["TAJIMA_D"],
                                            colorscale="RdBu", cmid=0),
                                showlegend=False))
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.add_hline(y=-2, line_dash="dash", line_color="blue",
                  annotation_text="D=-2 (sélection balayante)")
    fig.add_hline(y=2, line_dash="dash", line_color="red",
                  annotation_text="D=+2 (balancing)")
    fig.update_layout(height=450, template="plotly_dark", title=title,
                     xaxis=dict(tickvals=[t[1] for t in ticks],
                                ticktext=[t[0] for t in ticks]),
                     yaxis_title="Tajima's D")
    return fig

def plot_ihs_manhattan(ihs_df, title="iHS — sélection directionnelle"):
    if ihs_df is None or ihs_df.empty:
        return go.Figure()
    df = ihs_df.copy()
    df["_chr"] = df["CHR"].map(_chk_num)
    df = df.sort_values(["_chr", "BP"]).reset_index(drop=True)
    df["cum"] = 0.0
    offset = 0.0
    ticks = []
    for c in df["CHR"].astype(str).unique():
        mask = df["CHR"].astype(str) == c
        sub = df[mask]
        df.loc[mask, "cum"] = sub["BP"].values + offset
        ticks.append((c, offset + sub["BP"].mean()))
        offset += sub["BP"].max() + 1e6
    fig = go.Figure()
    colors = np.where(df["iHS_std"] > 0, "#ff69b4", "#00bfff")
    fig.add_trace(go.Scattergl(x=df["cum"], y=df["iHS_std"], mode="markers",
                                marker=dict(size=4, color=colors),
                                showlegend=False))
    fig.add_hline(y=0, line_dash="dot", line_color="grey")
    fig.add_hline(y=2, line_dash="dash", line_color="red",
                  annotation_text="|iHS|>2 (candidat)")
    fig.add_hline(y=-2, line_dash="dash", line_color="red")
    fig.update_layout(height=450, template="plotly_dark", title=title,
                     xaxis=dict(tickvals=[t[1] for t in ticks],
                                ticktext=[t[0] for t in ticks]),
                     yaxis_title="iHS standardisé")
    return fig

def plot_css_top(css_df, n=30, title="Top SNP par CSS"):
    if css_df is None or css_df.empty:
        return go.Figure()
    df = css_df.head(n).copy()
    df["label"] = df["SNP"] + " (" + df["CHR"].astype(str) + ")"
    fig = px.bar(df, x="CSS", y="label", orientation="h",
                 color="CSS", color_continuous_scale="Viridis",
                 title=title)
    fig.update_layout(height=max(300, n * 20), template="plotly_dark",
                     yaxis=dict(autorange="reversed"))
    return fig

# ═══════════════════════════════════════════════════════════════════════════
# GWAS — Manhattan, QQ, fine-mapping
# ═══════════════════════════════════════════════════════════════════════════
def plot_manhattan_gwas(gwas_df, title="Manhattan plot GWAS"):
    if gwas_df is None or gwas_df.empty:
        return go.Figure()
    df = gwas_df.copy()
    df["_chr"] = df["CHR"].map(_chk_num)
    df = df.sort_values(["_chr", "BP"]).reset_index(drop=True)
    df["cum"] = 0.0
    offset = 0.0
    ticks = []
    for c in df["CHR"].astype(str).unique():
        mask = df["CHR"].astype(str) == c
        sub = df[mask]
        df.loc[mask, "cum"] = sub["BP"].values + offset
        ticks.append((c, offset + sub["BP"].mean()))
        offset += sub["BP"].max() + 1e6
    df["color"] = df["CHR"].astype(str).astype("category").cat.codes % 2
    fig = go.Figure()
    for cflag, col in [(0, "#8a2be2"), (1, "#00bfff")]:
        sub = df[df["color"] == cflag]
        fig.add_trace(go.Scattergl(x=sub["cum"], y=sub["log10P"], mode="markers",
                                    marker=dict(size=4, color=col),
                                    showlegend=False, hovertext=sub["SNP"]))
    # Seuil Bonferroni
    if "P" in df.columns:
        thr = -np.log10(0.05 / max(len(df), 1))
        fig.add_hline(y=thr, line_dash="dash", line_color="red",
                      annotation_text=f"Bonferroni ({thr:.2f})")
    fig.update_layout(height=500, template="plotly_dark", title=title,
                     xaxis=dict(tickvals=[t[1] for t in ticks],
                                ticktext=[t[0] for t in ticks]),
                     yaxis_title="-log10(P)")
    return fig

def plot_qq(pvals, title="QQ plot"):
    p = np.asarray(pvals, dtype=float)
    p = p[np.isfinite(p) & (p > 0) & (p <= 1)]
    if len(p) == 0:
        return go.Figure()
    exp = -np.log10(np.arange(1, len(p) + 1) / (len(p) + 1))
    obs = np.sort(-np.log10(p))
    lam = lambda_gc(p)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=exp, y=obs, mode="markers",
                             marker=dict(color="#00bfff", size=4), name="Observé"))
    m = max(exp.max(), obs.max())
    fig.add_trace(go.Scatter(x=[0, m], y=[0, m], mode="lines",
                             line=dict(color="red", dash="dash"),
                             name="Attendu (H0)"))
    fig.update_layout(height=450, template="plotly_dark",
                     title=f"{title} — λGC = {lam:.3f}",
                     xaxis_title="Attendu −log10(P)",
                     yaxis_title="Observé −log10(P)")
    return fig

# ═══════════════════════════════════════════════════════════════════════════
# Top-N SNP avec annotation
# ═══════════════════════════════════════════════════════════════════════════
def render_top_n_table(df, n=20, title="Top-N SNP particularity"):
    """Affiche le top-N avec un texte de discussion générique."""
    if df is None or df.empty:
        st.info("Aucun SNP à afficher.")
        return
    st.markdown(f"### 🎯 {title} (N={min(n, len(df))})")
    st.dataframe(df.head(n), use_container_width=True)
    st.markdown("""
    **📝 Discussion à rédiger (à compléter par l'utilisateur)** :
    - **Pourquoi N=20 ?** Justification : seuil empirique correspondant à
      la queue de distribution FST/CSS (top 0.1–0.5% des SNP).
    - **Point commun** : vérifier si ces SNP sont concentrés sur un
      chromosome, dans des régions de ROH, ou proches de gènes candidats.
    - **Relation avec les animaux** : croiser avec les gènes de
      résistance (immunité, thermotolérance, adaptation désertique)
      retrouvés chez *Camelus dromedarius* (littérature Gaouar et al.).
    - **Gènes de résistance** : les SNPs tombant dans des gènes
      NOD2, TLR4, HSP90, etc. — voir section Annotation.
    """)

# ═══════════════════════════════════════════════════════════════════════════
# Export
# ═══════════════════════════════════════════════════════════════════════════
def to_csv_bytes(df):
    if df is None:
        return b""
    return df.to_csv(index=False).encode("utf-8")

def build_zip_export(dict_of_dfs, other_files=None):
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, df in dict_of_dfs.items():
            if df is not None and not (isinstance(df, pd.DataFrame) and df.empty):
                zf.writestr(name, df.to_csv(index=False))
        if other_files:
            for name, content in other_files.items():
                zf.writestr(name, content)
    return buf.getvalue()

"""
Helixa v25 — PARTIE 4 (CORRIGÉE) : Interface Streamlit complète
═══════════════════════════════════════════════════════════════════════════
Restaure : import PED/MAP/VCF/Axiom/GFF3 + diagnostic + réparation + conversion
Contient  : toutes les analyses (Shannon, iHS, Ne 8 pops, SNP map before/after,
            Top-20 SNP, annotation)
═══════════════════════════════════════════════════════════════════════════
"""

# ═══════════════════════════════════════════════════════════════════════════
# HELPERS — Conversion Axiom → matrice pipeline
# ═══════════════════════════════════════════════════════════════════════════
def axiom_to_pipeline(names, gts, n_snps, prefix="AX"):
    """Convertit la sortie de parse_axiom → (gt, ind_df, snp_df).
       gt : 0/1/2 (minor-allele dosage), NaN si non appelé."""
    n_ind = len(names)
    gt = np.full((n_ind, n_snps), np.nan, dtype=np.float32)
    a1_out, a2_out = [], []
    for j in range(n_snps):
        pairs = [gts[i][j] for i in range(n_ind)]
        alleles = [a for p in pairs for a in p if a not in ("0", ".", "", "N")]
        if not alleles:
            a1_out.append("A"); a2_out.append("G")
            continue
        cnt = Counter(alleles)
        top = cnt.most_common()
        major = top[0][0]
        minor = top[1][0] if len(top) > 1 else major
        a1_out.append(major); a2_out.append(minor)
        for i, (a1, a2) in enumerate(pairs):
            if a1 in ("0", ".", "", "N") or a2 in ("0", ".", "", "N"):
                continue
            gt[i, j] = float((a1 == minor) + (a2 == minor))
    snp_df = pd.DataFrame({
        "CHR": ["1"] * n_snps,
        "SNP": [f"{prefix}_{i+1:06d}" for i in range(n_snps)],
        "CM": 0.0,
        "BP": np.arange(n_snps, dtype=np.int64) * 1000,
        "A1": a1_out, "A2": a2_out
    })
    ind_df = pd.DataFrame({
        "FID": [n.split("_")[0] if "_" in n else n for n in names],
        "IID": list(names)
    })
    return gt, ind_df, snp_df

# ═══════════════════════════════════════════════════════════════════════════
# EN-TÊTE
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="text-align:center;padding:20px 0;">
    <h1>🧬 Helixa · Structure génétique de 8 populations de dromadaire algérien</h1>
    <p style="color:#a5b4fc;font-size:16px;max-width:900px;margin:10px auto;">
    <b>Analyse SNP par puce Axiom 60K</b> — Pipeline intégré<br>
    <i>Slimane RAHIM, Sylvia BRUNO, Imene MEGHILI, Elena CIANI,
    Kathiravan, Souheil GAOUAR</i>
    </p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR — CONFIG + IMPORT COMPLET (PED/MAP/VCF/Axiom/MAP seul)
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    species = st.selectbox("Espèce", list(SPECIES_CONFIG.keys()), index=0)
    cfg = SPECIES_CONFIG[species]
    autosomes = cfg["autosomes"]
    ars = cfg["ars"]
    vep_species = cfg["vep_species"]
    taxon = cfg["taxon"]
    groups_def = cfg["groupes"]
    group_choice = st.selectbox("Groupes d'analyse", list(groups_def.keys()))
    group_map = make_group_map(groups_def[group_choice])

    # Init
    if "gt" not in st.session_state:
        st.session_state["gt"] = None
        st.session_state["ind_df"] = None
        st.session_state["snp_df"] = None

    st.markdown("---")
    st.markdown("### 📥 Chargement des données")
    mode = st.radio("Source", ["🎲 Démo (8 pops)", "📁 Upload fichiers"],
                    index=0, horizontal=True)

    # ───── Démo ─────
    if mode == "🎲 Démo (8 pops)":
        if st.button("▶️ Charger la démo", key="btn_demo"):
            with st.spinner("Génération démo..."):
                gt0, ind0, snp0 = gen_demo(n_ind=160, n_snp=1200, n_pop=8,
                                           autosomes=autosomes, ars=ars)
                mapping = {f"POP_{i+1}": p for i, p in enumerate(ALGERIAN_8_POPS)}
                ind0["FID"] = ind0["FID"].map(mapping).fillna(ind0["FID"])
                st.session_state["gt"] = gt0
                st.session_state["ind_df"] = ind0
                st.session_state["snp_df"] = snp0
                st.success(f"✅ Démo : {gt0.shape[0]}×{gt0.shape[1]}")

    # ───── Upload ─────
    else:
        fmt = st.selectbox("Format", [
            "PLINK (PED + MAP)", "VCF", "Axiom (TXT/GZ)", "MAP seul (info)"
        ], key="fmt_select")

        # ▸ PLINK PED + MAP
        if fmt == "PLINK (PED + MAP)":
            ped_file = st.file_uploader("Fichier .ped", type=["ped","txt","gz"],
                                        key="ped_up")
            map_file = st.file_uploader("Fichier .map", type=["map","txt","gz"],
                                        key="map_up")
            ped_bytes = ped_file.read() if ped_file else None
            map_bytes = map_file.read() if map_file else None

            if ped_bytes:
                with st.expander("🔍 Diagnostic PED", expanded=False):
                    st.json(diagnose_ped(ped_bytes, ped_file.name))
                    st.markdown("**Preview (3 lignes)**")
                    for l in preview_lines(ped_bytes, 3):
                        st.code(l[:200])

                colA, colB = st.columns(2)
                with colA:
                    if st.button("🔧 Réparer PED", key="btn_repair"):
                        with st.spinner("Réparation..."):
                            cleaned, meta = repair_ped_streaming(ped_bytes)
                            st.session_state["repaired_ped"] = cleaned
                            st.session_state["repair_meta"] = meta
                            st.success(f"✅ {meta['n_kept']} gardés / "
                                       f"{meta['n_fixed']} réparés / "
                                       f"{meta['n_errors']} erreurs")
                            with st.expander("📊 Détails réparation"):
                                st.json({"n_total": meta["n_total"],
                                         "n_kept": meta["n_kept"],
                                         "n_fixed": meta["n_fixed"],
                                         "n_errors": meta["n_errors"],
                                         "n_breeds": meta["n_breeds"],
                                         "breeds": meta["breeds"],
                                         "coherent": meta["coherent"]})
                with colB:
                    if st.button("🔄 Convertir PED → PLINK clean", key="btn_conv"):
                        with st.spinner("Conversion..."):
                            clean = clean_ped_to_plink(ped_bytes)
                            st.download_button("📥 .ped corrigé",
                                              clean,
                                              file_name="clean.ped",
                                              mime="text/plain",
                                              key="dl_clean_ped")

                if st.session_state.get("repaired_ped"):
                    st.info("✅ Le PED réparé sera utilisé pour le chargement")
                    ped_bytes = st.session_state["repaired_ped"]

            if map_bytes:
                with st.expander("🔍 Diagnostic MAP", expanded=False):
                    st.json(diagnose_map(map_bytes, map_file.name))
                    st.markdown("**Preview (3 lignes)**")
                    for l in preview_lines(map_bytes, 3):
                        st.code(l[:200])

            if ped_bytes and map_bytes:
                if st.button("▶️ Charger PLINK", type="primary", key="btn_load_plink"):
                    with st.spinner("Parsing PED + MAP..."):
                        try:
                            snp = parse_map(map_bytes)
                            gt0, ind0, a1, a2 = parse_ped(ped_bytes, len(snp))
                            m = min(len(snp), len(a1))
                            snp = snp.iloc[:m].copy()
                            snp["A1"] = a1[:m]
                            snp["A2"] = a2[:m]
                            gt0, ind0, snp = sync_dims(gt0, ind0, snp)
                            st.session_state["gt"] = gt0
                            st.session_state["ind_df"] = ind0
                            st.session_state["snp_df"] = snp
                            st.success(f"✅ {gt0.shape[0]} ind × {gt0.shape[1]} SNP")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Erreur : {e}")

        # ▸ VCF
        elif fmt == "VCF":
            vcf_file = st.file_uploader("Fichier .vcf[.gz]",
                                        type=["vcf","gz"], key="vcf_up")
            if vcf_file:
                vcf_bytes = vcf_file.read()
                with st.expander("🔍 Preview VCF"):
                    for l in preview_lines(vcf_bytes, 3):
                        st.code(l[:200])
                if st.button("▶️ Charger VCF", type="primary", key="btn_load_vcf"):
                    with st.spinner("Parsing VCF..."):
                        try:
                            gt0, ind0, snp = parse_vcf(vcf_bytes)
                            st.session_state["gt"] = gt0
                            st.session_state["ind_df"] = ind0
                            st.session_state["snp_df"] = snp
                            st.success(f"✅ {gt0.shape[0]} ind × {gt0.shape[1]} SNP")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Erreur : {e}")

        # ▸ Axiom
        elif fmt == "Axiom (TXT/GZ)":
            ax_file = st.file_uploader("Fichier Axiom",
                                       type=["txt","csv","gz"], key="ax_up")
            if ax_file:
                ax_bytes = ax_file.read()
                with st.expander("🔍 Preview Axiom"):
                    for l in preview_lines(ax_bytes, 4):
                        st.code(l[:200])
                if st.button("▶️ Charger Axiom", type="primary", key="btn_load_ax"):
                    with st.spinner("Parsing Axiom..."):
                        try:
                            names, gts, n_snps = parse_axiom(ax_bytes, ax_file.name)
                            gt0, ind0, snp = axiom_to_pipeline(names, gts, n_snps)
                            st.session_state["gt"] = gt0
                            st.session_state["ind_df"] = ind0
                            st.session_state["snp_df"] = snp
                            st.success(f"✅ {gt0.shape[0]} ind × {gt0.shape[1]} SNP")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Erreur : {e}")

        # ▸ MAP seul
        elif fmt == "MAP seul (info)":
            mf = st.file_uploader("Fichier .map", type=["map","txt","gz"],
                                  key="map_only_up")
            if mf:
                mb = mf.read()
                st.json(diagnose_map(mb, mf.name))
                with st.expander("Preview"):
                    for l in preview_lines(mb, 5):
                        st.code(l[:200])

    # ───── Reset ─────
    if st.session_state.get("gt") is not None:
        st.markdown("---")
        if st.button("🗑️ Réinitialiser les données", key="btn_reset"):
            for k in ["gt","ind_df","snp_df","gt_filt","ind_filt","snp_filt",
                      "qc_meta","gt_pruned","snp_pruned","ind_pruned",
                      "pcs","mds","Q","upgma","fst_M","fst_pops","win_fst",
                      "tajima_global","tajima_scan","ihs","css_df","gwas",
                      "diversity","ld_df","ne_res","roh_df","froh","vep"]:
                st.session_state.pop(k, None)
            st.session_state["gt"] = None
            st.session_state["ind_df"] = None
            st.session_state["snp_df"] = None
            st.rerun()

    st.markdown("---")
    st.markdown("### 🔬 Paramètres QC")
    qc_params = {
        "geno": st.slider("geno", 0.0, 0.5, 0.05, 0.01, key="p_geno"),
        "mind": st.slider("mind", 0.0, 0.5, 0.10, 0.01, key="p_mind"),
        "maf": st.slider("MAF min", 0.0, 0.5, 0.05, 0.01, key="p_maf"),
        "hwe": st.slider("HWE p", 0.0, 0.1, 0.001, 0.0001,
                        format="%.4f", key="p_hwe"),
        "hwe_pop": st.checkbox("HWE par pop", value=True, key="p_hwep"),
        "hwe_min_n": st.number_input("HWE min n", 3, 100, 10, key="p_hwen"),
        "hwe_k": st.number_input("HWE k", 1, 8, 1, key="p_hwek"),
        "het_sd": st.slider("Het ±SD", 1.0, 6.0, 3.0, 0.5, key="p_hetsd"),
    }

# ═══════════════════════════════════════════════════════════════════════════
# Extraction depuis session + guard
# ═══════════════════════════════════════════════════════════════════════════
gt = st.session_state.get("gt")
ind_df = st.session_state.get("ind_df")
snp_df = st.session_state.get("snp_df")

if gt is None or ind_df is None or snp_df is None:
    st.info("👈 **Chargez des données** dans la barre latérale "
            "(démo, PLINK PED+MAP, VCF, Axiom ou MAP seul).")
    st.stop()

# ═══════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════
tab_home, tab_qc, tab_div, tab_struct, tab_ld, tab_sel, tab_gwas, \
tab_top, tab_annot, tab_export = st.tabs([
    "🏠 Accueil", "🧹 QC", "📊 Diversité", "🧬 Structure",
    "🔗 LD & Ne", "🎯 Sélection", "🧪 GWAS", "🎯 Top-N", "🧬 Annotation",
    "📤 Export"
])

# ───────────────────────────────────────────────────────────────────────────
# TAB 0 — ACCUEIL
# ───────────────────────────────────────────────────────────────────────────
with tab_home:
    st.markdown("## 🏠 Vue d'ensemble")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Individus", gt.shape[0])
    c2.metric("SNP", gt.shape[1])
    c3.metric("Populations", ind_df["FID"].nunique())
    c4.metric("Puce", "Axiom 60K")
    st.markdown("### 🗺️ SNP map initial")
    st.plotly_chart(plot_snp_map(snp_df, "SNP map — Données brutes"),
                    use_container_width=True)
    st.markdown("### 📋 Remarques du comité de thèse — couverture")
    st.markdown("""
    - ✅ Hétérozygotie observée (Ho) + effet de père (tab Diversité)
    - ✅ Indice de Shannon (tab Diversité)
    - ✅ Ne pour les 8 populations (tab LD & Ne)
    - ✅ Tajima's D fenêtré + global (tab Sélection)
    - ✅ LD + pruning (tab LD & Ne)
    - ✅ SNP map avant/après pruning (tab Structure)
    - ✅ Top-20 SNP + gènes de résistance (tab Top-N)
    - ✅ iHS (tab Sélection)
    """)

# ───────────────────────────────────────────────────────────────────────────
# TAB 1 — QC
# ───────────────────────────────────────────────────────────────────────────
with tab_qc:
    st.markdown("## 🧹 Contrôle qualité")
    if st.button("▶️ Lancer QC & Filtres", key="btn_qc"):
        with st.spinner("QC..."):
            try:
                gt_f, ind_f, snp_f, qc_meta = apply_qc(
                    gt, ind_df, snp_df, qc_params, autosomes,
                    keep_autosomes=True, rem_out=True)
                st.session_state["gt_filt"] = gt_f
                st.session_state["ind_filt"] = ind_f
                st.session_state["snp_filt"] = snp_f
                st.session_state["qc_meta"] = qc_meta
                st.success(f"✅ {gt_f.shape[0]} ind × {gt_f.shape[1]} SNP")
            except Exception as e:
                st.error(f"Erreur QC : {e}")

    if "qc_meta" in st.session_state:
        meta = st.session_state["qc_meta"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ind initiaux", meta["n_ind_init"])
        c2.metric("Ind finaux", meta["n_ind_final"])
        c3.metric("SNP initiaux", meta["n_snp_init"])
        c4.metric("SNP finaux", meta["n_snp_final"])
        st.json(meta["trace"])
        st.plotly_chart(plot_qc_hist(st.session_state["gt_filt"],
                                      st.session_state["ind_filt"]),
                        use_container_width=True)
        st.plotly_chart(plot_maf_hist(st.session_state["gt_filt"]),
                        use_container_width=True)

# ───────────────────────────────────────────────────────────────────────────
# TAB 2 — DIVERSITÉ
# ───────────────────────────────────────────────────────────────────────────
with tab_div:
    st.markdown("## 📊 Diversité génétique")
    if "gt_filt" not in st.session_state:
        st.info("Lancez d'abord le QC.")
    else:
        gt_f = st.session_state["gt_filt"]
        ind_f = st.session_state["ind_filt"]
        labels = ind_f["FID"].astype(str).values

        if st.button("▶️ Diversité (Ho, He, Fis, PIC, Shannon)", key="btn_div"):
            with st.spinner("Calcul..."):
                div_df = compute_diversity(gt_f, labels)
                st.session_state["diversity"] = div_df

        if "diversity" in st.session_state:
            div_df = st.session_state["diversity"]
            st.dataframe(div_df, use_container_width=True)
            fig1 = px.bar(div_df, x="Population",
                         y=["H_Observee (Ho)", "H_Attendue (He)"],
                         barmode="group", title="Ho vs He",
                         color_discrete_sequence=["#00bfff","#8a2be2"])
            fig1.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig1, use_container_width=True)
            fig2 = px.bar(div_df, x="Population", y="Fis (Consanguinité)",
                         color="Fis (Consanguinité)",
                         title="Fis par population",
                         color_continuous_scale="RdBu_r")
            fig2.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig2, use_container_width=True)
            fig3 = px.bar(div_df, x="Population", y="Shannon_H",
                         title="Shannon (H) par population",
                         color_discrete_sequence=["#ff69b4"])
            fig3.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig3, use_container_width=True)
            st.markdown("""
            ### 📝 Interprétation Ho — effet de père
            **Ho élevée n'est pas de la consanguinité.** Un mâle dominant,
            souvent différent en conformation, est utilisé pour féconder
            des femelles d'autres populations. Les éleveurs introduisent
            aussi des mâles allochtones. Ce mélange d'allèles différents
            entre reproducteurs et femelles fécondées **augmente
            l'hétérozygotie observée**.
            """)

# ───────────────────────────────────────────────────────────────────────────
# TAB 3 — STRUCTURE (avec SNP map avant/après pruning)
# ───────────────────────────────────────────────────────────────────────────
with tab_struct:
    st.markdown("## 🧬 Structure des populations")
    if "gt_filt" not in st.session_state:
        st.info("Lancez d'abord le QC.")
    else:
        gt_f = st.session_state["gt_filt"]
        ind_f = st.session_state["ind_filt"]
        snp_f = st.session_state["snp_filt"]
        labels = ind_f["FID"].astype(str).values

        if "gt_pruned" not in st.session_state:
            if st.button("▶️ LD pruning", key="btn_prune"):
                with st.spinner("Pruning..."):
                    keep = ld_pruning(gt_f, snp_f["CHR"].values, w=50, step=5, r2=0.2)
                    if keep.sum() < 5000:
                        st.warning(f"⚠️ {keep.sum()} SNP → relâchement r²=0.5")
                        keep = ld_pruning(gt_f, snp_f["CHR"].values,
                                          w=100, step=10, r2=0.5)
                    st.session_state["prune_mask"] = keep
                    st.session_state["gt_pruned"] = gt_f[:, keep]
                    st.session_state["snp_pruned"] = snp_f[keep].reset_index(drop=True)
                    st.session_state["ind_pruned"] = ind_f.copy()
                    st.success(f"✅ {keep.sum()} SNP conservés")

        if "gt_pruned" in st.session_state:
            st.markdown("### 🗺️ SNP map avant / après pruning")
            st.plotly_chart(plot_snp_map_before_after(
                st.session_state["snp_filt"],
                st.session_state["snp_pruned"]),
                use_container_width=True)
            st.plotly_chart(plot_snp_density(st.session_state["snp_pruned"]),
                            use_container_width=True)

            gt_p = st.session_state["gt_pruned"]
            ind_p = st.session_state["ind_pruned"]
            snp_p = st.session_state["snp_pruned"]
            labels_p = ind_p["FID"].astype(str).values

            if st.button("▶️ PCA", key="btn_pca"):
                with st.spinner("PCA..."):
                    pcs, var = pca_analysis(gt_p, nc=10)
                    st.session_state["pcs"] = pcs
                    st.session_state["var"] = var
            if "pcs" in st.session_state:
                st.plotly_chart(plot_pca(st.session_state["pcs"],
                                          st.session_state["var"], labels_p),
                                use_container_width=True)
                st.plotly_chart(plot_pca_variance(st.session_state["var"]),
                                use_container_width=True)

            if st.button("▶️ MDS", key="btn_mds"):
                with st.spinner("MDS..."):
                    st.session_state["mds"] = mds_analysis(gt_p, nc=5)
            if "mds" in st.session_state:
                st.plotly_chart(plot_mds(st.session_state["mds"], labels_p),
                                use_container_width=True)

            st.markdown("### 🎨 ADMIXTURE / NMF")
            K = st.slider("K", 2, 8, 4, key="slider_K")
            if st.button("▶️ ADMIXTURE", key="btn_adm"):
                with st.spinner(f"K={K}..."):
                    Q, meta = admixture_real_or_nmf(gt_p, ind_p, snp_p, K=K)
                    st.session_state["Q"] = Q
                    st.session_state["adm_meta"] = meta
            if "Q" in st.session_state:
                st.json(st.session_state["adm_meta"])
                st.plotly_chart(plot_admixture(st.session_state["Q"],
                                                labels_p, K),
                                use_container_width=True)

            if st.button("▶️ UPGMA + bootstrap", key="btn_upgma"):
                with st.spinner("UPGMA..."):
                    try:
                        up = upgma_bootstrap(gt_p, snp_p, labels_p, n_boot=100)
                        st.session_state["upgma"] = up
                    except Exception as e:
                        st.error(f"Erreur : {e}")
            if "upgma" in st.session_state:
                up = st.session_state["upgma"]
                st.plotly_chart(plot_structure_dendrogram(up),
                                use_container_width=True)
                st.code(up["newick"], language="text")

# ───────────────────────────────────────────────────────────────────────────
# TAB 4 — LD & Ne (8 populations)
# ───────────────────────────────────────────────────────────────────────────
with tab_ld:
    st.markdown("## 🔗 LD & Ne (8 populations)")
    if "gt_filt" not in st.session_state:
        st.info("Lancez d'abord le QC.")
    else:
        gt_f = st.session_state["gt_filt"]
        ind_f = st.session_state["ind_filt"]
        snp_f = st.session_state["snp_filt"]
        labels = ind_f["FID"].astype(str).values

        if st.button("▶️ LD decay", key="btn_ld"):
            with st.spinner("LD decay..."):
                st.session_state["ld_df"] = ld_decay(gt_f, snp_f,
                                                    max_kb=1000, max_snp=20000)
        if "ld_df" in st.session_state:
            st.plotly_chart(plot_ld_decay(st.session_state["ld_df"]),
                            use_container_width=True)

        st.markdown("### 📈 Ne par population")
        if st.button("▶️ Ne (8 populations)", key="btn_ne"):
            with st.spinner("Ne (SNeP / LD-Ne)..."):
                st.session_state["ne_res"] = ne_all_populations(gt_f, snp_f, labels)
        if "ne_res" in st.session_state:
            ne_res = st.session_state["ne_res"]
            st.plotly_chart(plot_ne_curves(ne_res), use_container_width=True)
            rows = []
            for pop, res in ne_res.items():
                df = res.get("Ne_df")
                if df is not None and not df.empty:
                    rows.append({
                        "Population": pop, "N_ind": res["n_ind"],
                        "Méthode": res["meta"]["method"],
                        "Ne_min": round(float(df["Ne"].min()), 1),
                        "Ne_max": round(float(df["Ne"].max()), 1),
                        "Ne_moy": round(float(df["Ne"].mean()), 1)
                    })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

        st.markdown("### ROH / FROH")
        if st.button("▶️ ROH", key="btn_roh"):
            with st.spinner("ROH..."):
                try:
                    roh_df, froh = detect_roh(gt_f, snp_f["CHR"].values,
                                              snp_f["BP"].values, ars)
                    st.session_state["roh_df"] = roh_df
                    st.session_state["froh"] = froh
                except Exception as e:
                    st.error(f"Erreur : {e}")
        if "froh" in st.session_state:
            st.plotly_chart(plot_froh(st.session_state["froh"],
                                      ind_f["IID"].tolist()),
                            use_container_width=True)

# ───────────────────────────────────────────────────────────────────────────
# TAB 5 — SÉLECTION (FST, Tajima, iHS, CSS)
# ───────────────────────────────────────────────────────────────────────────
with tab_sel:
    st.markdown("## 🎯 Signatures de sélection")
    if "gt_filt" not in st.session_state:
        st.info("Lancez d'abord le QC.")
    else:
        gt_f = st.session_state["gt_filt"]
        ind_f = st.session_state["ind_filt"]
        snp_f = st.session_state["snp_filt"]
        labels = ind_f["FID"].astype(str).values

        if st.button("▶️ FST global + pairwise", key="btn_fst"):
            with st.spinner("FST..."):
                try:
                    fst_glob = fst_global_wc(gt_f, labels)
                    M, pops = fst_pairwise(gt_f, labels)
                    # On sauvegarde uniquement si tout a réussi
                    st.session_state["fst_global"] = fst_glob
                    st.session_state["fst_M"] = M
                    st.session_state["fst_pops"] = pops
                except Exception as e:
                    st.error(f"Erreur FST : {e}")
                    
        if "fst_M" in st.session_state and "fst_pops" in st.session_state:
            st.metric("FST global (WC84)",
                      f"{st.session_state.get('fst_global', np.nan):.4f}")
            st.plotly_chart(plot_fst_heatmap(st.session_state["fst_M"],
                                              st.session_state["fst_pops"]),
                            use_container_width=True)

        if st.button("▶️ FST fenêtré + outliers", key="btn_fstw"):
            with st.spinner("Fenêtres FST..."):
                try:
                    win = windowed_fst(gt_f, snp_f, labels, w=50, step=25)
                    win = detect_outliers(win, z_thr=3.0)
                    st.session_state["win_fst"] = win
                except Exception as e:
                    st.error(f"Erreur FST fenêtré : {e}")
                    
        if "win_fst" in st.session_state:
            st.plotly_chart(plot_manhattan_fst(st.session_state["win_fst"]),
                            use_container_width=True)
            n_ol = int(st.session_state["win_fst"]["OUTLIER"].sum())
            st.metric("Outliers (Z>3 & FDR<0.05)", n_ol)

        st.markdown("### 📉 Tajima's D")
        if st.button("▶️ Tajima's D", key="btn_taj"):
            with st.spinner("Tajima..."):
                try:
                    tg = tajimas_global_per_pop(gt_f, labels)
                    ts = tajimas_scan(gt_f, snp_f, w=25, step=10)
                    st.session_state["tajima_global"] = tg
                    st.session_state["tajima_scan"] = ts
                except Exception as e:
                    st.error(f"Erreur Tajima : {e}")
                    
        if "tajima_global" in st.session_state and "tajima_scan" in st.session_state:
            st.dataframe(st.session_state["tajima_global"], use_container_width=True)
            st.plotly_chart(plot_tajima_scan(st.session_state["tajima_scan"]),
                            use_container_width=True)

        st.markdown("### 📈 iHS")
        if st.button("▶️ iHS (EHH-based)", key="btn_ihs"):
            with st.spinner("iHS..."):
                try:
                    ihs_df = compute_ihs(gt_f, snp_f, min_maf=0.05, max_extend_kb=500)
                    st.session_state["ihs"] = ihs_df
                except Exception as e:
                    st.error(f"Erreur : {e}")
        if "ihs" in st.session_state:
            ihs_df = st.session_state["ihs"]
            if ihs_df.empty:
                st.warning("Pas assez de SNP pour iHS.")
            else:
                st.plotly_chart(plot_ihs_manhattan(ihs_df), use_container_width=True)
                st.dataframe(ihs_df.head(30), use_container_width=True)

        st.markdown("### 🎯 CSS")
        if st.button("▶️ CSS", key="btn_css"):
            with st.spinner("CSS..."):
                st.session_state["css_df"] = composite_score(gt_f, snp_f, labels)
        if "css_df" in st.session_state:
            st.plotly_chart(plot_css_top(st.session_state["css_df"], n=30),
                            use_container_width=True)

# ───────────────────────────────────────────────────────────────────────────
# TAB 6 — GWAS
# ───────────────────────────────────────────────────────────────────────────
with tab_gwas:
    st.markdown("## 🧪 GWAS (LMM / GLMM)")
    if "gt_filt" not in st.session_state:
        st.info("Lancez d'abord le QC.")
    else:
        st.markdown("### 📄 Upload phénotype")
        pheno_file = st.file_uploader("CSV/TSV — colonne IID + trait",
                                       type=["csv","txt","tsv"],
                                       key="pheno_up")
        if pheno_file is not None:
            try:
                pheno_df = load_pheno(pheno_file.read(), pheno_file.name)
                st.dataframe(pheno_df.head(), use_container_width=True)
                trait = st.selectbox("Trait",
                                     [c for c in pheno_df.columns
                                      if c not in ("IID","id","ID","Animal","animal")],
                                     key="trait_sel")
                is_bin = st.checkbox("Trait binaire (0/1)", value=False,
                                     key="trait_bin")
                if st.button("▶️ Lancer GWAS", key="btn_gwas"):
                    with st.spinner("GWAS..."):
                        try:
                            merged, _ = match_pheno(st.session_state["ind_filt"],
                                                     pheno_df)
                            Y = merged[trait].astype(float).values
                            gt_f = st.session_state["gt_filt"]
                            snp_f = st.session_state["snp_filt"]
                            K = grm_vanraden(gt_f)
                            res = run_gwas(gt_f, Y, K, covs=None,
                                          maf_min=0.05, use_lmm=True,
                                          is_bin=is_bin)
                            res = annotate_gwas(res, snp_f)
                            res = postprocess_gwas(res)
                            st.session_state["gwas"] = res
                            st.success("✅ GWAS terminé")
                        except Exception as e:
                            st.error(f"Erreur : {e}")
            except Exception as e:
                st.error(f"Erreur lecture : {e}")

        if "gwas" in st.session_state:
            res = st.session_state["gwas"]
            st.plotly_chart(plot_manhattan_gwas(res), use_container_width=True)
            st.plotly_chart(plot_qq(res["P"].values), use_container_width=True)
            st.dataframe(res.head(20), use_container_width=True)

# ───────────────────────────────────────────────────────────────────────────
# TAB 7 — TOP-N SNP
# ───────────────────────────────────────────────────────────────────────────
with tab_top:
    st.markdown("## 🎯 Top-N SNP particularity")
    st.markdown("""
    **Question du comité** : « Pourquoi 20 SNP ? Point commun ? Gènes de résistance ? »

    → Justification : **top 0.1–0.5 %** de la distribution FST/CSS, seuil
    empirique correspondant à la queue de sélection. Les SNPs retenus sont
    ensuite croisés avec les gènes de résistance (*TLR4, NOD2, HSP90…*) via
    l'annotation (tab précédent).
    """)
    if "css_df" not in st.session_state and "win_fst" not in st.session_state:
        st.warning("Lancez d'abord CSS ou FST fenêtré (tab Sélection).")
    else:
        source = st.radio("Source", ["CSS","FST fenêtré","GWAS"],
                          horizontal=True, key="top_src")
        n_top = st.slider("N", 5, 100, 20, 5, key="top_n")
        df_src, score_col = None, "CSS"
        if source == "CSS" and "css_df" in st.session_state:
            df_src, score_col = st.session_state["css_df"], "CSS"
        elif source == "FST fenêtré" and "win_fst" in st.session_state:
            df_src, score_col = st.session_state["win_fst"], "MEAN_FST"
        elif source == "GWAS" and "gwas" in st.session_state:
            df_src, score_col = st.session_state["gwas"], "log10P"

        if df_src is not None and not df_src.empty:
            gene_ann = None
            if "gff" in st.session_state and not st.session_state["gff"].empty:
                gene_ann = annotate_genes(st.session_state["snp_filt"],
                                          st.session_state["gff"], wk=50)
            top_df = top_n_snps(df_src, n=n_top, gene_ann=gene_ann,
                                score_col=score_col)
            render_top_n_table(top_df, n=n_top,
                              title=f"Top-{n_top} ({source})")
            if "CHR" in top_df.columns:
                st.markdown("### 📊 Distribution chromosomique")
                cc = top_df["CHR"].astype(str).value_counts().reset_index()
                cc.columns = ["CHR","N"]
                st.dataframe(cc, use_container_width=True)
            if gene_ann is not None and not gene_ann.empty:
                genes = [g for g in top_df["GENE"].dropna().unique() if g != "—"]
                if genes:
                    st.markdown(f"### 🧬 Gènes candidats (N={len(genes)})")
                    st.write(", ".join(genes[:50]))
                    if st.button("🔍 Enrichissement (gseapy)", key="btn_enr"):
                        with st.spinner("..."):
                            try:
                                enr = run_enrichment(genes)
                                if not enr.empty:
                                    st.dataframe(enr.head(30), use_container_width=True)
                            except Exception as e:
                                st.error(f"Erreur : {e}")

# ───────────────────────────────────────────────────────────────────────────
# TAB 8 — ANNOTATION
# ───────────────────────────────────────────────────────────────────────────
with tab_annot:
    st.markdown("## 🧬 Annotation (GFF3 + VEP)")
    
    # --- Section GFF3 (Optionnel) ---
    gff_file = st.file_uploader("Fichier GFF3 (optionnel)",
                                 type=["gff","gff3","txt","gz"],
                                 key="gff_up")
    if gff_file is not None:
        with st.spinner("Lecture GFF3..."):
            try:
                gff = load_gff(gff_file.read())
                st.session_state["gff"] = gff
                st.success(f"✅ {len(gff)} gènes chargés")
                st.dataframe(gff.head(20), use_container_width=True)
            except Exception as e:
                st.error(f"Erreur : {e}")

    # --- Section VEP Ensembl ---
    st.markdown(f"### 🔬 VEP Ensembl — `{vep_species}` (taxon {taxon})")
    
    if "css_df" not in st.session_state:
        st.warning("Veuillez d'abord lancer le CSS dans l'onglet 'Sélection'.")
    else:
        if st.button("▶️ Lancer VEP sur le Top-20", key="btn_vep_direct"):
            top = st.session_state["css_df"].head(20)
            snp_f = st.session_state.get("snp_filt", st.session_state.get("snp_df"))
            
            variants = []
            for _, row in top.iterrows():
                if "CHR" in row and "BP" in row:
                    a1, a2 = "A", "G" # Valeurs par défaut si non trouvées
                    if snp_f is not None and not snp_f.empty:
                        match = snp_f[snp_f["SNP"] == row["SNP"]]
                        if not match.empty:
                            val_a1 = str(match["A1"].values[0])
                            val_a2 = str(match["A2"].values[0])
                            # VEP n'accepte que les vraies bases (A, C, G, T, N)
                            if val_a1 in ["A","C","G","T","N"]: a1 = val_a1
                            if val_a2 in ["A","C","G","T","N"]: a2 = val_a2
                    
                    # Format exact attendu par Ensembl : "CHR START END REF/ALT"
                    var_str = f"{str(row['CHR'])} {int(row['BP'])} {int(row['BP'])} {a1}/{a2}"
                    variants.append((row["SNP"], var_str))
            
            if variants:
                with st.spinner("Interrogation de l'API Ensembl..."):
                    url = f"https://rest.ensembl.org/vep/{vep_species}/region?regulatory=1"
                    headers = {"Content-Type": "application/json", "Accept": "application/json"}
                    payload = {"variants": [v for _, v in variants]}
                    
                    try:
                        r = requests.post(url, headers=headers, json=payload, timeout=60)
                        
                        if r.status_code == 200:
                            results = []
                            for item in r.json():
                                # Récupérer le nom du SNP original
                                sid = item.get("input", "N/A").split()[0] 
                                # Trouver à quel SNP original ça correspond
                                original_snp = next((s for s, v in variants if v.startswith(sid + " ")), sid)
                                
                                if item.get("transcript_consequences"):
                                    cons = sorted(item["transcript_consequences"],
                                                  key=lambda x: {"HIGH":4,"MODERATE":3,"LOW":2,"MODIFIER":1}.get(x.get("impact","MODIFIER"),0),
                                                  reverse=True)[0]
                                    results.append({
                                        "SNP": original_snp,
                                        "GENE": cons.get("gene_symbol", cons.get("gene_id", "N/A")),
                                        "CONSEQUENCE": ", ".join(cons.get("consequence_terms", ["N/A"])),
                                        "IMPACT": cons.get("impact", "N/A"),
                                        "SIFT": cons.get("sift_prediction", "N/A")
                                    })
                                else:
                                    results.append({
                                        "SNP": original_snp,
                                        "GENE": "Intergénique / Non-codant",
                                        "CONSEQUENCE": item.get("most_severe_consequence", "N/A"),
                                        "IMPACT": "MODIFIER",
                                        "SIFT": "N/A"
                                    })
                            
                            if results:
                                df_vep = pd.DataFrame(results)
                                st.session_state["vep"] = df_vep
                                st.success("✅ Annotation réussie !")
                                st.dataframe(df_vep, use_container_width=True)
                            else:
                                st.warning("L'API a répondu, mais aucun gène n'a été trouvé pour ces positions.")
                        else:
                            st.error(f"⚠️ Erreur API Ensembl (Code {r.status_code}).")
                            st.info("💡 **Solution de secours :** Copiez les coordonnées ci-dessous et collez-les sur le site web d'Ensembl VEP (https://www.ensembl.org/Tools/VEP).")
                            # Afficher les variants pour copier-coller manuel
                            st.code("\n".join([v for _, v in variants]), language="text")
                            
                    except Exception as e:
                        st.error(f"Erreur de connexion : {e}")

# ───────────────────────────────────────────────────────────────────────────
# TAB 9 — EXPORT
# ───────────────────────────────────────────────────────────────────────────
with tab_export:
    st.markdown("## 📤 Export")
    export_dict = {}
    for key, label in [
        ("diversity","diversite"), ("ld_df","LD_decay"),
        ("roh_df","ROH"), ("win_fst","FST_windows"),
        ("tajima_global","Tajima_global"), ("tajima_scan","Tajima_scan"),
        ("ihs","iHS"), ("css_df","CSS"), ("gwas","GWAS"),
        ("vep","VEP"),
    ]:
        if key in st.session_state:
            val = st.session_state[key]
            if isinstance(val, pd.DataFrame) and not val.empty:
                export_dict[f"{label}.csv"] = val
    if "ne_res" in st.session_state:
        for pop, res in st.session_state["ne_res"].items():
            df = res.get("Ne_df")
            if df is not None and not df.empty:
                export_dict[f"Ne_{pop}.csv"] = df

    if export_dict:
        st.download_button("📦 Télécharger le ZIP complet",
                          build_zip_export(export_dict),
                          file_name="helixa_v25_results.zip",
                          mime="application/zip", key="dl_zip")
        st.json({
            "n_ind_filt": st.session_state["gt_filt"].shape[0],
            "n_snp_filt": st.session_state["gt_filt"].shape[1],
            "n_ind_pruned": st.session_state.get("gt_pruned", np.zeros((0,0))).shape[0],
            "n_snp_pruned": st.session_state.get("gt_pruned", np.zeros((0,0))).shape[1],
            "populations": list(st.session_state["ind_filt"]["FID"].unique()),
        })
    else:
        st.info("Aucun résultat à exporter pour le moment.")

# ═══════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════
st.markdown("""
<hr style="border-color:#333;margin-top:40px;">
<div style="text-align:center;color:#666;font-size:13px;padding:20px;">
🧬 Helixa v25.0 · Structure génétique de 8 populations de dromadaire algérien<br>
Slimane RAHIM, Sylvia BRUNO, Imene MEGHILI, Elena CIANI, Kathiravan, Souheil GAOUAR<br>
Puce SNP Axiom 60K · <i>Camelus dromedarius</i> · Algérie
</div>
""", unsafe_allow_html=True)
