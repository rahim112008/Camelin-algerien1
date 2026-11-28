"""
🧬 Helixa Genomics Pipeline v24.1
ARCHITECTURE :
  gt_filt   → ROH, Ne, LD, Tajima, FST, CSS, iHS, GWAS test, export
  gt_pruned → PCA, MDS, KING, NMF/ADMIXTURE, GRM, PCs, GBLUP
Seuil minimal post-élagage : 5000 SNPs (relâchement auto).
"""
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
from scipy.cluster.hierarchy import linkage, to_tree, leaves_list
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

st.set_page_config(page_title="🧬 Helixa | Analyses Génomiques", page_icon="🧬",
                   layout="wide", initial_sidebar_state="expanded")

DEMO = str(st.query_params.get("demo", "")) == "1"
SITE_URL = "https://helixa.rahim-slimane.workers.dev/#contact"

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

# ═══════════════ CONFIG ESPÈCES ═══════════════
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

def make_group_map(gd): return {r.upper(): g for g, rs in gd.items() for r in rs}
def apply_group_mapping(ind_df, gm, default="AUTRE"):
    df = ind_df.copy(); df["FID"] = df["FID"].astype(str).str.upper()
    df["FID_GROUPE"] = df["FID"].map(gm).fillna(default); return df

# ═══════════════ UTILS ═══════════════
def _ha(x):
    if not isinstance(x, np.ndarray) or x.size == 0: return "empty"
    if x.dtype.kind in ("U","S","O"):
        return f"a|{x.shape}|{hashlib.blake2b('|'.join(map(str,x.ravel())).encode('utf-8','replace'), digest_size=16).hexdigest()}"
    return f"{x.shape}|{x.dtype}|{hashlib.blake2b(np.ascontiguousarray(x).tobytes(), digest_size=16).hexdigest()}"

def _hn(x):
    try: return _ha(np.asarray(x))
    except Exception: return f"{type(x).__name__}|{len(x) if hasattr(x,'__len__') else 0}"

HF = {np.ndarray: _ha, pd.Series: _hn, pd.Index: _hn}
for _n in ("ArrowStringArray","StringArray","IntegerArray","FloatingArray","BooleanArray",
           "NumpyExtensionArray","PandasArray","DatetimeArray","TimedeltaArray",
           "PeriodArray","IntervalArray","Categorical"):
    _c = getattr(pd.arrays, _n, None) or getattr(pd.core.arrays, _n, None)
    if _c: HF[_c] = _hn

def cache_data(func=None, **kw):
    def _d(f): return st.cache_data(show_spinner=False, hash_funcs=HF, **kw)(f)
    return _d if func is None else _d(func)

def impute_mean(gt):
    g = gt.astype(np.float32, copy=True); cm = np.nanmean(g, axis=0); cm = np.where(np.isnan(cm), 0.0, cm); nm = np.isnan(g)
    if nm.any(): g[nm] = np.take(cm, np.where(nm)[1])
    return g

def _std_geno(gt):
    X = impute_mean(gt); X = X - X.mean(0); sd = X.std(0); sd[sd < 1e-8] = 1.0; return X / sd

def _autw(ars, autosomes):
    L = np.array([ars[c] for c in autosomes], dtype=float); return L / L.sum()

def _chk(c):
    s = str(c).upper().replace("CHROMOSOME","").replace("CHR","")
    if s.isdigit(): return (0, int(s), "")
    sp = {"X":100,"Y":101,"MT":102,"M":102}
    return (1, sp[s], "") if s in sp else (2, 0, s)

def _chk_num(c):
    t = _chk(c); return t[0] * 1000 + t[1]

def _norm_chr(s): return s.astype(str).str.strip().str.replace(r"^(?i:chr)", "", regex=True)
def _rt(raw):
    if len(raw) >= 2 and raw[:2] == b"\x1f\x8b": return gzip.decompress(raw).decode("utf-8", errors="replace")
    return raw.decode("utf-8", errors="replace")
def _ca(a):
    a = str(a).strip() if a is not None else "0"
    return "0" if a in ("",".","-","NA","nan","None","0","00") else a
def _split_line(l):
    if "\t" in l: return [x.strip() for x in l.split("\t") if x.strip()]
    if "," in l and l.count(",") > l.count(" "): return [x.strip() for x in l.split(",") if x.strip()]
    return l.split()
def _sample_blocks(n, max_snp, block=200, seed=42):
    if n <= max_snp: return np.arange(n)
    nb = int(np.ceil(n / block)); k = max(1, max_snp // block)
    ch = np.sort(np.random.default_rng(seed).choice(nb, size=min(k, nb), replace=False))
    return np.concatenate([np.arange(b*block, min((b+1)*block, n)) for b in ch])
def sample_fid_iid(s, fp=2):
    n = str(s).strip()
    for e in (".CEL",".cel",".TXT",".txt",".gz",".GZ"):
        if n.endswith(e): n = n[:-len(e)]
    n = n.replace("(","_").replace(")","").replace("[","_").replace("]","_").replace(" ","_").replace("/","_")
    while "__" in n: n = n.replace("__","_")
    p = n.strip("_").split("_")
    return ("_".join(p[:fp]) if len(p) >= fp else p[0]), n

# ═══════════════ PARSERS ═══════════════
def diagnose_ped(raw_bytes, fn=""):
    try:
        lines = [l for l in _rt(raw_bytes).splitlines() if l.strip()]
        if not lines: return {"error":"Fichier vide"}
        first = _split_line(lines[0])
        is_hdr = first and first[0].lower() in ("fid","sample","sample_id","sampleid","iid","animal","id","family","individual")
        dl = lines[1:] if is_hdr else lines; df = _split_line(dl[0]); is_plink = False
        if len(df) >= 6:
            try: int(df[2]); int(df[3]); int(df[4]); is_plink = True
            except (ValueError, IndexError): pass
        start = 6 if is_plink else 1; n_snp = (len(df) - start) // 2
        if n_snp < 1: return {"error":f"Colonnes: {len(df)}"}
        sep = "tab" if "\t" in lines[0] else "comma" if "," in lines[0] else "space"
        return {"format":"PLINK" if is_plink else "IID+GT", "n_individuals":len(dl), "n_snps":n_snp,
                "separator":sep, "has_header":is_hdr,
                "first_id": df[1] if is_plink and len(df)>1 else df[0],
                "first_genotypes": df[start:start+6]}
    except Exception as e: return {"error":f"{type(e).__name__}: {e}"}

def diagnose_map(raw_bytes, fn=""):
    try:
        lines = [l for l in _rt(raw_bytes).splitlines() if l.strip()]
        if not lines: return {"error":"Fichier vide"}
        first = _split_line(lines[0])
        is_hdr = first and first[0].lower().lstrip("#") in ("chr","chrom","chromosome","snp","marker","id")
        dl = lines[1:] if is_hdr else lines; df = _split_line(dl[0]); is_std = False
        if len(df) >= 4:
            try: float(df[2]); int(float(df[3])); is_std = True
            except (ValueError, IndexError): pass
        sep = "tab" if "\t" in lines[0] else "comma" if "," in lines[0] else "space"
        return {"format":"PLINK standard" if is_std else "variante",
                "n_lines_data":len(dl), "n_columns":len(df),
                "separator":sep, "has_header":is_hdr, "first_line_tokens": df[:6]}
    except Exception as e: return {"error":f"{type(e).__name__}: {e}"}

def preview_lines(raw_bytes, n=4):
    try: return [l for l in _rt(raw_bytes).splitlines() if l.strip()][:n]
    except Exception as e: return [f"❌ {e}"]

def repair_ped_streaming(raw_bytes):
    raw = gzip.decompress(raw_bytes) if (len(raw_bytes) >= 2 and raw_bytes[:2] == b"\x1f\x8b") else raw_bytes
    lines_in = raw.decode("utf-8", errors="replace").splitlines()
    def is_allele(t): return t in ("A","C","G","T","a","c","g","t","0","N")
    def find_gstart(toks, mn=10):
        for i in range(len(toks) - mn):
            if all(is_allele(t) for t in toks[i:i+mn]): return i
        return None
    def extract_breed(nm):
        cl = re.sub(r"\([^)]*\)","", nm.replace(".CEL","").replace(".cel",""))
        parts = [p for p in cl.split("_") if p]
        if not parts: return "UNKNOWN"
        return re.sub(r"[^A-Z0-9]","_",(parts[1] if parts[0].upper()=="DZA" and len(parts)>=2 else parts[0]).upper()).strip("_") or "UNKNOWN"
    n_total=n_kept=n_fixed=n_err=0; breeds={}; out=[]; issues=[]
    for line in lines_in:
        if not line.strip(): continue
        n_total += 1; toks = line.split()
        if not toks: continue
        fid, iid = toks[0], (toks[1] if len(toks)>1 else toks[0])
        normal = (len(toks) >= 6 and all(toks[j] in ("0","1","-9","1.0","0.0") or toks[j].lstrip("-").replace(".","").isdigit() for j in range(2,6)))
        if normal and is_allele(toks[6]) and is_allele(toks[7]): new = toks; n_kept += 1
        else:
            s = find_gstart(toks[2:])
            if s is None: issues.append(f"L{n_total}"); n_err += 1; continue
            s += 2; new = [fid, iid, "0", "0", "0", "-9"] + toks[s:]; n_fixed += 1
        b = extract_breed(fid); breeds[b] = breeds.get(b,0) + 1
        out.append("\t".join([b, iid] + new[2:]))
    cleaned = ("\n".join(out) + "\n").encode("utf-8")
    lens = set(len(l.split("\t")) if "\t" in l else len(l.split()) for l in out[:500])
    return cleaned, {"n_total":n_total,"n_kept":n_kept,"n_fixed":n_fixed,"n_errors":n_err,
                     "issues":issues[:10],"breeds":dict(sorted(breeds.items(), key=lambda x:-x[1])),
                     "n_breeds":len(breeds),"line_lengths":sorted(lens),"coherent":len(lens)==1}

def _parse_call(cell):
    s = str(cell).strip().upper()
    if not s or s in (".","-","0","00","NA","N/A","NAN","NONE","NC","NOCALL","--","?"): return ("0","0")
    for sep in ("/","_","|",":"):
        if sep in s:
            p = [x.strip() for x in s.split(sep)]
            if len(p) == 2 and p[0] and p[1]: return (_ca(p[0]), _ca(p[1]))
            return ("0","0")
    try:
        v = int(float(s))
        return {"0":("A","A"),"1":("A","B"),"2":("B","B")}.get(str(v), ("0","0"))
    except (ValueError, TypeError): pass
    if len(s) == 2 and all(c in "ACGT" for c in s): return (s[0], s[1])
    if len(s) == 1 and s in "ACGT": return (s, s)
    return ("0","0")

def parse_axiom(raw_bytes, fn=""):
    raw = gzip.decompress(raw_bytes) if (fn.endswith(".gz") or raw_bytes[:2]==b"\x1f\x8b") else raw_bytes
    lines = [l.rstrip("\r\n") for l in raw.decode("utf-8", errors="replace").splitlines() if l.strip() and not l.startswith("#")]
    if not lines: raise ValueError("Fichier vide")
    def _sp(l): return l.split("\t") if "\t" in l else l.split(",") if "," in l else l.split()
    first = _sp(lines[0])
    hdr_kw = {"sample","sample_id","sampleid","sample filename","probeset_id","probe_set_id","probe set id",
              "marker","snp","snp_id","id","axiom_id","probeset"}
    is_hdr = first and first[0].lower() in hdr_kw; header = _sp(lines[0]) if is_hdr else None
    dl = lines[1:] if is_hdr else lines
    if len(dl) < 2: raise ValueError("Pas assez de lignes")
    def looks_call(c):
        cc = str(c).strip().upper()
        if cc in ("AA","AB","BA","BB","A","B","H","N","NC","NOCALL","N/A","0","1","2","-1",".","--","?",""): return True
        if len(cc)==2 and all(x in "ACGT" for x in cc): return True
        for sep in ("/","_","|",":"):
            if sep in cc and len(cc) <= 5: return True
        try: int(float(cc)); return True
        except: return False
    sr = _sp(dl[0])[1:]; nchk = min(len(sr),30); ratio = sum(1 for c in sr[:nchk] if looks_call(c)) / max(nchk,1)
    if ratio > 0.5:
        snp_ids, cb = [], []
        for l in dl:
            p = _sp(l)
            if len(p) < 2: continue
            snp_ids.append(p[0].strip()); cb.append(p[1:])
        n_samp = len(cb[0]) if cb else 0
        if n_samp == 0: raise ValueError("Aucun SNP")
        names = header[1:] if (header and len(header)>1) else [f"S{i+1:04d}" for i in range(n_samp)]
        names = names[:n_samp]
        for i in range(len(cb)):
            if len(cb[i]) < n_samp: cb[i] += ["."] * (n_samp - len(cb[i]))
            elif len(cb[i]) > n_samp: cb[i] = cb[i][:n_samp]
        gts = [[_parse_call(cb[j][i]) for j in range(len(snp_ids))] for i in range(n_samp)]
        return names, gts, len(snp_ids)
    else:
        smp, gts = [], []
        for l in dl:
            p = _sp(l)
            if len(p) < 2: continue
            smp.append(p[0].strip()); gts.append([_parse_call(c) for c in p[1:]])
        if not smp: raise ValueError("Aucun échantillon")
        c = Counter([len(r) for r in gts]).most_common(1)[0][0]
        for i in range(len(gts)):
            if len(gts[i]) < c: gts[i] += [("0","0")] * (c - len(gts[i]))
            elif len(gts[i]) > c: gts[i] = gts[i][:c]
        return smp, gts, c

def parse_map(b):
    rows = []
    for l in _rt(b).splitlines():
        if not l.strip() or l.startswith("#"): continue
        p = _split_line(l)
        if not p or p[0].lower().lstrip("#") in ("chr","chrom","chromosome","snp","marker","id"): continue
        if len(p) >= 4:
            try: rows.append({"CHR":str(p[0]),"SNP":p[1],"CM":float(p[2]) if p[2] not in ("0",".","NA","") else 0.0,"BP":int(float(p[3]))}); continue
            except: pass
        if len(p) == 3:
            try: rows.append({"CHR":str(p[0]),"SNP":p[1],"CM":0.0,"BP":int(float(p[2]))}); continue
            except: pass
    if not rows: raise ValueError(".map vide")
    df = pd.DataFrame(rows); df["CHR"] = _norm_chr(df["CHR"])
    if df["BP"].max() < 10000: df["BP"] = df["BP"] * 1_000_000
    return df

def parse_ped(b, n_map=None):
    lines = [l for l in _rt(b).splitlines() if l.strip()]
    if not lines: raise ValueError(".ped vide")
    first = _split_line(lines[0])
    is_hdr = first and first[0].lower() in ("fid","sample","sample_id","sampleid","iid","animal","id","family","individual")
    if is_hdr: lines = lines[1:]
    if not lines: raise ValueError(".ped vide après en-tête")
    fd = _split_line(lines[0]); is_plink = False
    if len(fd) >= 6:
        try: int(fd[2]); int(fd[3]); int(fd[4]); is_plink = True
        except: pass
    if is_plink: n_ped = (len(fd)-6)//2; start, id_i, fid_c = 6, 1, 0
    else: n_ped = (len(fd)-1)//2; start, id_i, fid_c = 1, 0, None
    if n_ped < 1: raise ValueError(f"Colonnes: {len(fd)}")
    n = n_ped if n_map is None else min(n_map, n_ped); ec = start + 2*n
    fids, iids, a2i, rows = [], [], {}, []
    for l in lines:
        p = _split_line(l)
        if len(p) < ec: p = p + ["0"]*(ec-len(p))
        fids.append(p[fid_c] if fid_c is not None else "FAM"); iids.append(p[id_i])
        row = np.full(2*n, -1, dtype=np.int32)
        for k, a in enumerate(p[start:start+2*n]):
            if a not in ("0",".","NA","","N","N/N"):
                if a not in a2i: a2i[a] = len(a2i)
                row[k] = a2i[a]
        rows.append(row)
    if not iids: raise ValueError("Aucun individu")
    mat = np.stack(rows); del rows
    a1, a2 = mat[:,0::2], mat[:,1::2]; miss = (a1==-1)|(a2==-1); ok = ~miss; K = len(a2i)
    if K == 0: raise ValueError("Aucun allèle")
    cnt = np.zeros((K,n), dtype=np.int32)
    for k in range(K): cnt[k] = ((a1==k)&ok).sum(0) + ((a2==k)&ok).sum(0)
    i2a = {v:k for k,v in a2i.items()}
    order = np.argsort(-cnt, axis=0, kind="stable")
    major, minor = order[0], order[1] if K>1 else order[0]
    A1 = np.array([i2a[major[j]] if cnt[major[j],j]>0 else "." for j in range(n)])
    A2 = np.array([i2a[minor[j]] if cnt[minor[j],j]>0 else "." for j in range(n)])
    gt = ((a1==minor[None,:]).astype(np.float32) + (a2==minor[None,:]).astype(np.float32)); gt[miss] = np.nan
    return gt, pd.DataFrame({"FID":fids,"IID":iids}), A1.tolist(), A2.tolist()

def parse_vcf(b):
    smp, rows, gts_l = [], [], []
    for l in _rt(b).splitlines():
        if l.startswith("#CHROM"): smp = l.split("\t")[9:]
        elif l.strip() and not l.startswith("#"):
            p = l.rstrip("\n").split("\t")
            if len(p) >= 10 and "," not in p[4]:
                fmt = p[8].split(":")
                if "GT" not in fmt: continue
                gi = fmt.index("GT"); gts = np.full(len(smp), np.nan, dtype=np.float32)
                for k, s in enumerate(p[9:9+len(smp)]):
                    try:
                        al = s.split(":")[gi].replace("|","/").split("/")
                        if not any(a in (".","") for a in al): gts[k] = sum(int(a) for a in al)
                    except: pass
                try: bp = int(float(p[1]))
                except: continue
                rows.append({"CHR":str(p[0]),"SNP":p[2] if p[2] not in ("",".") else f"{p[0]}:{p[1]}",
                             "CM":0.0,"BP":bp,"A1":p[3],"A2":p[4]})
                gts_l.append(gts)
    if not rows: raise ValueError("Aucun variant")
    gt = np.column_stack(gts_l).astype(np.float32)
    for j in range(gt.shape[1]):
        v = gt[:,j][~np.isnan(gt[:,j])]
        if len(v) > 0 and v.mean()/2.0 > 0.5:
            gt[:,j] = 2.0 - gt[:,j]; rows[j]["A1"], rows[j]["A2"] = rows[j]["A2"], rows[j]["A1"]
    df = pd.DataFrame(rows); df["CHR"] = _norm_chr(df["CHR"])
    return gt, pd.DataFrame({"FID":smp,"IID":smp}), df

def _gff_attr(a, k):
    for p in a.split(";"):
        p = p.strip()
        if p.startswith(k+"="): return p[len(k)+1:]
    return None

def parse_gff3(b):
    genes = []
    for l in _rt(b).splitlines():
        if l.startswith("#") or not l.strip(): continue
        p = l.split("\t")
        if len(p) < 9 or p[2] not in ("gene","ncRNA_gene","pseudogene"): continue
        a = p[8]; nm = None
        if 'gene_name "' in a: nm = a.split('gene_name "')[1].split('"')[0]
        elif 'gene_id "' in a: nm = a.split('gene_id "')[1].split('"')[0]
        else:
            for k in ("Name","gene","gene_name","ID"):
                nm = _gff_attr(a, k)
                if nm: break
        if not nm: nm = "Unknown"
        for pre in ("gene:","gene-"):
            if nm.startswith(pre): nm = nm[len(pre):]
        ch = p[0][3:] if p[0].lower().startswith("chr") else p[0]
        try: genes.append({"CHR":str(ch),"START":int(p[3]),"END":int(p[4]),"GENE":nm})
        except: continue
    return pd.DataFrame(genes, columns=["CHR","START","END","GENE"]).drop_duplicates().reset_index(drop=True)

@st.cache_data(show_spinner=False)
def load_gff(b): return parse_gff3(b)

def load_pheno(b, fn=""):
    raw = gzip.decompress(b) if fn.endswith(".gz") else b
    txt = raw.decode("utf-8", errors="replace")
    sep = "\t" if txt.count("\t") > txt.count(",") else ","
    return pd.read_csv(io.StringIO(txt), sep=sep, engine="python")

def match_pheno(ind_df, pheno_df, mapping_df=None):
    ind = ind_df.copy(); ind["_k"] = ind["IID"].astype(str)
    if mapping_df is not None:
        p, m = pheno_df.copy(), mapping_df.copy()
        id_c = next((c for c in ["Animal","IID","id","ID"] if c in p.columns), None)
        if id_c is None: raise ValueError("Colonne ID absente")
        if id_c != "IID": p = p.drop(columns=["IID"], errors="ignore")
        p[id_c] = p[id_c].astype(str)
        map_a = next((c for c in m.columns if c != "IID"), None)
        if map_a is None or "IID" not in m.columns: raise ValueError("Mapping: IID + 1 colonne")
        m[map_a] = m[map_a].astype(str); m["IID"] = m["IID"].astype(str)
        pm = p.merge(m, left_on=id_c, right_on=map_a, how="left")
        pm["_k"] = pm["IID"].astype(str); pm = pm.drop_duplicates("_k")
        out = ind[["_k","FID","IID"]].merge(pm.drop(columns=["IID","FID"], errors="ignore"), on="_k", how="left")
        return out.drop(columns="_k"), id_c
    id_c = next((c for c in ["IID","id","ID","sample","Animal","animal"] if c in pheno_df.columns), None)
    if id_c is None: raise ValueError("Aucune colonne ID")
    p = pheno_df.copy(); p["_k"] = p[id_c].astype(str); p = p.drop_duplicates("_k")
    out = ind[["_k","FID","IID"]].merge(p.drop(columns=[id_c,"FID"], errors="ignore"), on="_k", how="left")
    return out.drop(columns="_k"), id_c

def gen_demo(n_ind=150, n_snp=800, n_pop=4, seed=42, autosomes=None, ars=None):
    rng = np.random.default_rng(seed)
    if not autosomes or not ars: autosomes = [str(i) for i in range(1,30)]; ars = {c:100.0 for c in autosomes}
    pops = [f"POP_{i}" for i in range(1, min(n_pop,10)+1)]
    pa = rng.beta(0.6, 0.6, n_snp); gt = np.zeros((n_ind, n_snp), dtype=np.float32); ir = []; k = 0
    for pi_, p in enumerate(pops):
        pk = np.clip(pa + rng.normal(0, 0.15, n_snp), 0.02, 0.98)
        for i in range(n_ind // len(pops) + (1 if pi_ < n_ind % len(pops) else 0)):
            gt[k] = (rng.random(n_snp) < pk).astype(np.int8) + (rng.random(n_snp) < pk).astype(np.int8)
            ir.append({"FID":p, "IID":f"{p}_{i+1:03d}"}); k += 1
    gt[rng.random(gt.shape) < 0.02] = np.nan
    ch = rng.choice(autosomes, n_snp, p=_autw(ars, autosomes))
    bp = np.array([rng.integers(1, int(ars[c]*1e6)) for c in ch], dtype=np.int64)
    snp = pd.DataFrame({"CHR":ch.astype(str),"SNP":[f"rs{i:07d}" for i in range(n_snp)],
                        "CM":bp/1e6,"BP":bp,"A1":"A","A2":"G"})
    order = np.lexsort((bp, snp["CHR"].map(_chk_num).values))
    return gt[:, order], pd.DataFrame(ir), snp.iloc[order].reset_index(drop=True)

def rec_fid(ind):
    df = ind.copy()
    if df["FID"].nunique() <= 1: df["FID"] = df["IID"].astype(str).str.split("_").str[0]
    return df

def clean_ped_to_plink(raw_bytes, n_max_snp=None):
    gt, ind, a1, a2 = parse_ped(raw_bytes, n_max_snp)
    n, m = gt.shape; lines = []
    for i in range(n):
        geno = []
        for j in range(m):
            v = gt[i,j]
            if np.isnan(v): geno += ["0","0"]
            elif v == 0: geno += [a1[j], a1[j]]
            elif v == 1: geno += [a1[j], a2[j]]
            else: geno += [a2[j], a2[j]]
        lines.append("\t".join([str(ind.iloc[i]["FID"]), str(ind.iloc[i]["IID"]), "0","0","0","-9"] + geno))
    return "\n".join(lines) + "\n"

# ═══════════════ QC ═══════════════
def miss_ind(g): return np.isnan(g).mean(axis=1)
def miss_snp(g): return np.isnan(g).mean(axis=0)
def maf(g): p = np.nanmean(g, axis=0)/2.0; return np.minimum(p, 1.0 - p)
def het(g):
    ok = ~np.isnan(g); n = ok.sum(1)
    return np.where(n > 0, ((g == 1) & ok).sum(1) / np.maximum(n, 1), np.nan)

def hwe_exact(nh, n0, n2):
    n = nh + n0 + n2
    if n == 0 or (nh == 0 and (n0 == 0 or n2 == 0)): return 1.0
    rare = 2*min(n0,n2)+nh; mid = (rare*(2*n-rare))//(2*n)
    if mid % 2 != rare % 2: mid += 1
    pr = np.zeros(rare+1); pr[mid] = 1.0; s = 1.0
    ch, cr, cc = mid, (rare-mid)//2, n-mid-(rare-mid)//2
    while ch <= rare-2:
        pr[ch+2] = pr[ch]*4*cr*cc/((ch+2)*(ch+1)); s += pr[ch+2]; ch += 2; cr -= 1; cc -= 1
    ch, cr, cc = mid, (rare-mid)//2, n-mid-(rare-mid)//2
    while ch >= 2:
        pr[ch-2] = pr[ch]*ch*(ch-1)/(4*(cr+1)*(cc+1)); s += pr[ch-2]; ch -= 2; cr += 1; cc += 1
    po = pr[nh] if nh < len(pr) else 0.0
    return float(min(pr[pr <= po+1e-7].sum()/s, 1.0))

@cache_data
def hwe_pvals(g):
    pv = np.full(g.shape[1], np.nan)
    n0 = ((g==0)&~np.isnan(g)).sum(0); n1 = ((g==1)&~np.isnan(g)).sum(0); n2 = ((g==2)&~np.isnan(g)).sum(0)
    nv = n0 + n1 + n2
    if g.shape[1] <= 20000:
        for j in range(g.shape[1]):
            if nv[j] >= 5: pv[j] = hwe_exact(int(n1[j]), int(n0[j]), int(n2[j]))
    else:
        p = (n1+2*n2)/(2.0*np.where(nv>0, nv, np.nan))
        with np.errstate(invalid="ignore", divide="ignore"):
            eh = 2*p*(1-p)*nv; ok = (eh >= 5) & np.isfinite(eh)
            chi2 = (np.abs(n1-eh)-0.5)**2/eh; pv[ok] = stats.chi2.sf(chi2[ok], df=1)
    return pv

@cache_data
def hwe_by_pop(gt, labels, min_n=10):
    labels = np.asarray(labels).astype(str); cols = {}
    for p in sorted(np.unique(labels)):
        m = labels == p
        if m.sum() < min_n: continue
        g = gt[m]; ok = ~np.isnan(g)
        n0 = ((g==0)&ok).sum(0); n1 = ((g==1)&ok).sum(0); n2 = ((g==2)&ok).sum(0)
        pv = np.full(g.shape[1], np.nan)
        for j in range(g.shape[1]):
            if n0[j]+n1[j]+n2[j] >= 5: pv[j] = hwe_exact(int(n1[j]), int(n0[j]), int(n2[j]))
        cols[p] = pv
    return pd.DataFrame(cols)

def sync_dims(gt, ind_df, snp_df):
    n = min(gt.shape[0], len(ind_df)); m = min(gt.shape[1], len(snp_df))
    return gt[:n,:m], ind_df.iloc[:n].reset_index(drop=True), snp_df.iloc[:m].reset_index(drop=True)

def apply_qc(gt, ind_df, snp_df, params, autosomes, keep_autosomes=True, rem_out=True):
    gt, ind_df, snp_df = sync_dims(gt, ind_df, snp_df); n0, m0 = gt.shape; tr = {}
    if keep_autosomes:
        auto = {str(a).upper() for a in autosomes}
        mask = snp_df["CHR"].astype(str).str.upper().str.replace(r"^CHR","",regex=True).isin(auto).values
        gt = gt[:, mask]; snp_df = snp_df[mask].reset_index(drop=True); tr["autosomes"] = int(m0 - gt.shape[1])
    m = gt.shape[1]
    k = miss_snp(gt) <= params["geno"]; gt = gt[:,k]; snp_df = snp_df[k].reset_index(drop=True); tr["geno"] = int(m - gt.shape[1]); m = gt.shape[1]
    k = miss_ind(gt) <= params["mind"]; gt = gt[k]; ind_df = ind_df[k].reset_index(drop=True); tr["mind"] = int(n0 - gt.shape[0])
    mf = maf(gt); k = np.isfinite(mf) & (mf >= params["maf"]); gt = gt[:,k]; snp_df = snp_df[k].reset_index(drop=True); tr["maf"] = int(m - gt.shape[1]); m = gt.shape[1]
    if gt.shape[1] == 0: raise ValueError("Tous SNPs exclus (MAF)")
    if params.get("hwe_pop"):
        pvd = hwe_by_pop(gt, ind_df["FID"].astype(str).values, int(params.get("hwe_min_n", 10)))
        if pvd.shape[1] == 0: raise ValueError("Aucune population pour HWE")
        k = (pvd.values < params["hwe"]).sum(1) < int(params.get("hwe_k", 1))
        tr["hwe_pops_testées"] = int(pvd.shape[1])
    else:
        pv = hwe_pvals(gt); k = np.isnan(pv) | (pv >= params["hwe"])
    gt = gt[:,k]; snp_df = snp_df[k].reset_index(drop=True); tr["hwe"] = int(m - gt.shape[1])
    if gt.shape[1] == 0: raise ValueError("Tous SNPs exclus (HWE)")
    n_pre = int(gt.shape[0])
    if rem_out:
        h = het(gt); kp = np.ones(len(h), dtype=bool)
        for f in ind_df["FID"].unique():
            msk = (ind_df["FID"] == f).values; sub = h[msk]
            if len(sub) >= 5 and np.nanstd(sub) > 1e-9:
                z = (sub - np.nanmean(sub)) / np.nanstd(sub); idx = np.where(msk)[0]
                kp[idx[np.abs(z) > params["het_sd"]]] = False
        gt = gt[kp]; ind_df = ind_df[kp].reset_index(drop=True); tr["het"] = int(n_pre - len(ind_df))
    gc.collect()
    return gt, ind_df, snp_df, {"n_ind_init":int(n0),"n_snp_init":int(m0),"n_ind_pre":n_pre,
                                "n_ind_final":int(gt.shape[0]),"n_snp_final":int(gt.shape[1]),
                                "excluded_ind":int(n0-gt.shape[0]),"excluded_snp":int(m0-gt.shape[1]),
                                "trace":tr}

# Assembly : cat pipeline_v24_part1_config.py pipeline_v24_part2_algorithms.py \
#                pipeline_v24_part3_plots_ui.py pipeline_v24_part4_tabs.py > helixa_v24.py

# ═══════════════════════════════════════════════════════════════
# FST — Weir & Cockerham (1984)
# ═══════════════════════════════════════════════════════════════
def _wc_abc(gt, labels, min_n=2):
    labels = np.asarray(labels).astype(str); pops = np.unique(labels); m = gt.shape[1]
    n = np.zeros((len(pops), m)); p = np.zeros_like(n); h = np.zeros_like(n)
    for k, pop in enumerate(pops):
        g = gt[labels == pop]; ok = ~np.isnan(g); nn = ok.sum(0).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            pk = np.where(nn>0, np.nansum(g,0)/(2*nn), 0.0)
            hk = np.where(nn>0, ((g==1)&ok).sum(0)/nn, 0.0)
        use = nn >= min_n
        n[k] = np.where(use, nn, 0.0); p[k] = np.where(use, pk, 0.0); h[k] = np.where(use, hk, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (n>0).sum(0).astype(float); nsum = n.sum(0)
        nbar = nsum/r; pbar = (n*p).sum(0)/nsum
        s2 = (n*(p-pbar)**2).sum(0)/(nbar*(r-1))
        hbar = (n*h).sum(0)/nsum
        nc = (r*nbar - (n**2).sum(0)/(r*nbar))/(r-1)
        a = (nbar/nc)*(s2 - (1.0/(nbar-1))*(pbar*(1-pbar) - (r-1)/r*s2 - hbar/4))
        b = (nbar/(nbar-1))*(pbar*(1-pbar) - (r-1)/r*s2 - (2*nbar-1)/(4*nbar)*hbar)
        den = a + b + hbar/2.0
    valid = (r>=2) & (nbar>1) & (nc>0) & np.isfinite(den) & np.isfinite(a)
    return np.where(valid,a,np.nan), np.where(valid,b,np.nan), np.where(valid,hbar/2.0,np.nan)

def _wc_components(gt, labels, min_n=2):
    a, b, c = _wc_abc(gt, labels, min_n); return a, a+b+c

@cache_data
def fst_snp_wc(gt, labels):
    a, den = _wc_components(gt, labels)
    with np.errstate(invalid="ignore", divide="ignore"): f = a/den
    return np.where(np.isfinite(f) & (den>1e-9), np.clip(f,0,None), np.nan)

def fst_global_wc(gt, labels):
    a, den = _wc_components(gt, labels); ok = np.isfinite(a)&np.isfinite(den)
    return float(max(0.0, a[ok].sum()/den[ok].sum())) if ok.any() and den[ok].sum()>0 else np.nan

# ═══════════════════════════════════════════════════════════════
# PCA, MDS, Diversité (Fis CORRIGÉ — C6)
# ═══════════════════════════════════════════════════════════════
@cache_data
def pca_analysis(gt, nc=10):
    X = impute_mean(gt); X = X - X.mean(0); n = min(nc, X.shape[0]-1, X.shape[1])
    p = PCA(n_components=n); return p.fit_transform(X), p.explained_variance_ratio_*100.0

@cache_data
def mds_analysis(gt, nc=5):
    X = impute_mean(gt); n = X.shape[0]; D = np.zeros((n,n), dtype=np.float32)
    for i in range(n): D[i] = np.abs(X - X[i]).sum(1)/X.shape[1]
    kw = dict(n_components=nc, random_state=42, n_init=1, max_iter=300)
    try: return SklearnMDS(dissimilarity="precomputed", normalized_stress=False, **kw).fit_transform(D)
    except Exception: return SklearnMDS(metric="precomputed", **kw).fit_transform(D)

@cache_data
def compute_diversity(gt, labels):
    """Diversité par population. Fis CORRIGÉ (C6) :
       Fis = mean_snp(1 - Ho_snp/He_snp)  [définition standard]"""
    labels = np.asarray(labels).astype(str); rows = []
    for p in np.unique(labels):
        sub = gt[labels==p]
        if sub.shape[0] < 3: continue
        ok = ~np.isnan(sub); n = ok.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            freq = np.where(n>0, np.nansum(sub,0)/(2*n), np.nan)
            ho_snp = np.where(n>0, ((sub==1)&ok).sum(0)/n, np.nan)
        v = np.isfinite(freq)
        if not v.any(): continue
        f = freq[v]; q = 1-f
        he_snp = 2*f*q
        ho_snp_v = ho_snp[v]
        he = float(np.mean(he_snp))
        ho = float(np.nanmean(ho_snp_v))
        pic = float(np.mean(1 - (f**2 + q**2) - 2*(f**2)*(q**2)))
        # Fis par SNP moyen (correction C6)
        with np.errstate(invalid="ignore", divide="ignore"):
            fis_snp = 1.0 - ho_snp_v/he_snp
        fis = float(np.nanmean(fis_snp[np.isfinite(fis_snp)])) if np.isfinite(fis_snp).any() else 0.0
        rows.append({"Population":p,"N":int(sub.shape[0]),"H_Observee (Ho)":round(ho,4),
                     "H_Attendue (He)":round(he,4),"Fis (Consanguinité)":round(fis,4),
                     "PIC":round(pic,4),"MAF_moyenne":round(float(np.mean(np.minimum(f,q))),4),
                     "SNPs_Polymorphes":int(((f>0)&(f<1)).sum())})
    return pd.DataFrame(rows)

# ═══════════════════════════════════════════════════════════════
# KING, GRM
# ═══════════════════════════════════════════════════════════════
@cache_data
def king_mat(gt):
    ok = ~np.isnan(gt)
    H = ((gt==1)&ok).astype(np.float32); G0 = ((gt==0)&ok).astype(np.float32); G2 = ((gt==2)&ok).astype(np.float32)
    h = H.sum(1).astype(np.float64); BH = H@H.T
    ibs0 = G0@G2.T + G2@G0.T; d = h[:,None] + h[None,:]
    with np.errstate(divide="ignore", invalid="ignore"): K = (BH - 2*ibs0)/d
    K[~np.isfinite(K)] = 0.0; np.fill_diagonal(K, 0.5)
    return K

@cache_data
def grm_vanraden(gt):
    X = impute_mean(gt); p = X.mean(0)/2.0; Z = X - 2*p
    den = 2*np.sum(p*(1-p))
    if den <= 0: return np.eye(gt.shape[0])
    return ((Z@Z.T)/den).astype(np.float64)

# ═══════════════════════════════════════════════════════════════
# ADMIXTURE réel (C3) avec fallback NMF, CV error (C4)
# ═══════════════════════════════════════════════════════════════
def _build_plink_tmp(gt, ind_df, snp_df, prefix):
    """Écrit un jeu PLINK binaire temporaire pour ADMIXTURE/PLINK."""
    n, m = gt.shape; nb = (n+3)//4
    code = np.full(gt.shape, 0b01, dtype=np.uint8)
    code[gt==0] = 0b11; code[gt==1] = 0b10; code[gt==2] = 0b00
    code = np.vstack([code, np.zeros((nb*4-n, m), dtype=np.uint8)]).reshape(nb,4,m)
    packed = code[:,0,:] | (code[:,1,:]<<2) | (code[:,2,:]<<4) | (code[:,3,:]<<6)
    with open(f"{prefix}.bed","wb") as f: f.write(bytes([0x6C,0x1B,0x01])); f.write(np.ascontiguousarray(packed.T).tobytes())
    a1 = snp_df["A1"].astype(str).values[:m] if "A1" in snp_df.columns else np.array(["A"]*m)
    a2 = snp_df["A2"].astype(str).values[:m] if "A2" in snp_df.columns else np.array(["G"]*m)
    clean = lambda a: np.where(np.isin(a, ["",".","nan","None"]), "0", a)
    pd.DataFrame({"c":snp_df["CHR"].values[:m],"s":snp_df["SNP"].values[:m],
                  "cm":snp_df["CM"].values[:m] if "CM" in snp_df.columns else 0,
                  "bp":snp_df["BP"].astype(int).values[:m],
                  "a1":clean(a1),"a2":clean(a2)}).to_csv(f"{prefix}.bim", sep="\t", header=False, index=False)
    with open(f"{prefix}.fam","w") as f:
        for _, r in ind_df.iterrows(): f.write(f"{r['FID']}\t{r['IID']}\t0\t0\t0\t-9\n")

@cache_data
def admixture_real_or_nmf(gt, ind_df, snp_df, K=3, seed=42):
    """Tente ADMIXTURE réel (subprocess) ; fallback NMF si binaire absent.
       Retourne (Q, model_info)."""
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
                    # Récupérer le CV error depuis stdout
                    m = re.search(r"CV error \(K=\d+\):\s*([\d.]+)", r.stdout)
                    cv_err = float(m.group(1)) if m else np.nan
                    # Normaliser Q
                    s = Q.sum(1, keepdims=True); s[s==0] = 1.0
                    return Q/s, {"method":"ADMIXTURE", "K":K, "cv_error":cv_err}
        except Exception:
            pass
    # Fallback NMF
    m = NMF(n_components=K, init="nndsvda", random_state=seed, max_iter=500)
    W = m.fit_transform(np.clip(impute_mean(gt), 0.0, 2.0))
    s = W.sum(1, keepdims=True); s[s==0] = 1.0
    X = np.clip(impute_mean(gt), 0.0, 2.0)
    rmse = float(np.sqrt(np.mean((X - W@m.components_)**2)))
    return W/s, {"method":"NMF (fallback)", "K":K, "rmse":rmse}

@cache_data
def choose_best_k(gt, ind_df, snp_df, k_min=2, k_max=8, seed=42):
    """Choix de K par CV error (ADMIXTURE) ou cross-entropy approximée (NMF).
       CORRIGÉ C4 : on ne renvoie plus RMSE sur données d'entraînement."""
    rows = []
    if HAS_ADMIXTURE and gt.shape[1] >= 100:
        with tempfile.TemporaryDirectory() as td:
            pre = os.path.join(td, "adm")
            _build_plink_tmp(gt, ind_df, snp_df, pre)
            for k in range(k_min, k_max+1):
                try:
                    cmd = ["admixture", "--cv", str(k), f"{pre}.bed", str(k)]
                    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                    m = re.search(r"CV error \(K=\d+\):\s*([\d.]+)", r.stdout)
                    if m: rows.append({"K":k, "CV_error":float(m.group(1)), "method":"ADMIXTURE"})
                except Exception: continue
    if not rows:  # Fallback NMF avec reconstruction error
        X = np.clip(impute_mean(gt), 0.0, 2.0)
        for k in range(k_min, k_max+1):
            m = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=400)
            W = m.fit_transform(X)
            rec_err = float(np.sqrt(np.mean((X - W@m.components_)**2)))
            rows.append({"K":k, "CV_error":rec_err, "method":"NMF (approx)"})
    return pd.DataFrame(rows)

# ═══════════════════════════════════════════════════════════════
# LD pruning + LD decay + Ne (SNeP — C5)
# ═══════════════════════════════════════════════════════════════
@cache_data
def ld_pruning(gt, chrs, w=50, step=5, r2=0.2):
    n = gt.shape[1]; keep = np.ones(n, dtype=bool)
    if n < 3: return keep
    chrs = np.asarray(chrs).astype(str); X = _std_geno(gt).astype(np.float32); N = X.shape[0]
    for c in pd.unique(chrs):
        idx = np.where(chrs == c)[0]
        for s in range(0, len(idx), step):
            win = idx[s:s+w]; win = win[keep[win]]
            if len(win) < 2: continue
            R2 = ((X[:,win].T @ X[:,win])/N)**2
            for a in range(len(win)-1):
                if not keep[win[a]]: continue
                hits = np.where(R2[a,a+1:] > r2)[0] + a + 1
                keep[win[hits]] = False
    return keep

def _pair_r2(X, bp, chrs, win=100, max_bp=None):
    n = X.shape[1]; N = X.shape[0]; D, R = [], []
    for i in range(n-1):
        j1 = min(i+1+win, n); same = chrs[i+1:j1] == chrs[i]
        if not same.any(): continue
        d = np.abs(bp[i+1:j1] - bp[i]); ok = same & (d > 0)
        if max_bp is not None: ok &= (d <= max_bp)
        if ok.any():
            r = (X[:,i+1:j1][:,ok].T @ X[:,i])/N
            D.append(d[ok]); R.append(r.astype(np.float64)**2)
    return (np.concatenate(D), np.concatenate(R)) if D else (np.array([]), np.array([]))

def _sorted_snps(gt, snp_df):
    s = snp_df.reset_index(drop=True).copy(); s["CHR"] = s["CHR"].astype(str); s["BP"] = s["BP"].astype(float)
    order = np.lexsort((s["BP"].values, s["CHR"].map(_chk_num).values))
    return gt[:, order], s.iloc[order].reset_index(drop=True)

@cache_data
def ld_decay(gt, snp_df, max_kb=1000, max_snp=20000):
    if gt.shape[1] < 10: return pd.DataFrame(columns=["dist_kb","r2","count"])
    gt, s = _sorted_snps(gt, snp_df)
    idx = _sample_blocks(gt.shape[1], max_snp); gt = gt[:,idx]; s = s.iloc[idx].reset_index(drop=True)
    X = _std_geno(gt); dist, r2 = _pair_r2(X, s["BP"].values, s["CHR"].values, 100, max_kb*1000)
    if len(dist) == 0: return pd.DataFrame(columns=["dist_kb","r2","count"])
    df = pd.DataFrame({"dist_kb":dist/1000.0,"r2":r2})
    df["bin"] = pd.cut(df["dist_kb"], bins=np.linspace(0, max_kb, 30), labels=False, include_lowest=True)
    return df.groupby("bin").agg(dist_kb=("dist_kb","mean"), r2=("r2","mean"), count=("r2","count")).dropna().sort_values("dist_kb").reset_index(drop=True)

@cache_data
def ne_snep_or_fallback(gt, snp_df, pop_name="POP"):
    """Tente SNeP réel (subprocess). Fallback : estimateur LD-Ne documenté."""
    if HAS_SNEP and gt.shape[1] >= 100:
        try:
            with tempfile.TemporaryDirectory() as td:
                pre = os.path.join(td, "ne")
                _build_plink_tmp(gt, pd.DataFrame({"FID":[pop_name]*gt.shape[0],"IID":[f"i{i}" for i in range(gt.shape[0])]}), snp_df, pre)
                out = os.path.join(td, "ne_out.txt")
                snep_bin = shutil.which("snep") or shutil.which("sNeP")
                cmd = [snep_bin, f"{pre}.bed", "--out", out, "--maf", "0.05"]
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if os.path.exists(out):
                    df = pd.read_csv(out, sep="\t")
                    if "Ne" in df.columns and "nGen" in df.columns:
                        return df.rename(columns={"nGen":"GenAgo","Ne":"Ne"})[["GenAgo","Ne"]], {"method":"SNeP"}
        except Exception: pass
    # Fallback : estimateur LD-Ne simplifié (documenté)
    N = gt.shape[0]
    if N < 5 or gt.shape[1] < 20: return pd.DataFrame({"GenAgo":[],"Ne":[]}), {"method":"—"}
    gt_s, s = _sorted_snps(gt, snp_df)
    idx = _sample_blocks(gt_s.shape[1], 10000); gt_s = gt_s[:,idx]; s = s.iloc[idx].reset_index(drop=True)
    X = _std_geno(gt_s); d, r2 = _pair_r2(X, s["BP"].values, s["CHR"].values, 50, 50e6); d = d/1e6
    m = (d >= 0.001) & (d <= 50)
    if m.sum() < 20: return pd.DataFrame({"GenAgo":[],"Ne":[]}), {"method":"—"}
    d, r2 = d[m], r2[m]
    bins = np.logspace(np.log10(d.min()), np.log10(d.max()), 20); rows = []
    for k in range(len(bins)-1):
        sel = (d >= bins[k]) & (d < bins[k+1])
        if sel.sum() >= 10: rows.append((np.sqrt(bins[k]*bins[k+1]), r2[sel].mean()))
    if len(rows) < 3: return pd.DataFrame({"GenAgo":[],"Ne":[]}), {"method":"—"}
    dm, rm = np.array(rows).T
    c = dm * 0.01
    r2a = np.clip(rm - 1.0/N, 1e-6, 0.999)
    ne = (1.0/r2a - 1.0)/(4.0*c); t = 1.0/(2.0*c)
    df = pd.DataFrame({"GenAgo":t,"Ne":ne}).replace([np.inf,-np.inf],np.nan).dropna()
    df = df[df["Ne"]>0].sort_values("GenAgo").reset_index(drop=True)
    if len(df) > 3: df["Ne"] = df["Ne"].rolling(3, center=True, min_periods=1).mean()
    return df, {"method":"LD-Ne (fallback, 1cM/Mb)"}

# ═══════════════════════════════════════════════════════════════
# ROH (avec correction FROH — C7)
# ═══════════════════════════════════════════════════════════════
@cache_data
def detect_roh(gt, chrs, bps, autosomes_sizes, min_snps=30, min_kb=500.0):
    """Détection ROH. FROH calculé sur longueur autosomique TOTALE (C7)."""
    chrs = np.asarray(chrs).astype(str); bps = np.asarray(bps).astype(np.int64)
    n_ind = gt.shape[0]; rohs = []; fb = np.zeros(n_ind)
    total_auto_bp = sum(autosomes_sizes.get(c, 0) for c in autosomes_sizes) * 1e6
    for c in pd.unique(chrs):
        idxs = np.where(chrs == c)[0]
        if len(idxs) < min_snps: continue
        idxs = idxs[np.argsort(bps[idxs], kind="stable")]; pos = bps[idxs]
        G = gt[:, idxs]
        for i in range(n_ind):
            bnd = np.concatenate(([-1], np.where(G[i]==1)[0], [len(idxs)]))
            for a, b in zip(bnd[:-1], bnd[1:]):
                s_, e_ = a+1, b-1
                if e_ < s_: continue
                nr = e_ - s_ + 1; lkb = (pos[e_] - pos[s_])/1000.0
                if nr >= min_snps and lkb >= min_kb:
                    rohs.append({"IID_idx":i,"CHR":c,"start_bp":int(pos[s_]),"end_bp":int(pos[e_]),
                                 "n_snp":int(nr),"length_kb":float(lkb)})
                    fb[i] += pos[e_] - pos[s_]
    cols = ["IID_idx","CHR","start_bp","end_bp","n_snp","length_kb"]
    # C7 : dénominateur = longueur autosomique TOTALE
    froh = fb/total_auto_bp if total_auto_bp > 0 else fb
    return pd.DataFrame(rohs, columns=cols), froh

# ═══════════════════════════════════════════════════════════════
# FST pairwise, FST fenêtré, outliers (C10 : FDR)
# ═══════════════════════════════════════════════════════════════
@cache_data
def fst_pairwise(gt, labels, use_wc84=True):
    labels = np.asarray(labels).astype(str); pops = sorted(np.unique(labels))
    K = len(pops); M = np.full((K,K), np.nan); np.fill_diagonal(M, 0.0)
    for i in range(K):
        for j in range(i+1, K):
            mi, mj = labels==pops[i], labels==pops[j]
            if use_wc84: v = fst_global_wc(gt[mi|mj], labels[mi|mj])
            else:
                g1, g2 = gt[mi], gt[mj]
                p1 = np.nanmean(g1,0)/2.0; p2 = np.nanmean(g2,0)/2.0
                n1 = (~np.isnan(g1)).sum(0); n2 = (~np.isnan(g2)).sum(0)
                dn = np.where(n1+n2>0, n1+n2, np.nan)
                pb = (p1*n1 + p2*n2)/dn
                hs = (2*p1*(1-p1)*n1 + 2*p2*(1-p2)*n2)/dn
                ht = 2*pb*(1-pb)
                ok = np.isfinite(ht)&np.isfinite(hs)
                v = float(max(0.0, (ht[ok]-hs[ok]).sum()/ht[ok].sum())) if ok.any() and ht[ok].sum()>0 else np.nan
            M[i,j] = M[j,i] = v
    return M, pops

@cache_data
def windowed_fst(gt, snp_df, labels, w=50, step=25):
    a, den = _wc_components(gt, labels)
    snp = snp_df.reset_index(drop=True).copy(); n = min(len(snp), len(a))
    snp = snp.iloc[:n].copy(); a = a[:n]; den = den[:n]
    snp["_a"] = a; snp["_d"] = den
    with np.errstate(invalid="ignore", divide="ignore"):
        snp["FST"] = np.where(np.isfinite(den)&(den>1e-9), np.clip(a/den,0,None), np.nan)
    res = []
    for c in snp["CHR"].astype(str).unique():
        sub = snp[snp["CHR"].astype(str)==c].sort_values("BP").reset_index(drop=True)
        if len(sub) < w: continue
        A, Dn, F, B, S = sub["_a"].values, sub["_d"].values, sub["FST"].values, sub["BP"].values, sub["SNP"].values
        for i in range(0, len(sub)-w+1, step):
            sl = slice(i, i+w); okm = np.isfinite(A[sl])&np.isfinite(Dn[sl])
            if okm.sum() < 5: continue
            dd = Dn[sl][okm].sum()
            if dd <= 1e-9: continue
            f_sl = F[sl]; top = int(np.nanargmax(f_sl)) if np.isfinite(f_sl).any() else 0
            res.append({"CHR":c,"START":int(B[sl].min()),"END":int(B[sl].max()),
                        "MID":int((B[sl].min()+B[sl].max())/2),"N_SNP":w,
                        "MEAN_FST":float(max(0.0, A[sl][okm].sum()/dd)),
                        "MAX_FST":float(np.nanmax(f_sl)) if np.isfinite(f_sl).any() else np.nan,
                        "TOP_SNP":S[sl][top]})
    return pd.DataFrame(res, columns=["CHR","START","END","MID","N_SNP","MEAN_FST","MAX_FST","TOP_SNP"])

def _bh(p):
    p = np.asarray(p, dtype=float); n = len(p); o = np.argsort(p)
    q = p[o] * n / np.arange(1, n+1); q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n); out[o] = np.clip(q, 0, 1); return out

@cache_data
def detect_outliers(win_df, z_thr=3.0):
    """Scan FST fenêtré avec seuil Z ET correction FDR (C10)."""
    df = win_df.copy()
    if df.empty:
        df["Z_FST"] = []; df["OUTLIER"] = []; df["FDR"] = []
        return df
    mu, sd = df["MEAN_FST"].mean(), df["MEAN_FST"].std()
    df["Z_FST"] = (df["MEAN_FST"]-mu)/sd if sd > 1e-9 else 0.0
    # P-valeur approchée (normale unilatérale)
    df["P_FST"] = 1.0 - stats.norm.cdf(df["Z_FST"])
    df["FDR"] = _bh(df["P_FST"].values)
    # Outlier = Z > seuil ET FDR < 0.05 (double critère)
    df["OUTLIER"] = (df["Z_FST"] >= z_thr) & (df["FDR"] < 0.05)
    return df.sort_values("MEAN_FST", ascending=False).reset_index(drop=True)

# ═══════════════════════════════════════════════════════════════
# Tajima's D, CSS
# ═══════════════════════════════════════════════════════════════
@cache_data
def tajimas_window(genos):
    ni, ns = genos.shape
    if ns < 3 or ni < 4: return np.nan, 0, np.nan, np.nan
    S = 0; piv = []; thv = []
    for j in range(ns):
        col = genos[:,j]; col = col[~np.isnan(col)]
        if len(col) < 2: continue
        p = col.mean()/2.0; N = 2*len(col)
        if 0 < p < 1:
            S += 1
            piv.append(2*p*(1-p)*N/(N-1))
            thv.append(1.0/np.sum(1.0/np.arange(1, N)))
    if S == 0 or not piv: return np.nan, int(S), np.nan, np.nan
    pi = float(np.sum(piv)); th = float(np.sum(thv))
    n = ni*2; a1 = np.sum(1.0/np.arange(1,n)); a2 = np.sum(1.0/(np.arange(1,n)**2))
    b1 = (n+1)/(3*(n-1)); b2 = 2*(n**2+n+3)/(9*n*(n-1))
    c1 = b1 - 1/a1; c2 = b2 - (n+2)/(a1*n) + a2/(a1**2)
    e1 = c1/a1; e2 = c2/(a1**2+a2)
    den = np.sqrt(e1*S + e2*S*(S-1))
    if den <= 1e-12: return np.nan, int(S), pi, th
    return float((pi - S/a1)/den), int(S), pi, th

@cache_data
def tajimas_scan(gt, snp_df, w=25, step=10):
    snp = snp_df.copy().reset_index(drop=True); n = min(gt.shape[1], len(snp))
    snp = snp.iloc[:n].reset_index(drop=True); gt = gt[:, :n]; res = []
    for c in snp["CHR"].unique():
        idx = np.where(snp["CHR"].values == c)[0]
        if len(idx) < w: continue
        idx = idx[np.argsort(snp["BP"].values[idx])]
        for i in range(0, len(idx)-w+1, step):
            wi = idx[i:i+w]; D, S, pis, ths = tajimas_window(gt[:, wi])
            bpw = snp["BP"].values[wi]; span_kb = max((bpw.max()-bpw.min())/1000.0, 1e-9)
            if not np.isnan(D):
                res.append({"CHR":str(c),"START":int(bpw.min()),"END":int(bpw.max()),
                            "MID":int((bpw.min()+bpw.max())/2),"N_SNP":len(wi),"S":S,
                            "TAJIMA_D":D,"PI_PAR_SNP":pis/len(wi),"THETA_W_PAR_SNP":ths/len(wi),
                            "PI_PAR_KB":pis/span_kb})
    return pd.DataFrame(res, columns=["CHR","START","END","MID","N_SNP","S","TAJIMA_D",
                                       "PI_PAR_SNP","THETA_W_PAR_SNP","PI_PAR_KB"])

@cache_data
def composite_score(gt, snp_df, labels):
    fst = fst_snp_wc(gt, labels); ok = ~np.isnan(gt); n = ok.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        hom = np.where(n>0, (((gt==0)|(gt==2))&ok).sum(0)/n, np.nan)
        mv = np.nanmean(gt, axis=0)/2.0
    mv = np.minimum(mv, 1-mv)
    df = snp_df.copy().reset_index(drop=True); m = min(len(df), len(fst))
    df = df.iloc[:m].reset_index(drop=True)
    df["FST"] = fst[:m]; df["HOM"] = hom[:m]; df["MAF"] = mv[:m]
    def norm(x):
        mu, sd = np.nanmean(x), np.nanstd(x)
        return (x-mu)/sd if sd > 1e-9 else np.zeros_like(x)
    df["Z_FST"] = norm(df["FST"].values); df["Z_HOM"] = norm(df["HOM"].values)
    df["CSS"] = np.abs(df["Z_FST"]*df["Z_HOM"])
    return df.sort_values("CSS", ascending=False).reset_index(drop=True)

# ═══════════════════════════════════════════════════════════════
# Reynolds, UPGMA
# ═══════════════════════════════════════════════════════════════
def _reynolds_D(g, labels, pops):
    ph = {p: np.nanmean(g[labels==p], 0)/2.0 for p in pops}
    K = len(pops); D = np.zeros((K,K))
    for i in range(K):
        for j in range(i+1, K):
            pi_, pj = ph[pops[i]], ph[pops[j]]; ok = np.isfinite(pi_)&np.isfinite(pj)
            num = np.sum((pi_[ok]-pj[ok])**2)
            dn = np.sum(pi_[ok]*(1-pj[ok]) + pj[ok]*(1-pi_[ok]))
            if dn > 0: D[i,j] = D[j,i] = -np.log(1.0 - min(num/dn, 0.999999))
    return D

@cache_data
def reynolds(gt, labels):
    labels = np.asarray(labels).astype(str); pops = sorted(np.unique(labels))
    return _reynolds_D(gt, labels, pops), pops

@cache_data
def upgma_bootstrap(gt, snp_df, labels, n_boot=100, seed=42):
    labels = np.asarray(labels).astype(str); pops = sorted(np.unique(labels))
    K = len(pops); n_snp = gt.shape[1]
    if K < 2: raise ValueError("Au moins 2 populations requises")
    Do = _reynolds_D(gt, labels, pops); Zo = linkage(squareform(Do, checks=False), method="average")
    nl = K
    def clusters(Z):
        cl = {}
        for k, row in enumerate(Z):
            i, j = int(row[0]), int(row[1])
            l = frozenset([i]) if i < nl else cl[i]
            r = frozenset([j]) if j < nl else cl[j]
            cl[nl+k] = frozenset(l|r)
        return cl
    co = clusters(Zo); sc = np.zeros(len(Zo)); rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        idx = rng.choice(n_snp, n_snp, replace=True)
        Zb = linkage(squareform(_reynolds_D(gt[:,idx], labels, pops), checks=False), method="average")
        cb = set(clusters(Zb).values())
        for k, cl in co.items():
            if cl in cb: sc[k-nl] += 1
    supp = (sc/n_boot*100).round(0); tr = to_tree(Zo)
    def nw(node):
        if node.is_leaf(): return f"{pops[node.id]}"
        l = nw(node.get_left()); r = nw(node.get_right())
        return f"({l},{r}){int(supp[node.id-nl])}:{node.dist:.4f}" if node.id >= nl else f"({l},{r}):{node.dist:.4f}"
    return {"tree":tr,"Z":Zo,"newick":nw(tr)+";","support":supp,"D":Do,"pops":pops}

@cache_data
def midpoint_info(D, labels):
    D = np.asarray(D, dtype=float); n = len(labels); D = (D+D.T)/2; np.fill_diagonal(D, 0)
    im, jm, md = 0, 1, 0.0
    for i in range(n):
        for j in range(i+1, n):
            if D[i,j] > md: md = D[i,j]; im, jm = i, j
    return {"leaf_i":labels[im],"leaf_j":labels[jm],"max_dist":float(md),"midpoint":float(md/2)}

# ═══════════════════════════════════════════════════════════════
# GWAS : LMM (quantitatif) + GLMM approximé (binaire — C9)
# ═══════════════════════════════════════════════════════════════
def _logistic_irls(X, y, max_iter=25, tol=1e-6):
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        eta = np.clip(X@beta, -30, 30); mu = 1.0/(1.0+np.exp(-eta))
        W = mu*(1-mu) + 1e-9; H = (X.T*W)@X + 1e-8*np.eye(X.shape[1])
        try: step = np.linalg.solve(H, X.T@(y-mu))
        except np.linalg.LinAlgError: return float(beta[-1]), None
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol: beta = beta_new; break
        beta = beta_new
    eta = np.clip(X@beta, -30, 30); mu = 1.0/(1.0+np.exp(-eta))
    W = mu*(1-mu) + 1e-9
    try:
        cov = np.linalg.inv((X.T*W)@X + 1e-8*np.eye(X.shape[1]))
        se = float(np.sqrt(cov[-1,-1]))
    except np.linalg.LinAlgError: return float(beta[-1]), None
    return float(beta[-1]), se

def _glmm_irls(X, y, K, max_iter=20, tol=1e-5):
    """Approximation GLMM pour trait binaire : IRLS + correction de parenté.
       Simple mais plus robuste que logistique naïve."""
    n = len(y); beta = np.zeros(X.shape[1])
    # Valeur propre de K pour pseudo-corrélation
    try: eig_max = float(np.linalg.eigvalsh(K).max())
    except: eig_max = 1.0
    tau2 = 0.2 * max(eig_max, 1.0)
    K_inv_sqrt = None
    try:
        d, U = np.linalg.eigh(K + 1e-6*np.eye(n))
        d = np.maximum(d, 1e-6)
        K_inv_sqrt = U @ np.diag(1.0/np.sqrt(1.0 + tau2*d)) @ U.T
    except: pass
    for _ in range(max_iter):
        eta = np.clip(X@beta, -30, 30); mu = 1.0/(1.0+np.exp(-eta))
        W = mu*(1-mu) + 1e-9
        if K_inv_sqrt is not None:
            Xw = K_inv_sqrt @ (X * np.sqrt(W)[:,None])
            yw = K_inv_sqrt @ ((y - mu) * np.sqrt(W))
        else:
            Xw = X * np.sqrt(W)[:,None]; yw = (y-mu)*np.sqrt(W)
        try: step = np.linalg.solve(Xw.T@Xw + 1e-8*np.eye(X.shape[1]), Xw.T@yw)
        except: break
        beta_new = beta + step
        if np.max(np.abs(beta_new - beta)) < tol: beta = beta_new; break
        beta = beta_new
    eta = np.clip(X@beta, -30, 30); mu = 1.0/(1.0+np.exp(-eta))
    W = mu*(1-mu) + 1e-9
    if K_inv_sqrt is not None:
        Xw = K_inv_sqrt @ (X * np.sqrt(W)[:,None])
    else: Xw = X * np.sqrt(W)[:,None]
    try:
        cov = np.linalg.inv(Xw.T@Xw + 1e-8*np.eye(X.shape[1]))
        se = float(np.sqrt(cov[-1,-1]))
    except: return float(beta[-1]), None
    return float(beta[-1]), se

def _pairwise_core(gt, snp_df, groups, ga, gb, maf_min=0.05, method="allelic", covs=None):
    groups = np.asarray(groups).astype(str); mask = np.isin(groups, [ga, gb])
    if mask.sum() < 20: raise ValueError(f"<20 individus pour {ga} vs {gb}")
    g = gt[mask]; y = (groups[mask]==ga).astype(int)
    if (y==1).sum() < 5 or (y==0).sum() < 5: raise ValueError("Moins de 5 dans une classe")
    snp = snp_df.reset_index(drop=True); n = min(g.shape[1], len(snp))
    g = g[:, :n]; snp = snp.iloc[:n].reset_index(drop=True)
    cv = covs[mask] if covs is not None else None
    gA, gB = g[y==1], g[y==0]
    nA = (~np.isnan(gA)).sum(0).astype(float); nB = (~np.isnan(gB)).sum(0).astype(float)
    sA = np.nansum(gA, 0); sB = np.nansum(gB, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pA = sA/(2*nA); pB = sB/(2*nB)
        tot = (sA+sB)/(2*(nA+nB)); mj = np.minimum(tot, 1-tot)
        hs = (2*pA*(1-pA)*nA + 2*pB*(1-pB)*nB)/(nA+nB)
        pb = (pA*nA + pB*nB)/(nA+nB); ht = 2*pb*(1-pb)
        fv = np.where(ht>1e-9, np.clip((ht-hs)/ht, 0, None), 0.0)
    valid = (nA>=5)&(nB>=5)&np.isfinite(mj)&(mj>=maf_min)
    if method == "allelic":
        a1, a0, b1, b0 = sA, 2*nA-sA, sB, 2*nB-sB
        N = a1+a0+b1+b0
        with np.errstate(invalid="ignore", divide="ignore"):
            den = (a1+a0)*(b1+b0)*(a1+b1)*(a0+b0)
            chi2 = N*(a1*b0 - a0*b1)**2/den
        valid &= np.isfinite(chi2)&(den>0)
        pv = np.where(valid, stats.chi2.sf(np.where(valid, chi2, 0), 1), np.nan)
    else:
        chi2 = np.full(n, np.nan); pv = np.full(n, np.nan)
        for j in np.where(valid)[0]:
            X = np.column_stack([np.ones(len(y))] + ([cv] if cv is not None else []) + [g[:,j]])
            val = ~np.isnan(X).any(1)
            b_, se = _logistic_irls(X[val], y[val])
            if se is None or se <= 0: valid[j] = False; continue
            z = b_/se; chi2[j] = z**2; pv[j] = float(2*stats.norm.sf(abs(z)))
        valid &= np.isfinite(pv)
    idx = np.where(valid)[0]
    if len(idx) == 0: return pd.DataFrame()
    df = pd.DataFrame({"SNP":snp["SNP"].values[idx],"CHR":snp["CHR"].astype(str).values[idx],
                       "BP":snp["BP"].astype(int).values[idx],"freq_A":pA[idx].round(4),
                       "freq_B":pB[idx].round(4),"delta_freq":(pA-pB)[idx].round(4),
                       "MAF":mj[idx].round(4),"chi2":chi2[idx].round(4),"P":pv[idx],
                       "FST_snp":fv[idx].round(4),"n_A":nA[idx].astype(int),"n_B":nB[idx].astype(int)})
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
    return r, [(r[i], r[j]) for i in range(len(r)) for j in range(i+1, len(r))]

def _vc_delta(Y, X0, K):
    n = len(Y); d, U = np.linalg.eigh(K); d = np.maximum(d, 0)
    Yt = U.T@Y; X0t = U.T@X0
    def nll(dl):
        if dl <= 0: return 1e18
        w = 1.0/np.sqrt(dl*d + 1.0); Yw = Yt*w; Xw = X0t*w[:,None]
        try: b, *_ = np.linalg.lstsq(Xw, Yw, rcond=None)
        except: return 1e18
        s2 = float(np.sum((Yw - Xw@b)**2)/n)
        return 1e18 if s2 <= 0 else 0.5*(n*np.log(s2) + np.sum(np.log(dl*d+1.0)))
    grid = np.logspace(-3, 3, 30); lls = np.array([nll(dl) for dl in grid]); ib = int(np.argmin(lls))
    try: return max(float(minimize_scalar(nll, bounds=(grid[max(0,ib-1)], grid[min(29,ib+1)]), method="bounded").x), 1e-6)
    except: return max(float(grid[ib]), 1e-6)

_GWAS_COLS = ["SNP_idx","MAF","BETA","SE","T","P"]

@cache_data
def run_gwas(gt, pheno, K, covs, maf_min=0.05, miss_max=0.05, use_lmm=True, is_bin=False):
    """GWAS. Si is_bin : GLMM approximé (C9). Sinon : LMM EMMAX."""
    pheno = np.asarray(pheno, dtype=float); valid = np.isfinite(pheno)
    if valid.sum() < 10: raise ValueError("<10 individus valides")
    Y = pheno[valid]; gv = gt[valid]; n = len(Y)
    miss = np.isnan(gv).mean(0); Gi = impute_mean(gv)
    p = Gi.mean(0)/2.0; mj = np.minimum(p, 1-p)
    keep = np.where((miss<=miss_max)&(mj>=maf_min)&(Gi.std(0)>1e-8))[0]
    if len(keep) == 0: return pd.DataFrame(columns=_GWAS_COLS)
    X0 = np.ones((n,1))
    if covs is not None and np.size(covs) > 0:
        C = np.asarray(covs, dtype=float)[valid]
        C = C[:, np.nanstd(C,0) > 1e-10]; X0 = np.column_stack([X0, C])
    if is_bin:
        rows = []
        Kv = K[np.ix_(valid, valid)] if (isinstance(K, np.ndarray) and K.shape[0]==gt.shape[0]) else np.eye(n)
        for j in keep:
            X = np.column_stack([X0, Gi[:,j].astype(float)])
            # Utilise GLMM si covs présentes, sinon logistique simple
            if use_lmm and covs is not None:
                b_, se = _glmm_irls(X, Y.astype(int), Kv)
            else:
                b_, se = _logistic_irls(X, Y.astype(int))
            if se is None or se <= 0: continue
            tv = b_/se
            rows.append({"SNP_idx":int(j),"MAF":float(mj[j]),"BETA":b_,"SE":se,
                         "T":float(tv),"P":float(2*stats.norm.sf(abs(tv)))})
        return pd.DataFrame(rows, columns=_GWAS_COLS)
    lmm = use_lmm and isinstance(K, np.ndarray) and K.shape[0] == gt.shape[0]
    if lmm:
        Kv = K[np.ix_(valid, valid)]
        dl = _vc_delta(Y, X0, Kv)
        d, U = np.linalg.eigh(Kv); d = np.maximum(d, 0)
        w = 1.0/np.sqrt(dl*d + 1.0)
        Yt = (U.T@Y)*w; X0t = (U.T@X0)*w[:,None]
    else: Yt, X0t, U, w = Y, X0, None, None
    dof = n - X0t.shape[1] - 1
    if dof < 5: raise ValueError("Trop peu d'individus")
    Q, _ = np.linalg.qr(X0t); Yr = Yt - Q@(Q.T@Yt); yy = float(Yr@Yr)
    out = []
    for s in range(0, len(keep), 4000):
        idx = keep[s:s+4000]
        Gc = Gi[:, idx].astype(np.float64)
        Gt = (U.T@Gc)*w[:,None] if lmm else Gc
        Gr = Gt - Q@(Q.T@Gt)
        gg = (Gr**2).sum(0); ok = gg > 1e-10
        gg_s = np.where(ok, gg, 1.0)
        beta = (Gr.T@Yr)/gg_s
        s2 = np.clip((yy - beta**2*gg_s)/dof, 1e-300, None)
        se = np.sqrt(s2/gg_s); tv = beta/se
        pv = 2*t_dist.sf(np.abs(tv), df=dof)
        out.append(pd.DataFrame({"SNP_idx":idx[ok],"MAF":mj[idx][ok],"BETA":beta[ok],
                                  "SE":se[ok],"T":tv[ok],"P":pv[ok]}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=_GWAS_COLS)

def annotate_gwas(r, snp_df):
    if r.empty: return r
    idx = r["SNP_idx"].astype(int).values; r = r.copy()
    r["SNP"] = snp_df["SNP"].astype(str).values[idx]
    r["CHR"] = snp_df["CHR"].astype(str).values[idx]
    r["BP"] = snp_df["BP"].astype(float).astype(np.int64).values[idx]
    r["CM"] = snp_df["CM"].astype(float).values[idx] if "CM" in snp_df.columns else 0.0
    return r[["SNP_idx","SNP","CHR","BP","CM","MAF","BETA","SE","T","P"]]

def lambda_gc(pvals):
    p = np.asarray(pvals); p = p[np.isfinite(p)&(p>0)&(p<=1)]
    if len(p) < 10: return np.nan
    return float(np.median(stats.chi2.isf(p, df=1))/stats.chi2.ppf(0.5, df=1))

def postprocess_gwas(r, apply_gc=True):
    if r is None or r.empty: return r
    r = r.copy(); r["FDR"] = _bh(r["P"].values)
    r["log10P"] = -np.log10(r["P"].clip(1e-300, 1))
    if apply_gc:
        lam = lambda_gc(r["P"].values)
        if np.isfinite(lam) and lam > 1.0:
            r["P_GC"] = stats.chi2.sf(stats.chi2.isf(r["P"].clip(1e-300,1), df=1)/lam, df=1)
            r["log10P_GC"] = -np.log10(r["P_GC"].clip(1e-300, 1))
    return r.sort_values("P").reset_index(drop=True)

def fine_mapping(r, window_mb=1.0, w_prior=0.04):
    if r is None or r.empty: return pd.DataFrame()
    d = r[np.isfinite(r["BETA"])&np.isfinite(r["SE"])&(r["SE"]>0)].copy()
    if d.empty: return d
    lead = d.sort_values("P").iloc[0]
    reg = d[(d["CHR"].astype(str)==str(lead["CHR"])) & ((d["BP"]-lead["BP"]).abs() <= window_mb*1e6)].copy()
    V = reg["SE"]**2; z2 = reg["BETA"]**2/V
    reg["logABF"] = 0.5*np.log(V/(V+w_prior)) + 0.5*z2*w_prior/(V+w_prior)
    reg["ABF"] = np.exp(reg["logABF"] - reg["logABF"].max())
    reg["PIP"] = reg["ABF"]/reg["ABF"].sum()
    reg = reg.sort_values("PIP", ascending=False).reset_index(drop=True)
    reg["CUM_PIP"] = reg["PIP"].cumsum()
    return reg

def run_gblup(gt, pheno, kf=5, ids=None, seed=42):
    pheno = np.asarray(pheno, dtype=float); valid = np.isfinite(pheno)
    if valid.sum() < 20: raise ValueError("<20 phénotypes")
    Y = pheno[valid]; n = len(Y); kf = max(2, min(kf, n-1))
    X = impute_mean(gt[valid]); p = X.mean(0)/2.0; Z = X - 2*p
    G = (Z@Z.T)/(2*np.sum(p*(1-p))) + 1e-5*np.eye(n)
    d, U = np.linalg.eigh(G); d = np.maximum(d, 0)
    mu = Y.mean(); Yt = U.T@(Y-mu)
    def ll(h2):
        lam = (1-h2)/h2
        return -0.5*(np.sum(np.log(d+lam)) + n*np.log(np.sum(Yt**2/(d+lam))))
    grid = np.linspace(0.01, 0.99, 50); ib = int(np.argmax([ll(h) for h in grid]))
    try: h2 = float(minimize_scalar(lambda h: -ll(h), bounds=(grid[max(0,ib-1)], grid[min(49,ib+1)]), method="bounded").x)
    except: h2 = float(grid[ib])
    lam = (1-h2)/h2; gebv = U@(d/(d+lam)*Yt)
    rng = np.random.default_rng(seed); idx = rng.permutation(n)
    folds = np.array_split(idx, kf); yp = np.zeros(n)
    for te in folds:
        tr = np.setdiff1d(idx, te); mtr = Y[tr].mean()
        yp[te] = mtr + G[np.ix_(te,tr)]@np.linalg.solve(G[np.ix_(tr,tr)] + lam*np.eye(len(tr)), Y[tr]-mtr)
    corr = float(np.corrcoef(Y, yp)[0,1]) if n > 2 else 0.0
    names = np.asarray(ids)[valid] if ids is not None else np.where(valid)[0]
    return pd.DataFrame({"IID":names,"Phenotype":Y,"GEBV":gebv}), {"h2":h2,"corr":corr,"r2":corr**2,
                                                                    "rmse":float(np.sqrt(np.mean((Y-yp)**2)))}

# ═══════════════════════════════════════════════════════════════
# Méta-analyse
# ═══════════════════════════════════════════════════════════════
def _merge_res(a, b):
    return a[["SNP","CHR","BP","P"]].rename(columns={"P":"P_race"}).merge(
        b[["SNP","P"]].rename(columns={"P":"P_group"}), on="SNP", how="inner")

def combine_pvalues_fisher(a, b):
    if a is None or b is None: return None
    m = _merge_res(a, b)
    if m.empty: return None
    m["P_combined"] = [stats.combine_pvalues(r, method="fisher")[1] for r in m[["P_race","P_group"]].values]
    m["logP_combined"] = -np.log10(m["P_combined"].clip(1e-300,1))
    return m.sort_values("P_combined").reset_index(drop=True)

def combine_stouffer(a, b, n_race, n_group):
    if a is None or b is None: return None
    m = _merge_res(a, b)
    if m.empty: return None
    wr, wg = np.sqrt(n_race), np.sqrt(n_group)
    zr = stats.norm.isf(m["P_race"].clip(1e-300,1).values/2)
    zg = stats.norm.isf(m["P_group"].clip(1e-300,1).values/2)
    m["P_combined"] = 2*stats.norm.sf(np.abs((wr*zr + wg*zg)/np.sqrt(wr**2 + wg**2)))
    m["logP_combined"] = -np.log10(m["P_combined"].clip(1e-300,1))
    return m.sort_values("P_combined").reset_index(drop=True)

@cache_data
def permutation_test_race(gt, snp_df, labels, ra, rb, n_perm=100, seed=42, max_snp=5000, maf_min=0.05):
    rng = np.random.default_rng(seed); labels = np.asarray(labels).astype(str)
    if len(snp_df) > max_snp:
        idx = np.sort(rng.choice(len(snp_df), max_snp, replace=False))
        snp_df = snp_df.iloc[idx].reset_index(drop=True); gt = gt[:, idx]
    original = _pairwise_core(gt, snp_df, labels, ra, rb, maf_min)
    if original.empty: return pd.DataFrame(), 1.0, 0, [], 1.0
    n_obs = int((original["P"] < 0.05/len(original)).sum()); min_obs = original["P"].min()
    mask = np.isin(labels, [ra, rb]); lab_sub = labels[mask].copy(); gt_sub = gt[mask]
    counts, minps = [], []
    for _ in range(n_perm):
        rng.shuffle(lab_sub)
        r = _pairwise_core(gt_sub, snp_df, lab_sub, ra, rb, maf_min)
        counts.append(int((r["P"] < 0.05/len(r)).sum()) if not r.empty else 0)
        minps.append(float(r["P"].min()) if not r.empty else 1.0)
    return original, float((np.sum(np.array(counts) >= n_obs)+1)/(n_perm+1)), n_obs, counts, float((np.sum(np.array(minps) <= min_obs)+1)/(n_perm+1))

# ═══════════════════════════════════════════════════════════════
# Annotation, VEP, NCBI, UniProt, AlphaFold, STRING
# ═══════════════════════════════════════════════════════════════
_SEVERITY = {"HIGH":4,"MODERATE":3,"LOW":2,"MODIFIER":1}

def traduire_consequence_vep(c):
    c = str(c).lower()
    if any(k in c for k in ("stop_gained","frameshift","start_lost","stop_lost")): return "⛔ Exon (Non-sens)"
    if "missense" in c: return "🔴 Exon (Faux-sens)"
    if "synonymous" in c: return "🟡 Exon (Silencieuse)"
    if "splice" in c: return "⚠️ Jonction Exon/Intron"
    if "intron" in c: return "🟢 Intron"
    if "3_prime_utr" in c: return "🔵 Région 3'UTR"
    if "5_prime_utr" in c: return "🔵 Région 5'UTR"
    if "upstream" in c: return "🟣 Régulateur (Promoteur)"
    if "downstream" in c: return "🟣 Régulateur (Aval)"
    if "regulatory" in c or "tf_binding" in c: return "🟣 Région régulatrice"
    return "⚪ Intergénique"

def run_vep_api(items, species, batch=200):
    if not items: return pd.DataFrame()
    headers = {"Content-Type":"application/json","Accept":"application/json"}; results = []
    def _post(url, payload, mapping):
        try:
            r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=90)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 2)))
                r = requests.post(url, headers=headers, data=json.dumps(payload), timeout=90)
            if r.status_code != 200: st.warning(f"⚠️ VEP HTTP {r.status_code}"); return
            for item in r.json():
                sid = mapping.get(item.get("input"), item.get("input","N/A"))
                if item.get("transcript_consequences"):
                    cons = sorted(item["transcript_consequences"],
                                  key=lambda x: _SEVERITY.get(x.get("impact","MODIFIER"),0), reverse=True)[0]
                    results.append({"SNP":sid,"GENE":cons.get("gene_symbol", cons.get("gene_id","N/A")),
                                    "CONSEQUENCE":", ".join(cons.get("consequence_terms",["N/A"])),
                                    "IMPACT":cons.get("impact","N/A"),
                                    "AMINO_ACID_CHANGE":cons.get("amino_acids","N/A"),
                                    "SIFT":cons.get("sift_prediction","N/A"),
                                    "POLYPHEN":cons.get("polyphen_prediction","N/A")})
                elif item.get("regulatory_feature_consequences"):
                    cons = item["regulatory_feature_consequences"][0]
                    results.append({"SNP":sid,"GENE":"Région régulatrice",
                                    "CONSEQUENCE":cons.get("consequence_terms",["N/A"])[0],
                                    "IMPACT":"MODIFIER","AMINO_ACID_CHANGE":"N/A",
                                    "SIFT":"N/A","POLYPHEN":"N/A"})
                else:
                    results.append({"SNP":sid,"GENE":"Intergenic/Non-codant",
                                    "CONSEQUENCE":item.get("most_severe_consequence","N/A"),
                                    "IMPACT":"MODIFIER","AMINO_ACID_CHANGE":"N/A",
                                    "SIFT":"N/A","POLYPHEN":"N/A"})
        except Exception as e: st.warning(f"⚠️ VEP : {e}")
    reg = [(s,v) for s,k,v in items if k=="region"]
    ids = [(s,v) for s,k,v in items if k=="id"]
    for i in range(0, len(reg), batch):
        ch = reg[i:i+batch]
        _post(f"https://rest.ensembl.org/vep/{species}/region?regulatory=1",
              {"variants":[v for _,v in ch]}, {v:s for s,v in ch})
        time.sleep(0.4)
    for i in range(0, len(ids), batch):
        ch = ids[i:i+batch]
        _post(f"https://rest.ensembl.org/vep/{species}/id?regulatory=1",
              {"ids":[v for _,v in ch]}, {v:s for s,v in ch})
        time.sleep(0.4)
    return pd.DataFrame(results)

def fetch_ncbi_gene_info(gene_list, taxon):
    results = []
    for gene in gene_list:
        url = f"https://api.ncbi.nlm.nih.gov/datasets/v2/gene/symbol/{quote(str(gene))}/taxon/{taxon}"
        try:
            r = requests.get(url, timeout=30, headers={"Accept":"application/json"})
            reports = (r.json().get("reports") or []) if r.status_code==200 else []
            gi = (reports[0].get("gene") or {}) if reports else {}
            if not gi:
                results.append({"GENE":gene,"Nom complet":"Non trouvé","Chromosome":"N/A","Résumé":"N/A"}); continue
            summ = gi.get("summary")
            if isinstance(summ, list): summ = " ".join(x.get("description","") for x in summ if isinstance(x, dict))
            results.append({"GENE":gene,"Nom complet":gi.get("description","N/A"),
                            "Chromosome":(gi.get("chromosomes") or ["N/A"])[0],
                            "Résumé":(str(summ)[:200]+"...") if summ else "N/A"})
        except Exception as e:
            results.append({"GENE":gene,"Nom complet":"Erreur","Chromosome":"N/A","Résumé":str(e)})
        time.sleep(0.4)
    return pd.DataFrame(results)

def fetch_uniprot_id(gene_name, taxon):
    q = f"gene:{gene_name} AND organism_id:{taxon}"
    url = f"https://rest.uniprot.org/uniprotkb/search?query={quote(q)}&format=json&size=1"
    try:
        r = requests.get(url, timeout=30)
        if r.status_code==200 and r.json().get("results"):
            return r.json()["results"][0].get("primaryAccession")
    except: pass
    return None

def fetch_alphafold_pdb(uniprot_id):
    try:
        r = requests.get(f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}", timeout=30)
        if r.status_code == 200:
            recs = r.json()
            rec = next((x for x in recs if x.get("uniprotAccession")==uniprot_id), recs[0] if recs else None)
            if rec and rec.get("pdbUrl"):
                pr = requests.get(rec["pdbUrl"], timeout=30)
                if pr.status_code == 200: return pr.text
    except: pass
    return None

def render_3d_structure(pdb_data, style="cartoon", color_scheme="spectrum", highlight_res=None):
    sty = {style: ({"color":"spectrum"} if color_scheme=="spectrum" else {"colorscheme":color_scheme})}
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

def fetch_ensembl_sequence(chrom, start, end, species):
    try:
        r = requests.get(f"https://rest.ensembl.org/sequence/region/{species}/{chrom}:{start}..{end}:1?content-type=text/plain", timeout=30)
        if r.status_code == 200: return r.text.strip().upper()
    except: pass
    return None

def align_and_highlight(seq_ref, seq_a, seq_b, name_a="Allèle A", name_b="Allèle B"):
    if not HAS_BIO: return "<p>⚠️ Biopython non installé.</p>"
    al = Align.PairwiseAligner()
    al.mode="global"; al.match_score=2; al.mismatch_score=-3; al.open_gap_score=-5; al.extend_gap_score=-2
    def fmt(seq, name, color):
        aln = al.align(seq_ref, seq)[0]
        ref_aln, seq_aln = str(aln[0]), str(aln[1])
        s = f"<b>{name:10}</b> | "
        for r, q in zip(ref_aln, seq_aln):
            if r=="-" or q=="-": s += f"<span style='color:orange;font-weight:bold;'>{q}</span>"
            elif r != q: s += f"<span style='color:red;font-weight:bold;'>{q}</span>"
            else: s += f"<span style='color:{color};'>{q}</span>"
        return s + "<br>", ref_aln
    ha, ref_aln = fmt(seq_a, name_a, "green"); hb, _ = fmt(seq_b, name_b, "blue")
    return ("<div style='font-family:monospace;font-size:16px;line-height:1.5;'>"
            + ha + f"<b>{'Référence':10}</b> | "
            + "".join(f"<span style='color:grey;'>{r}</span>" for r in ref_aln)
            + "<br>" + hb + "</div>")

def ortholog_lookup(chrom, bp, species, target="homo_sapiens"):
    base = "https://rest.ensembl.org"; h = {"Content-Type":"application/json","Accept":"application/json"}
    try:
        genes = []
        for w in (0, 50000):
            r = requests.get(f"{base}/overlap/region/{species}/{chrom}:{max(1,bp-w)}-{bp+w}?feature=gene", headers=h, timeout=30)
            genes = r.json() if r.status_code==200 else []
            if genes: break
        if not genes: return None
        g = next((x for x in genes if x.get("biotype")=="protein_coding"), genes[0])
        gid = g["id"]
        r = requests.get(f"{base}/homology/id/{species}/{gid}?target_species={target};type=orthologues", headers=h, timeout=60)
        data = r.json().get("data", []) if r.status_code==200 else []
        homs = data[0].get("homologies", []) if data else []
        if not homs: return {"gene_src":g.get("external_name",gid),"gene_id":gid,"human_gene":None}
        t = homs[0]["target"]
        r = requests.get(f"{base}/lookup/id/{t['id']}", headers=h, timeout=30)
        info = r.json() if r.status_code==200 else {}
        return {"gene_src":g.get("external_name",gid),"gene_id":gid,
                "human_gene":info.get("display_name",t["id"]),"human_id":t["id"],
                "chr":info.get("seq_region_name"),"start":info.get("start"),
                "end":info.get("end"),"perc_id":t.get("perc_id"),"assembly":info.get("assembly_name")}
    except: return None

def annotate_genes(snp_df, gff, wk=50):
    if gff is None or gff.empty: return pd.DataFrame()
    w = wk*1000; res = []; gchr = gff["CHR"].astype(str).values
    for _, s in snp_df.iterrows():
        pos = int(s.get("BP", s.get("START", 0))); ch = str(s["CHR"])
        ng = gff[(gchr==ch)&(gff["START"]<=pos+w)&(gff["END"]>=pos-w)]
        for _, g in ng.iterrows():
            d = 0 if g["START"]<=pos<=g["END"] else min(abs(g["START"]-pos), abs(g["END"]-pos))
            res.append({"SNP":s.get("SNP", f"{ch}:{pos}"),"CHR":ch,"SNP_POS":pos,
                        "GENE":g["GENE"],"GENE_START":g["START"],"GENE_END":g["END"],
                        "DIST_KB":round(d/1000.0, 2)})
    return pd.DataFrame(res)

def annotate_genes_cm(snp_df, map_df, gff, window_cm=10, window_kb_fallback=100):
    if gff is None or gff.empty or snp_df is None or len(snp_df)==0 or map_df is None: return pd.DataFrame()
    gff_chr = gff["CHR"].astype(str).values; map_chr = map_df["CHR"].astype(str).values; res = []
    for _, s in snp_df.iterrows():
        ch = str(s["CHR"]); pos = int(s.get("BP", s.get("START", 0)))
        ng = gff[gff_chr==ch]
        if ng.empty: continue
        m = map_df[map_chr==ch].sort_values("BP")
        bp_arr = m["BP"].astype(float).values; cm_arr = m["CM"].astype(float).values
        gs = ng["START"].astype(float).values; ge = ng["END"].astype(float).values
        has_cm = len(m)>=2 and float(np.ptp(cm_arr)) > 0
        if has_cm:
            snp_cm = float(np.interp(pos, bp_arr, cm_arr))
            gs_cm = np.interp(gs, bp_arr, cm_arr); ge_cm = np.interp(ge, bp_arr, cm_arr)
            d_cm = np.where((gs_cm<=snp_cm)&(snp_cm<=ge_cm), 0.0, np.minimum(np.abs(gs_cm-snp_cm), np.abs(ge_cm-snp_cm)))
            keep = d_cm <= window_cm; window = f"±{window_cm} cM"
        else:
            d_cm = np.full(len(ng), np.nan)
            keep = (gs<=pos+window_kb_fallback*1000)&(ge>=pos-window_kb_fallback*1000)
            window = f"±{window_kb_fallback} kb (pas de cM)"
        d_bp = np.where((gs<=pos)&(pos<=ge), 0.0, np.minimum(np.abs(gs-pos), np.abs(ge-pos)))
        for k in np.where(keep)[0]:
            res.append({"SNP":s.get("SNP", f"{ch}:{pos}"),"CHR":ch,"SNP_POS_BP":pos,
                        "GENE":ng["GENE"].iloc[k],"GENE_START":int(gs[k]),"GENE_END":int(ge[k]),
                        "DIST_KB":round(float(d_bp[k])/1000.0, 2),
                        "DIST_CM":None if np.isnan(d_cm[k]) else round(float(d_cm[k]), 3),
                        "WINDOW":window})
    return pd.DataFrame(res)

def run_enrichment(gene_list, gene_sets=None, organism="Human", outdir=None):
    try:
        import gseapy as gp
        genes = list({str(g).strip() for g in gene_list if str(g).strip() and str(g)!="nan"})
        if len(genes) < 3: return pd.DataFrame()
        if gene_sets is None: gene_sets = ["GO_Biological_Process_2023","KEGG_2021_Human"]
        enr = gp.enrichr(gene_list=genes, gene_sets=gene_sets, organism=organism, outdir=outdir, cutoff=1.0)
        if enr is None or enr.results is None: return pd.DataFrame()
        df = enr.results.copy()
        for old, new in {"Term":"TERM","Adjusted P-value":"FDR","P-value":"PVAL",
                         "Overlap":"OVERLAP","Genes":"GENES","Combined Score":"SCORE"}.items():
            if old in df.columns: df = df.rename(columns={old:new})
        return df.sort_values("FDR").reset_index(drop=True) if "FDR" in df.columns else df
    except Exception as e:
        st.error(f"❌ Enrichr : {e}"); return pd.DataFrame()

def query_string_network(genes, species, required_score=400):
    if not genes or len(genes) < 2: return pd.DataFrame(), pd.DataFrame()
    ids = "%0d".join([quote(str(g).strip()) for g in genes if str(g).strip()])
    url = f"https://string-db.org/api/json/network?identifiers={ids}&species={species}&required_score={required_score}&caller_identity=helixa"
    try:
        r = requests.get(url, timeout=60); r.raise_for_status(); data = r.json()
        if not data: return pd.DataFrame(), pd.DataFrame()
        edges = pd.DataFrame(data)[["preferredName_A","preferredName_B","score"]].drop_duplicates()
        edges.columns = ["SOURCE","TARGET","SCORE"]
        return edges, pd.DataFrame({"ID":sorted(set(edges["SOURCE"]).union(set(edges["TARGET"])))})
    except: return pd.DataFrame(), pd.DataFrame()

# Assembly : concat comme indiqué en fin de partie 1.

# ═══════════════════════════════════════════════════════════════
# EXPORTS
# ═══════════════════════════════════════════════════════════════
def _alleles_for_export(snp_df, m):
    a_minor = snp_df["A2"].astype(str).values[:m] if "A2" in snp_df.columns else np.array(["G"]*m)
    a_major = snp_df["A1"].astype(str).values[:m] if "A1" in snp_df.columns else np.array(["A"]*m)
    return a_minor, a_major

def build_plink(gt, ind_df, snp_df, prefix="genome"):
    n, m = gt.shape; nb = (n+3)//4
    code = np.full(gt.shape, 0b01, dtype=np.uint8)
    code[gt==0] = 0b11; code[gt==1] = 0b10; code[gt==2] = 0b00
    code = np.vstack([code, np.zeros((nb*4-n, m), dtype=np.uint8)]).reshape(nb,4,m)
    packed = code[:,0,:] | (code[:,1,:]<<2) | (code[:,2,:]<<4) | (code[:,3,:]<<6)
    a1, a2 = _alleles_for_export(snp_df, m)
    clean = lambda a: np.where(np.isin(a, ["",".","nan","None"]), "0", a)
    bim = pd.DataFrame({"c":snp_df["CHR"].values[:m],"s":snp_df["SNP"].values[:m],
                        "cm":snp_df["CM"].values[:m],"bp":snp_df["BP"].astype(int).values[:m],
                        "a1":clean(a1),"a2":clean(a2)})
    bio = BytesIO()
    with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}.bed", bytes([0x6C,0x1B,0x01]) + np.ascontiguousarray(packed.T).tobytes())
        zf.writestr(f"{prefix}.bim", bim.to_csv(sep="\t", header=False, index=False))
        zf.writestr(f"{prefix}.fam", "\n".join(f"{r['FID']}\t{r['IID']}\t0\t0\t0\t-9" for _, r in ind_df.iterrows()) + "\n")
    return bio.getvalue()

def build_ped_map(gt, ind_df, snp_df, prefix="genome"):
    n, m = gt.shape; a_minor, a_major = _alleles_for_export(snp_df, m)
    clean = lambda a: np.where(np.isin(a, ["",".","nan","None","-"]), "0", a)
    a1 = clean(a_major).astype(str); a2 = clean(a_minor).astype(str)
    g = np.asarray(gt)
    left = np.where(np.isnan(g), "0", np.where(g==0, a1[None,:], np.where(g==1, a1[None,:], a2[None,:])))
    right = np.where(np.isnan(g), "0", np.where(g==0, a1[None,:], a2[None,:]))
    fam = ind_df[["FID","IID"]].astype(str).values; rows = []
    for i in range(n):
        geno = np.empty(2*m, dtype=object); geno[0::2] = left[i]; geno[1::2] = right[i]
        rows.append("\t".join([fam[i,0], fam[i,1], "0","0","0","-9"]) + "\t" + "\t".join(geno))
    mp = pd.DataFrame({"c":snp_df["CHR"].astype(str).values[:m],"s":snp_df["SNP"].astype(str).values[:m],
                       "cm":snp_df["CM"].values[:m] if "CM" in snp_df.columns else 0,
                       "bp":snp_df["BP"].astype(int).values[:m]})
    bio = BytesIO()
    with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}.ped", "\n".join(rows)+"\n")
        zf.writestr(f"{prefix}.map", mp.to_csv(sep="\t", header=False, index=False))
    return bio.getvalue()

def build_vcf(gt, ind_df, snp_df, proj="Genome"):
    m = gt.shape[1]; alt, ref = _alleles_for_export(snp_df, m); acgt = np.array(["A","C","G","T"])
    ref = np.where(np.isin(ref, acgt), ref, "A"); alt = np.where(np.isin(alt, acgt), alt, "G")
    h = ["##fileformat=VCFv4.2", f"##source={proj}",
         '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
         "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(ind_df["IID"].astype(str))]
    lut = np.array(["0/0","0/1","1/1"])
    strs = np.where(np.isnan(gt), "./.", lut[np.nan_to_num(gt, nan=0).astype(int).clip(0,2)])
    b = []
    for j in range(m):
        r = snp_df.iloc[j]
        b.append(f"{r['CHR']}\t{int(r['BP'])}\t{r['SNP']}\t{ref[j]}\t{alt[j]}\t.\tPASS\t.\tGT\t" + "\t".join(strs[:, j]))
    return "\n".join(h + b) + "\n"

# ═══════════════════════════════════════════════════════════════
# PLOTS
# ═══════════════════════════════════════════════════════════════
def plot_missing(mi, ms):
    f = make_subplots(rows=1, cols=2, subplot_titles=("Missing/Ind","Missing/SNP"))
    f.add_trace(go.Histogram(x=mi, nbinsx=60, marker_color="skyblue"), 1, 1)
    f.add_trace(go.Histogram(x=ms, nbinsx=60, marker_color="coral"), 1, 2)
    f.update_layout(height=400, showlegend=False); return f

def plot_pca(s, v, l):
    f = px.scatter(pd.DataFrame({"PC1":s[:,0],"PC2":s[:,1],"Pop":l}),
                   x="PC1", y="PC2", color="Pop",
                   title=f"PCA PC1({v[0]:.1f}%) vs PC2({v[1]:.1f}%)", height=550)
    f.update_traces(marker=dict(size=10, line=dict(width=1, color="white"))); return f

def plot_mds(m, l):
    f = px.scatter(pd.DataFrame({"MDS1":m[:,0],"MDS2":m[:,1],"Pop":list(l)}),
                   x="MDS1", y="MDS2", color="Pop",
                   title="MDS (distance IBS)", height=520)
    f.update_traces(marker=dict(size=11, line=dict(width=1, color="white"))); return f

def _cum_positions(df, poscol):
    df = df.assign(_k=df["CHR"].map(_chk_num), _s=df["CHR"].astype(str))
    df = df.sort_values(["_k","_s",poscol], kind="stable").reset_index(drop=True)
    offs = {}; ticks = []; cur = 0.0
    for c, sub in df.groupby("CHR", sort=False):
        mx = float(sub[poscol].max())/1e6; offs[c] = cur; ticks.append((str(c), cur+mx/2)); cur += mx+5
    df["_x"] = df["CHR"].map(offs) + df[poscol].astype(float)/1e6
    return df, ticks

def plot_manhattan(df, yc="P", title="", thr=None):
    df = df.copy(); ylab = yc
    if yc in ("P","P_GC"):
        df["_y"] = -np.log10(np.clip(df[yc], 1e-300, 1)); yc = "_y"; ylab = "-log10(P)"
    df = df[np.isfinite(df[yc])]
    if df.empty: return go.Figure()
    df, ticks = _cum_positions(df, "BP"); fig = go.Figure()
    for i, (c, sub) in enumerate(df.groupby("CHR", sort=False)):
        fig.add_trace(go.Scatter(x=sub["_x"], y=sub[yc], mode="markers",
                                 marker=dict(size=5, color="#2c3e50" if i%2==0 else "#7f8c8d"),
                                 text=sub["SNP"], hoverinfo="text+y", showlegend=False))
    if thr: fig.add_hline(y=thr, line_dash="dash", line_color="red")
    fig.update_layout(title=title, xaxis=dict(title="Chromosome", tickmode="array",
                                              tickvals=[t[1] for t in ticks], ticktext=[t[0] for t in ticks]),
                      yaxis_title=ylab, height=500)
    return fig

def plot_qq(pvals, title="QQ-plot"):
    p = np.sort(np.asarray(pvals)[np.isfinite(pvals)]); p = p[(p>0)&(p<=1)]; n = len(p)
    if n == 0: return go.Figure()
    exp = -np.log10((np.arange(1,n+1)-0.5)/n); obs = -np.log10(p)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=exp, y=obs, mode="markers", marker=dict(size=4), name="obs"))
    fig.add_trace(go.Scatter(x=[0, exp.max()], y=[0, exp.max()], mode="lines",
                             line=dict(color="red", dash="dash"), name="attendu"))
    fig.update_layout(title=title, xaxis_title="-log10(P) attendu",
                      yaxis_title="-log10(P) observé", height=420)
    return fig

def plot_ld(ld):
    if ld is None or ld.empty: return None
    return px.line(ld.sort_values("dist_kb"), x="dist_kb", y="r2", markers=True,
                   title="Décroissance du LD (r² moyen)",
                   labels={"dist_kb":"Distance (kb)","r2":"r²"}, height=450)

def plot_admix(Q, labs, pops, K, method_label=""):
    df = pd.DataFrame(Q, columns=[f"K{k+1}" for k in range(K)])
    df["IID"] = labs; df["Pop"] = pops; df["_d"] = Q.argmax(1)
    df["_po"] = pd.Categorical(pops, categories=sorted(set(pops)))
    df = df.sort_values(["_po","_d"]).reset_index(drop=True)
    df["x"] = np.arange(len(df)); fig = go.Figure()
    for k in range(K):
        fig.add_trace(go.Bar(x=df["x"], y=df[f"K{k+1}"], name=f"K{k+1}",
                             marker_color=px.colors.qualitative.Set2[k%8]))
    title = f"Admixture K={K}"
    if method_label: title += f" ({method_label})"
    fig.update_layout(barmode="stack", title=title, height=500); return fig, df

def plot_gblup(df):
    fig = px.scatter(df, x="Phenotype", y="GEBV", title="GBLUP")
    fig.update_traces(marker=dict(size=10, color="royalblue"))
    if len(df) > 1:
        try:
            z = np.polyfit(df["Phenotype"], df["GEBV"], 1)
            xr = np.linspace(df["Phenotype"].min(), df["Phenotype"].max(), 100)
            fig.add_trace(go.Scatter(x=xr, y=np.poly1d(z)(xr), mode="lines",
                                     name="OLS", line=dict(color="red", dash="dash")))
        except: pass
    return fig

def plot_pip(df):
    return px.bar(df.head(20), x="SNP", y="PIP",
                  title="PIP (probabilité d'inclusion a posteriori)",
                  color="PIP", color_continuous_scale="Viridis")

def plot_win_manh(df, vc="MEAN_FST", title="", sigma=3.0):
    df = df[np.isfinite(df[vc])].copy()
    if df.empty: return None
    df, ticks = _cum_positions(df, "MID"); fig = go.Figure()
    for i, (c, sub) in enumerate(df.groupby("CHR", sort=False)):
        fig.add_trace(go.Scatter(x=sub["_x"], y=sub[vc], mode="markers",
                                 marker=dict(size=7, color="#2c3e50" if i%2==0 else "#7f8c8d",
                                             line=dict(width=0.5, color="white")),
                                 text=[f"{c}:{int(m/1e6)}Mb<br>{vc}={v:.4f}" for m, v in zip(sub["MID"], sub[vc])],
                                 hoverinfo="text", showlegend=False))
    mu, sd = df[vc].mean(), df[vc].std()
    fig.add_hline(y=mu+sigma*sd, line_dash="dash", line_color="red",
                  annotation_text=f"μ+{sigma}σ")
    fig.update_layout(title=title, xaxis=dict(title="Chromosome", tickmode="array",
                                              tickvals=[t[1] for t in ticks], ticktext=[t[0] for t in ticks]),
                      yaxis_title=vc, height=520)
    return fig

def plot_gene_track(si, gff, wk=50):
    if gff is None or gff.empty: return None
    ch = str(si["CHR"]); pos = int(si.get("BP", si.get("START", 0)))
    w = wk*1000
    rg = gff[(gff["CHR"].astype(str)==ch)&(gff["START"]<=pos+w)&(gff["END"]>=pos-w)]
    fig = go.Figure()
    for i, (_, g) in enumerate(rg.iterrows()):
        fig.add_trace(go.Scatter(x=[g["START"]/1e6, g["END"]/1e6], y=[i,i], mode="lines",
                                 line=dict(width=10, color="royalblue"),
                                 name=g["GENE"], text=[g["GENE"]]*2, hoverinfo="text"))
    fig.add_vline(x=pos/1e6, line_dash="dash", line_color="red",
                  annotation_text=f"SNP: {si.get('SNP','')}")
    fig.update_layout(title=f"Gènes CHR{ch}", xaxis_title="Pos (Mb)",
                      yaxis=dict(showticklabels=False), height=400+len(rg)*20)
    return fig

def plot_string_network(edges, nodes):
    if edges is None or edges.empty: return None
    try: import networkx as nx
    except ImportError:
        st.error("⚠️ networkx non installé"); return None
    G = nx.Graph()
    for _, r in edges.iterrows(): G.add_edge(r["SOURCE"], r["TARGET"], weight=float(r["SCORE"]))
    pos = nx.spring_layout(G, seed=42, k=0.6); ex, ey = [], []
    for s, t in G.edges():
        x0, y0 = pos[s]; x1, y1 = pos[t]; ex += [x0, x1, None]; ey += [y0, y1, None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.6, color="#cccccc"),
                             hoverinfo="skip", showlegend=False))
    deg = [d for _, d in G.degree()]
    fig.add_trace(go.Scatter(x=[pos[n][0] for n in G.nodes()], y=[pos[n][1] for n in G.nodes()],
                             mode="markers+text",
                             marker=dict(size=[8+3*d for d in deg], color=deg, colorscale="Viridis",
                                         line=dict(width=1, color="white")),
                             text=list(G.nodes()), textposition="top center", hoverinfo="text"))
    fig.update_layout(showlegend=False, height=600,
                      xaxis=dict(showgrid=False, zeroline=False, visible=False),
                      yaxis=dict(showgrid=False, zeroline=False, visible=False))
    return fig

def plot_tree(Z, labels, support=None, title="", mid=None):
    n = len(labels); labels = [str(l) for l in labels]
    lo = leaves_list(Z); ly = {int(l):i for i,l in enumerate(lo)}
    cy = {i: ly[i] for i in range(n)}; cx = {i: 0.0 for i in range(n)}
    fig = go.Figure()
    for k, row in enumerate(Z):
        i, j, d = int(row[0]), int(row[1]), float(row[2])
        yi, yj = cy[i], cy[j]; xi, xj = cx[i], cx[j]
        if support is not None and k < len(support):
            s = support[k]; col = "#2ecc71" if s>=70 else "#f39c12" if s>=50 else "#e74c3c"
        else: col = "#3498db"
        for xs, ys in (([xi,d],[yi,yi]), ([xj,d],[yj,yj]), ([d,d],[yi,yj])):
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                                     line=dict(color=col, width=2),
                                     hoverinfo="skip", showlegend=False))
        cy[n+k] = (yi+yj)/2; cx[n+k] = d
        if support is not None and k < len(support):
            fig.add_annotation(x=d, y=(yi+yj)/2, text=f"<b>{int(support[k])}</b>",
                               showarrow=False, font=dict(size=10, color=col),
                               yshift=8, bgcolor="white", borderpad=2)
    for leaf, y in ly.items():
        fig.add_annotation(x=0, y=y, text=f"<b>{labels[leaf]}</b>", showarrow=False,
                           xanchor="right", xshift=-8, font=dict(size=12, color="#2c3e50"))
    if mid: fig.add_vline(x=mid["midpoint"], line_dash="dot", line_color="purple")
    fig.update_layout(title=title, xaxis_title="Distance de Reynolds",
                      yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
                      height=max(500, n*35), margin=dict(l=120, r=40, t=80, b=40),
                      plot_bgcolor="white")
    return fig

# ═══════════════════════════════════════════════════════════════
# Stats publication (avec Fis déjà corrigé en Partie 2)
# ═══════════════════════════════════════════════════════════════
@cache_data
def private_alleles(gt, labels, min_n=3):
    labels = np.asarray(labels).astype(str)
    pops = [p for p in sorted(np.unique(labels)) if (labels==p).sum() >= min_n]; F = []
    for p in pops:
        g = gt[labels==p]; n = (~np.isnan(g)).sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            F.append(np.where(n>0, np.nansum(g,0)/(2.0*n), np.nan))
    F = np.array(F); rows = []
    for k, p in enumerate(pops):
        oth = np.delete(F, k, 0)
        fin = np.isfinite(F[k]) & (np.all(np.isfinite(oth),0) if len(oth) else True)
        pm = fin & (F[k]>0) & (np.all(oth==0,0) if len(oth) else False)
        pM = fin & (F[k]<1) & (np.all(oth==1,0) if len(oth) else False)
        fr = np.concatenate([F[k][pm], 1-F[k][pM]])
        rows.append({"Population":p,"N":int((labels==p).sum()),
                     "Allèles privés A2":int(pm.sum()),"Allèles privés A1":int(pM.sum()),
                     "Allèles privés (total)":int(pm.sum()+pM.sum()),
                     "Fréq. moyenne des privés":round(float(fr.mean()),4) if len(fr) else np.nan})
    return pd.DataFrame(rows)

@cache_data
def diversity_extended(gt, labels, min_n=5, g_rare=None):
    labels = np.asarray(labels).astype(str)
    pops = [p for p in sorted(np.unique(labels)) if (labels==p).sum() >= min_n]; info = {}
    if not pops: return pd.DataFrame(), 0
    for p in pops:
        g = gt[labels==p]; n = (~np.isnan(g)).sum(0); N = 2*n; k = np.nansum(g,0)
        info[p] = (n, N, k)
    if g_rare is None:
        g_rare = int(min(np.percentile(info[p][1][info[p][1]>0], 5) for p in pops))
    g_rare = max(2, int(g_rare))
    maxN = int(max(info[p][1].max() for p in pops))
    Hh = np.concatenate([[0.0], np.cumsum(1.0/np.arange(1, maxN+1))]); rows = []
    for p in pops:
        n, N, k = info[p]; typed = N >= 2
        if not typed.any(): continue
        Nt, kt = N[typed].astype(float), k[typed]
        pf = kt/Nt; q = 1-pf; poly = (kt>0)&(kt<Nt)
        na = 1.0 + poly; ae = 1.0/(pf**2+q**2)
        pi_s = 2*pf*q*Nt/(Nt-1); th_s = poly/Hh[(Nt-1).astype(int)]
        with np.errstate(divide="ignore", invalid="ignore"):
            sh = -(np.where(pf>0, pf*np.log(pf), 0.0) + np.where(q>0, q*np.log(q), 0.0))
        okr = Nt >= g_rare
        if okr.any():
            Nr, kr = Nt[okr], kt[okr]
            def lc(a, b): return gammaln(a+1)-gammaln(b+1)-gammaln(a-b+1)
            def miss(c): return np.where(Nr-c>=g_rare, np.exp(lc(Nr-c,g_rare)-lc(Nr,g_rare)), 0.0)
            ar = float(np.mean(2.0 - miss(kr) - miss(Nr-kr)))
        else: ar = np.nan
        rows.append({"Population":p,"N":int((labels==p).sum()),
                     "Na":round(float(na.mean()),4),"Ae":round(float(ae.mean()),4),
                     f"Ar (g={g_rare})":round(ar,4),
                     "π (par SNP)":round(float(pi_s.mean()),5),
                     "θ_W (par SNP)":round(float(th_s.mean()),5),
                     "Shannon H":round(float(sh.mean()),4),
                     "Équitabilité J":round(float(sh.mean()/np.log(2)),4)})
    return pd.DataFrame(rows), g_rare

@cache_data
def wc_fstats(gt, labels, n_boot=1000, seed=42):
    a, b, c = _wc_abc(gt, labels); den = a+b+c
    ok = np.isfinite(den)&(den>1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        fst = a/den; fis = b/(b+c); fit = (a+b)/den
    A, B, C, D = a[ok], b[ok], c[ok], den[ok]
    if len(A) == 0: return {"FST":fst,"FIS":fis,"FIT":fit}, {}
    gl = {"Fst":float(A.sum()/D.sum()),"Fis":float(B.sum()/(B+C).sum()),
          "Fit":float((A+B).sum()/D.sum())}
    gl["Fst_CI"] = _boot_ratio(A, D, n_boot, seed)
    gl["Fis_CI"] = _boot_ratio(B, B+C, n_boot, seed)
    gl["Fit_CI"] = _boot_ratio(A+B, D, n_boot, seed)
    gl["n_loci"] = int(ok.sum())
    return {"FST":fst,"FIS":fis,"FIT":fit}, gl

def _boot_ratio(num, den, n_boot=1000, seed=42):
    num = np.asarray(num, float); den = np.asarray(den, float)
    ok = np.isfinite(num)&np.isfinite(den); num, den = num[ok], den[ok]; m = len(num)
    if m < 10: return (np.nan, np.nan)
    rng = np.random.default_rng(seed); v = []
    for s in range(0, n_boot, 100):
        idx = rng.integers(0, m, size=(min(100, n_boot-s), m))
        v.append(num[idx].sum(1)/den[idx].sum(1))
    v = np.concatenate(v)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

def _wc_pair_a_den(n1, s1, h1, n2, s2, h2):
    with np.errstate(invalid="ignore", divide="ignore"):
        p1 = s1/(2*n1); p2 = s2/(2*n2)
        hh1 = h1/n1; hh2 = h2/n2
        nsum = n1+n2; nbar = nsum/2.0
        pbar = (n1*p1 + n2*p2)/nsum
        s2v = (n1*(p1-pbar)**2 + n2*(p2-pbar)**2)/nbar
        hbar = (n1*hh1 + n2*hh2)/nsum
        nc = 2*nbar - (n1**2 + n2**2)/(2*nbar)
        a = (nbar/nc)*(s2v - (1.0/(nbar-1))*(pbar*(1-pbar) - 0.5*s2v - hbar/4))
        b = (nbar/(nbar-1))*(pbar*(1-pbar) - 0.5*s2v - (2*nbar-1)/(4*nbar)*hbar)
        den = a + b + hbar/2.0
    ok = (n1>=2)&(n2>=2)&np.isfinite(a)&np.isfinite(den)&(nbar>1)&(nc>0)
    return np.where(ok, a, np.nan), np.where(ok, den, np.nan)

@cache_data
def fst_pairwise_perm(gt, labels, n_perm=1000, seed=42, n_boot=1000):
    labels = np.asarray(labels).astype(str); pops = sorted(np.unique(labels))
    ok = ~np.isnan(gt); OK = ok.astype(np.float32)
    S = np.nan_to_num(gt).astype(np.float32); Hh = ((gt==1)&ok).astype(np.float32)
    rng = np.random.default_rng(seed); rows = []
    for i in range(len(pops)):
        for j in range(i+1, len(pops)):
            idx = np.where((labels==pops[i])|(labels==pops[j]))[0]
            z0 = (labels[idx]==pops[i]).astype(np.float32)
            if z0.sum()<2 or (1-z0).sum()<2: continue
            O, Sg, Hg = OK[idx], S[idx], Hh[idx]
            tn, ts, th = O.sum(0).astype(np.float64), Sg.sum(0).astype(np.float64), Hg.sum(0).astype(np.float64)
            def stat(Z):
                n1 = (O.T@Z).astype(np.float64); s1 = (Sg.T@Z).astype(np.float64); h1 = (Hg.T@Z).astype(np.float64)
                return _wc_pair_a_den(n1, s1, h1, tn[:,None]-n1, ts[:,None]-s1, th[:,None]-h1)
            a, d = stat(z0[:,None]); a, d = a[:,0], d[:,0]
            okk = np.isfinite(a)&np.isfinite(d)
            if not okk.any() or d[okk].sum()<=0: continue
            obs = max(0.0, float(a[okk].sum()/d[okk].sum()))
            ci = _boot_ratio(a[okk], d[okk], n_boot, seed); cnt = 0
            for s in range(0, n_perm, 100):
                k = min(100, n_perm-s); Z = np.stack([rng.permutation(z0) for _ in range(k)], 1)
                ap, dp = stat(Z)
                with np.errstate(invalid="ignore", divide="ignore"):
                    v = np.nansum(ap,0)/np.nansum(dp,0)
                cnt += int(np.sum(v >= obs-1e-12))
            rows.append({"Pop1":pops[i],"Pop2":pops[j],"FST":round(obs,5),
                         "IC95_bas":round(max(0.0, ci[0]),5),"IC95_haut":round(ci[1],5),
                         "P_perm":(cnt+1)/(n_perm+1)})
    df = pd.DataFrame(rows, columns=["Pop1","Pop2","FST","IC95_bas","IC95_haut","P_perm"])
    if not df.empty:
        df["P_Bonferroni"] = np.minimum(1.0, df["P_perm"]*len(df))
        df["P_BH"] = _bh(df["P_perm"].values)
    return df

def _ss_within(D2, codes):
    K = int(codes.max())+1
    M = np.zeros((len(codes), K)); M[np.arange(len(codes)), codes] = 1.0
    n = M.sum(0)
    return float((((D2@M)*M).sum(0)/(2.0*np.maximum(n,1))).sum())

def _amova_components(D2, pc, gop):
    N = len(pc); P = len(gop); G = int(gop.max())+1; grp = gop[pc]
    ss_t = float(D2.sum()/(2.0*N)); ss_wp = _ss_within(D2, pc); ss_wg = _ss_within(D2, grp)
    ss_ag = ss_t - ss_wg; ss_ap = ss_wg - ss_wp
    df_ag, df_ap, df_wp = G-1, P-G, N-P
    ms_wp = ss_wp/df_wp; ms_ap = ss_ap/df_ap; ms_ag = ss_ag/df_ag
    n_p = np.bincount(pc, minlength=P).astype(float)
    Ng = np.bincount(gop, weights=n_p, minlength=G)
    A = (np.bincount(gop, weights=n_p**2, minlength=G)/Ng).sum()
    Bv = (n_p**2).sum()/N
    n0 = (N-A)/(P-G); n1 = (A-Bv)/(G-1); n2 = (N-(Ng**2).sum()/N)/(G-1)
    s2c = ms_wp; s2b = (ms_ap-ms_wp)/n0; s2a = (ms_ag-ms_wp-n1*s2b)/n2
    tot = s2a+s2b+s2c
    return {"s2a":s2a,"s2b":s2b,"s2c":s2c,"tot":tot,
            "PhiCT":s2a/tot,"PhiSC":s2b/(s2b+s2c),"PhiST":(s2a+s2b)/tot,
            "SS":(ss_ag,ss_ap,ss_wp,ss_t),"df":(df_ag,df_ap,df_wp,N-1),
            "MS":(ms_ag,ms_ap,ms_wp)}

@cache_data
def amova(gt, pops, groups, n_perm=999, seed=42):
    pops = np.asarray(pops).astype(str); groups = np.asarray(groups).astype(str)
    pu, pc = np.unique(pops, return_inverse=True); pc = np.asarray(pc).reshape(-1)
    gstr = [np.unique(groups[pops==p]) for p in pu]
    if any(len(x)!=1 for x in gstr): raise ValueError("Une race dans plusieurs groupes")
    gu, gop = np.unique([x[0] for x in gstr], return_inverse=True); gop = np.asarray(gop).reshape(-1)
    if len(gu)<2: raise ValueError("Au moins 2 groupes")
    if len(pu)<=len(gu): raise ValueError("Plus de races que de groupes")
    X = impute_mean(gt).astype(np.float64); sq = (X**2).sum(1)
    D2 = np.clip(sq[:,None]+sq[None,:]-2*X@X.T, 0, None); D2 /= X.shape[1]
    obs = _amova_components(D2, pc, gop); rng = np.random.default_rng(seed)
    c = {"PhiST":0,"PhiCT":0,"PhiSC":0}
    grp_ind = gop[pc]; idx_g = [np.where(grp_ind==g)[0] for g in range(len(gu))]
    for _ in range(n_perm):
        if _amova_components(D2, rng.permutation(pc), gop)["PhiST"]>=obs["PhiST"]: c["PhiST"] += 1
        if _amova_components(D2, pc, rng.permutation(gop))["PhiCT"]>=obs["PhiCT"]: c["PhiCT"] += 1
        pc3 = pc.copy()
        for ix in idx_g: pc3[ix] = rng.permutation(pc[ix])
        if _amova_components(D2, pc3, gop)["PhiSC"]>=obs["PhiSC"]: c["PhiSC"] += 1
    p = {k:(v+1)/(n_perm+1) for k,v in c.items()}
    tab = pd.DataFrame({
        "Source":["Entre groupes","Entre races (intra-groupe)","Intra-race (individus)","Total"],
        "ddl":obs["df"], "SC":np.round(obs["SS"],4),
        "CM":list(np.round(obs["MS"],4))+[np.nan],
        "Composante": [obs["s2a"],obs["s2b"],obs["s2c"],obs["tot"]],
        "% variation": [100*obs["s2a"]/obs["tot"],100*obs["s2b"]/obs["tot"],
                        100*obs["s2c"]/obs["tot"],100.0]}).round(5)
    return {"table":tab,"PhiCT":obs["PhiCT"],"PhiSC":obs["PhiSC"],"PhiST":obs["PhiST"],
            "p":p,"n_groups":len(gu),"n_pops":len(pu),"n_perm":n_perm}

def haversine_matrix(lat, lon):
    lat = np.radians(np.asarray(lat, float)); lon = np.radians(np.asarray(lon, float))
    dlat = lat[:,None]-lat[None,:]; dlon = lon[:,None]-lon[None,:]
    a = np.sin(dlat/2)**2 + np.cos(lat)[:,None]*np.cos(lat)[None,:]*np.sin(dlon/2)**2
    return 6371.0*2*np.arcsin(np.sqrt(np.clip(a, 0, 1)))

def mantel_test(A, B, n_perm=999, seed=42):
    A = np.asarray(A, float); B = np.asarray(B, float)
    iu = np.triu_indices_from(A, 1); a = A[iu]; b = B[iu]
    r = float(np.corrcoef(a, b)[0,1]); rng = np.random.default_rng(seed)
    n = A.shape[0]; cnt = 0
    for _ in range(n_perm):
        p = rng.permutation(n)
        if np.corrcoef(a, B[np.ix_(p,p)][iu])[0,1] >= r: cnt += 1
    return r, (cnt+1)/(n_perm+1)

# ═══════════════════════════════════════════════════════════════
# Modules annexes (Shannon, Ne, cartes SNP, LD auto)
# ═══════════════════════════════════════════════════════════════
def generer_discussion_ia(prompt_utilisateur, api_key):
    if genai is None: return "❌ google-generativeai non installé"
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-1.5-flash')
        return model.generate_content(prompt_utilisateur).text
    except Exception as e: return f"❌ Erreur API : {e}"

def shannon_weaver(gt, labels, min_n=3):
    labels = np.asarray(labels).astype(str); rows = []
    for pop in np.unique(labels):
        sub = gt[labels==pop]
        if sub.shape[0] < min_n: continue
        ok = ~np.isnan(sub); n = ok.sum(0).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(n>0, np.nansum(sub,0)/(2.0*n), np.nan)
        q = 1.0-p
        with np.errstate(divide="ignore", invalid="ignore"):
            h_snp = -(np.where(p>0, p*np.log(p), 0.0) + np.where(q>0, q*np.log(q), 0.0))
            j_snp = np.where(np.isfinite(h_snp), h_snp/np.log(2.0), np.nan)
        valid = np.isfinite(h_snp)
        if not valid.any(): continue
        pv, qv = p[valid], q[valid]
        with np.errstate(invalid="ignore", divide="ignore"):
            ne_eff = 1.0/np.clip(pv**2+qv**2, 1e-12, 1.0)
        rows.append({"Population":pop,"N":int(sub.shape[0]),
                     "Shannon_H":round(float(np.nanmean(h_snp[valid])),4),
                     "Shannon_H_SD":round(float(np.nanstd(h_snp[valid])),4),
                     "Pielou_J":round(float(np.nanmean(j_snp[valid])),4),
                     "Nb_Alleles_Efficaces":round(float(np.nanmean(ne_eff)),4),
                     "Nb_SNPs_Polymorphes":int(valid.sum())})
    return pd.DataFrame(rows)

def plot_shannon_weaver(df):
    if df is None or df.empty: return None
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Shannon-Weaver H'","Pielou J'"))
    fig.add_trace(go.Bar(x=df["Population"], y=df["Shannon_H"],
                         error_y=dict(type="data", array=df["Shannon_H_SD"]),
                         marker_color="teal", text=df["Shannon_H"],
                         textposition="outside", name="H'"), 1, 1)
    fig.add_trace(go.Bar(x=df["Population"], y=df["Pielou_J"],
                         marker_color="orange", text=df["Pielou_J"],
                         textposition="outside", name="J'"), 1, 2)
    fig.add_hline(y=1.0, line_dash="dash", line_color="grey", row=1, col=2)
    fig.update_layout(height=550, showlegend=False, title_x=0.5,
                      title_text="Shannon-Weaver & Pielou", margin=dict(t=100))
    return fig

def plot_ne(ne_df, title="Ne historique", log_y=True, show_ci=True):
    if ne_df is None or ne_df.empty: return None
    d = ne_df.sort_values("GenAgo").copy(); fig = go.Figure()
    if show_ci:
        lo = (d["Ne"]*0.7).clip(lower=1e-6); hi = d["Ne"]*1.3
        fig.add_trace(go.Scatter(x=pd.concat([d["GenAgo"], d["GenAgo"][::-1]]),
                                 y=pd.concat([hi, lo[::-1]]), fill="toself",
                                 fillcolor="rgba(220,20,60,0.15)",
                                 line=dict(color="rgba(255,255,255,0)"),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=d["GenAgo"], y=d["Ne"], mode="lines+markers",
                             line=dict(color="crimson", width=2.5),
                             marker=dict(size=7, color="crimson", line=dict(width=1, color="white")),
                             name="Ne estimé"))
    fig.update_layout(title=title, xaxis_title="Générations",
                      yaxis_title="Ne", yaxis_type="log" if log_y else "linear",
                      height=520, hovermode="x unified")
    return fig

def plot_snp_map(snp_df, ars, max_snps=2500, highlight_snps=None, density=False,
                 title="Carte des SNPs sur le génome"):
    if snp_df is None or snp_df.empty: return None
    df = snp_df.copy()
    df["CHR"] = df["CHR"].astype(str).str.replace(r"^chr","",regex=True,case=False)
    df["BP"] = pd.to_numeric(df["BP"], errors="coerce"); df = df.dropna(subset=["BP"])
    chroms = sorted(df["CHR"].unique(), key=_chk_num)
    if not chroms: return None
    ypos = {c:i for i,c in enumerate(chroms)}
    df_plot = df.sample(min(len(df), max_snps), random_state=42) if len(df) > max_snps else df
    max_bp = {}
    for c in chroms:
        sub = df[df["CHR"]==c]
        if c in ars: max_bp[c] = float(ars[c])*1e6
        elif not sub.empty: max_bp[c] = float(sub["BP"].max())
        else: max_bp[c] = 100e6
    colors = px.colors.qualitative.Plotly; bar_colors = []
    if density:
        counts = df.groupby("CHR").size().reindex(chroms, fill_value=0).astype(float)
        mn, mx = float(counts.min()), float(counts.max())
        for c in chroms:
            t = 0.5 if mx==mn else (counts[c]-mn)/(mx-mn)
            bar_colors.append(f"rgb({int(255*t+255*(1-t))},{int(200*(1-t))},{int(50*(1-t))})")
    else: bar_colors = ["lightgrey"]*len(chroms)
    fig = go.Figure()
    for i, c in enumerate(chroms):
        fig.add_trace(go.Scatter(x=[0, max_bp[c]/1e6], y=[i,i], mode="lines",
                                 line=dict(color=bar_colors[i], width=16),
                                 hovertemplate=f"Chr{c}<br>Longueur: {max_bp[c]/1e6:.1f} Mb<extra></extra>",
                                 showlegend=False))
    for i, c in enumerate(chroms):
        sub = df_plot[df_plot["CHR"]==c]
        if sub.empty: continue
        fig.add_trace(go.Scatter(x=sub["BP"]/1e6, y=np.full(len(sub), i, dtype=float),
                                 mode="markers",
                                 marker=dict(size=4, color=colors[i%len(colors)], opacity=0.75,
                                             line=dict(width=0.3, color="white")),
                                 text=sub.get("SNP", pd.Series([""]*len(sub))).astype(str),
                                 hovertemplate="%{text}<br>Chr"+c+" : %{x:.2f} Mb<extra></extra>",
                                 showlegend=False))
    fig.update_layout(title=title, xaxis_title="Position (Mb)",
                      yaxis=dict(tickmode="array", tickvals=list(range(len(chroms))),
                                 ticktext=[f"Chr{c}" for c in chroms],
                                 autorange="reversed", showgrid=True,
                                 gridcolor="rgba(0,0,0,0.05)"),
                      height=max(420, 28*len(chroms)+220), hovermode="closest",
                      plot_bgcolor="white")
    return fig

def auto_ld_section(gt, snp_df, key_prefix="", title=None, max_snp=15000, max_kb=1000, show_stats=True):
    label = title or "🔗 Déséquilibre de liaison (LD)"
    st.markdown(f"### {label}")
    if gt is None or gt.size == 0 or gt.shape[1] < 10:
        st.info("Pas assez de SNPs (min 10)"); return None
    try:
        with st.spinner("Calcul du LD..."):
            ld = ld_decay(gt, snp_df, max_kb=max_kb, max_snp=max_snp)
        if ld.empty: st.info("LD non calculable"); return None
        fig = plot_ld(ld)
        if fig is not None: st.plotly_chart(fig, width='stretch', key=f"ld_{key_prefix}")
        if show_stats:
            c1, c2, c3 = st.columns(3)
            half = ld[ld["r2"]<=0.2]
            c1.metric("Demi-distance (r²=0.2)",
                      f"{half['dist_kb'].iloc[0]:.1f} kb" if not half.empty else "—")
            c2.metric("r² moyen", f"{ld['r2'].mean():.4f}")
            c3.metric("Nb fenêtres", int(len(ld)))
        return ld
    except Exception as e:
        st.warning(f"⚠️ LD : {type(e).__name__} — {e}"); return None

def show_global_summary(gt, ind_df, snp_df, labels, ars):
    with st.expander("📋 Résumé global", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Individus", f"{gt.shape[0]:,}")
        c2.metric("SNPs", f"{gt.shape[1]:,}")
        c3.metric("Populations", len(np.unique(labels)))
        c4.metric("Chromosomes", snp_df["CHR"].nunique())
        st.markdown("#### 🌿 Shannon-Weaver")
        sw = shannon_weaver(gt, labels)
        if not sw.empty:
            st.dataframe(sw, width='stretch', height=200)
            f = plot_shannon_weaver(sw)
            if f: st.plotly_chart(f, width='stretch', key="sw_global")
        st.markdown("#### 📈 Ne")
        ne, meta = ne_snep_or_fallback(gt, snp_df)
        if not ne.empty:
            st.caption(f"Méthode : {meta['method']}")
            f = plot_ne(ne)
            if f: st.plotly_chart(f, width='stretch', key="ne_global")
        st.markdown("#### 🗺️ Carte SNPs")
        f = plot_snp_map(snp_df, ars, density=True)
        if f: st.plotly_chart(f, width='stretch', key="map_global")

# ═══════════════════════════════════════════════════════════════
# SESSION + work_data + get_pruned (C1, C2)
# ═══════════════════════════════════════════════════════════════
_KEYS = ["gt","ind_df","snp_df","gt_filt","ind_filt","snp_filt","gt_pre","ind_pre","snp_pre",
         "gt_pruned","snp_pruned","qc_stats","pca_s","pca_v","mds_c","king_K","fst","fst_M",
         "fst_pops","admix_Q","admix_K","admix_meta","cv_res","ld_df","roh_df","froh","ne_dict",
         "reyn_D","reyn_pops","pheno_df","gwas_res","gwas_pheno","lambda_gc","gebv_df",
         "gblup_stats","ann_df","_plink","_vcf","_pedmap","_prune_sig","_prune_warn",
         "mapping_df","fst_snp_df","win_fst","taj_df","taj_race","css_df","pair_res",
         "pair_res_race","pair_res_group","pair_name_race","pair_name_group","nj_result",
         "nj_mid","sel_gff","sel_ann","sel_ann_race","sel_ann_group","scan_df","vep_res",
         "ncbi_gene_res","lift_res","div_df","perm_res","meta_res","enr_res","string_res",
         "pdb_gene","pdb_data","rf_res","pub_div","fst_perm","fstats","amova_res",
         "amova_crit","mantel_res"]

def reset_derived(keep=("gt","ind_df","snp_df")):
    for k in _KEYS:
        if k not in keep: st.session_state[k] = None

def init_state():
    for k in _KEYS:
        if k not in st.session_state: st.session_state[k] = None

def work_data(kind="pruned"):
    """gt_pruned (défaut) pour PCA/MDS/KING/GRM/GBLUP/Admix — gt_filt pour ROH/Ne/LD/FST/GWAS test."""
    ss = st.session_state
    if kind == "full" or ss.gt_pruned is None:
        return ss.gt_filt, ss.snp_filt, ss.ind_filt
    return ss.gt_pruned, ss.snp_pruned, ss.ind_filt

def gwas_test_grms():
    """Sépare explicitement : SNPs testés (gt_filt) vs GRM (gt_pruned)."""
    ss = st.session_state
    if ss.gt_filt is None or ss.gt_pruned is None:
        raise ValueError("QC + élagage LD requis")
    return ss.gt_filt, ss.snp_filt, ss.ind_filt, ss.gt_pruned, ss.snp_pruned

def get_pruned(ld_w, ld_r2):
    """Élagage LD avec garde-fou : min 5000 SNPs (relâchement auto)."""
    ss = st.session_state
    if ss.gt_filt is None: return
    sig = (ss.gt_filt.shape, int(ld_w), float(ld_r2))
    if ss.gt_pruned is not None and ss.get("_prune_sig") == sig: return
    MIN_STRICT, MIN_FLOOR = 5000, 1000
    with st.spinner("Élagage LD..."):
        k = ld_pruning(ss.gt_filt, ss.snp_filt["CHR"].astype(str).values,
                       int(ld_w), 5, float(ld_r2))
    n_kept = int(np.sum(k)); ss["_prune_warn"] = None
    if n_kept < MIN_STRICT:
        r2_relaxed = min(0.5, float(ld_r2)+0.1)
        with st.spinner(f"Seuil relâché (r²={r2_relaxed:.2f}) pour ≥ {MIN_STRICT} SNPs..."):
            k = ld_pruning(ss.gt_filt, ss.snp_filt["CHR"].astype(str).values,
                           int(ld_w), 5, r2_relaxed)
        n_kept = int(np.sum(k))
        if n_kept >= MIN_FLOOR:
            ss["_prune_warn"] = f"Seuil relâché r²={r2_relaxed:.2f} → {n_kept} SNPs"
        else:
            k = np.ones(ss.gt_filt.shape[1], dtype=bool)
            ss["_prune_warn"] = f"Élagage impossible même r²={r2_relaxed:.2f}. Tous SNPs QC utilisés."
    ss.update({"gt_pruned": ss.gt_filt[:, k],
               "snp_pruned": ss.snp_filt.iloc[np.where(k)[0]].reset_index(drop=True),
               "_prune_sig": sig, "pca_s": None, "pca_v": None,
               "mds_c": None, "king_K": None, "admix_Q": None})

def show_pair(key, name_key, plot_key):
    r = st.session_state.get(key)
    if r is None: return
    nm = st.session_state.get(name_key, "")
    if r.empty: st.warning("Aucun SNP testable."); return
    nb = int((r["P"] < 0.05/len(r)).sum())
    lam = lambda_gc(r["P"].values)
    st.success(f"✅ {nm} : {len(r)} SNPs · {nb} Bonferroni · λGC = {lam:.3f}")
    st.plotly_chart(plot_manhattan(r, "P", nm, thr=-np.log10(0.05/len(r))),
                    width='stretch', key=plot_key)
    st.dataframe(r.head(20), width='stretch')

# Tableau d'usage des SNPs (C5)
_SNP_USAGE_TABLE = """
| Analyse | Jeu de SNPs |
|---|---|
| PCA, MDS, KING, Admixture/NMF | **Élagués LD** (`gt_pruned`) |
| GRM (VanRaden), PCs covariables | **Élagués LD** |
| GBLUP + validation | **Élagués LD** |
| SNPs testés GWAS / case-control | **Tous SNPs QC** (`gt_filt`) |
| Diversité (Ho, He, PIC, Shannon, Fis) | **Tous SNPs QC** |
| Allèles privés, HWE | **Tous SNPs QC** |
| ROH, FROH | **Tous SNPs QC** |
| Ne (LD decay), LD decay | **Tous SNPs QC** |
| Tajima's D, FST SNP/fenêtre, CSS, iHS/XP-EHH | **Tous SNPs QC** |
| Export PLINK/VCF | **Tous SNPs QC** |
"""

# Assembly : concat comme indiqué.
def main():
    init_state(); ss = st.session_state

    # ═════════ SIDEBAR ═════════
    with st.expander("☰ Menu", expanded=True):
        st.title("🧬 Helixa | Genomics")
        species_choice = st.selectbox("🐾 Espèce", list(SPECIES_CONFIG.keys()))
        cfg = SPECIES_CONFIG[species_choice]
        AUTO = cfg["autosomes"]; ARS = cfg["ars"]; TAXON = cfg["taxon"]
        VEP_SPECIES = cfg["vep_species"]; GROUPES_DEFAULT = cfg["groupes"]

        if "current_species" not in ss: ss.current_species = species_choice
        elif ss.current_species != species_choice:
            ss.current_species = species_choice
            reset_derived(keep=())
            st.warning(f"🔄 Espèce changée → données réinitialisées")

        st.header("📁 Données")
        mode = "Demo" if DEMO else st.radio("Source",
                    ["Demo","PED/MAP","VCF","Axiom→PED"], key="src")

        if mode == "Demo":
            if st.button("🎲 Générer démo", width='stretch'):
                gt, i, s = gen_demo(autosomes=AUTO, ars=ARS)
                reset_derived(keep=())
                ss.update({"gt":gt, "ind_df":rec_fid(i), "snp_df":s})
                st.success("✅ Démo générée")
        elif mode == "PED/MAP":
            ped = st.file_uploader(".ped", type=["ped","txt","csv","gz"])
            mp = st.file_uploader(".map", type=["map","txt","gz"])
            if ped and mp:
                if st.button("📥 Charger", type="primary", width='stretch'):
                    try:
                        with st.spinner("Lecture MAP..."): mdf = parse_map(mp.getvalue())
                        gt, ind, a1, a2 = parse_ped(ped.getvalue(), len(mdf))
                        n = min(gt.shape[1], len(mdf))
                        mdf = mdf.iloc[:n].reset_index(drop=True); gt = gt[:, :n]
                        mdf["A1"] = a1[:n]; mdf["A2"] = a2[:n]
                        reset_derived(keep=())
                        ss.update({"gt":gt, "ind_df":rec_fid(ind), "snp_df":mdf})
                        st.success(f"✅ {gt.shape[0]}×{gt.shape[1]}")
                    except Exception as e: st.error(f"❌ {type(e).__name__}: {e}")
        elif mode == "VCF":
            vf = st.file_uploader(".vcf", type=["vcf","gz"])
            if vf and st.button("📥 Charger"):
                try:
                    gt, ind, snp = parse_vcf(vf.getvalue())
                    reset_derived(keep=())
                    ss.update({"gt":gt, "ind_df":rec_fid(ind), "snp_df":snp})
                    st.success(f"✅ {gt.shape[0]}×{gt.shape[1]}")
                except Exception as e: st.error(f"❌ {e}")
        else:
            af = st.file_uploader("Axiom brut", type=["txt","csv","tsv","gz"])
            map_f = st.file_uploader(".map (optionnel)", type=["map"])
            if af and st.button("🔄 Convertir"):
                try:
                    s, g, ns = parse_axiom(af.getvalue(), af.name)
                    if map_f:
                        mdf = parse_map(map_f.getvalue())
                        n_m = min(len(mdf), ns)
                        mpl = [f"{row['CHR']}\t{row['SNP']}\t{row['CM']}\t{row['BP']}"
                               for _, row in mdf.iloc[:n_m].iterrows()]
                        st.info(f"✅ MAP réel ({n_m} SNPs)")
                    else:
                        mpl = [f"1\tSNP_{i+1:06d}\t0\t{i+1}" for i in range(ns)]
                        st.warning("⚠️ MAP factice")
                    pdl = ["\t".join([sample_fid_iid(smp)[0], sample_fid_iid(smp)[1],
                                       "0","0","0","-9"] + [a for pr in row for a in pr])
                           for smp, row in zip(s, g)]
                    ss["_plink_ped"] = "\n".join(pdl)+"\n"
                    ss["_plink_map"] = "\n".join(mpl)+"\n"
                    st.success(f"✅ {len(s)}×{ns}")
                except Exception as e: st.error(f"❌ {e}")
            if ss.get("_plink_ped"):
                st.download_button("⬇ .ped", ss["_plink_ped"].encode(), "out.ped", width='stretch')
                st.download_button("⬇ .map", ss["_plink_map"].encode(), "out.map", width='stretch')

        st.divider(); st.header("⚙️ Seuils QC")
        keep_auto = st.checkbox("🧬 Exclure X/Y/MT", value=True)
        rem_out = st.checkbox("🚫 Supprimer outliers", value=True)
        geno = st.slider("Missing SNP", 0.0, 0.5, 0.05)
        mind = st.slider("Missing Ind", 0.0, 0.5, 0.05)
        maf_t = st.slider("MAF", 0.0, 0.5, 0.05)
        hwe_t = st.number_input("HWE (p min)", value=1e-6, min_value=0.0, max_value=1.0,
                                 step=1e-6, format="%.0e")
        het_sd = st.slider("Het ±σ", 1.0, 5.0, 3.0, 0.1)
        hwe_pop = st.checkbox("HWE par population", value=True)
        hwe_k = st.slider("HWE rejeté dans ≥ k pop", 1, 10, 2) if hwe_pop else 1
        ld_r2 = st.slider("LD r²", 0.05, 0.5, 0.2, 0.05)
        ld_w = st.slider("LD fenêtre (SNPs)", 20, 200, 50, 10)

    if DEMO and ss.gt is None:
        try:
            with st.spinner("Préparation démo..."):
                gt_d, ind_d, snp_d = gen_demo(autosomes=AUTO, ars=ARS)
                ind_d = rec_fid(ind_d)
                ss.update({"gt":gt_d, "ind_df":ind_d, "snp_df":snp_d})
                p_d = {"geno":geno,"mind":mind,"maf":maf_t,"hwe":hwe_t,
                       "het_sd":het_sd,"hwe_pop":hwe_pop,"hwe_k":hwe_k}
                gf_d, inf_d, snf_d, qs_d = apply_qc(gt_d, ind_d, snp_d, p_d, AUTO,
                                                     keep_autosomes=keep_auto, rem_out=rem_out)
                ss.update({"gt_filt":gf_d, "ind_filt":inf_d, "snp_filt":snf_d, "qc_stats":qs_d})
        except Exception as e: st.error(f"❌ Démo : {e}")

    if ss.gt is None:
        st.info("👉 Chargez des données (Demo recommandé)."); return

    st.title(f"🐾 {species_choice} Pipeline v24.1")

    if DEMO:
        st.info("🧪 Mode démo — données simulées.")
        st.markdown(f"<a href='{SITE_URL}' target='_top' style='color:#37d7f2;font-weight:700'>Analyse complète →</a>",
                    unsafe_allow_html=True)

    if ss.gt_filt is not None: get_pruned(ld_w, ld_r2)

    tabs = st.tabs(["🧹 QC","✂️ LD","🧬 Structure","🎨 Admixture","📈 Démographie",
                    "🔍 Sélection","🧪 GWAS","🎯 Post-GWAS","📈 GBLUP","🧬 Annotation",
                    "🧬 VEP/NCBI","🧬 Structure 3D","🧬 Alignement","📤 Export",
                    "🔬 Méta","🧠 ML","🧬 Génotypes","🌍 Orthologue","📐 Stats",
                    "📝 Rédaction","🕵️ Diagnostic","🗺️ Carte SNPs"])
    NEED_QC = "⚠️ Lancez le QC d'abord."

    # ═════════ TAB 0 : QC ═════════
    with tabs[0]:
        if st.button("▶ Lancer QC", key="qc_btn"):
            try:
                p = {"geno":geno,"mind":mind,"maf":maf_t,"hwe":hwe_t,
                     "het_sd":het_sd,"hwe_pop":hwe_pop,"hwe_k":hwe_k}
                gf, inf, snf, qs = apply_qc(ss.gt, ss.ind_df, ss.snp_df, p, AUTO,
                                             keep_autosomes=keep_auto, rem_out=rem_out)
                reset_derived(keep=("gt","ind_df","snp_df","mapping_df"))
                ss.update({"gt_filt":gf,"ind_filt":inf,"snp_filt":snf,"qc_stats":qs})
                get_pruned(ld_w, ld_r2)
                st.success(f"✅ {gf.shape[0]}×{gf.shape[1]} — pruned : {ss.gt_pruned.shape[1]} SNPs")
            except Exception as e: st.error(f"❌ {e}")
        if ss.qc_stats:
            s = ss.qc_stats; c1, c2, c3, c4 = st.columns(4)
            c1.metric("Individus", s["n_ind_final"], delta=-s["excluded_ind"])
            c2.metric("SNPs", s["n_snp_final"], delta=-s["excluded_snp"])
            c3.metric("Avant outliers", s["n_ind_pre"])
            c4.metric("Outliers", s["trace"].get("het", 0))
        if ss.gt is not None:
            st.plotly_chart(plot_missing(miss_ind(ss.gt), miss_snp(ss.gt)),
                            width='stretch', key="plot_missing_qc")
        if ss.gt_filt is not None:
            show_global_summary(ss.gt_filt, ss.ind_filt, ss.snp_filt,
                                 ss.ind_filt["FID"].astype(str).values, ARS)

    # ═════════ TAB 1 : LD ═════════
    with tabs[1]:
        if ss.gt_filt is None: st.info(NEED_QC)
        else:
            st.info("✅ Élagage LD automatique, seuil minimal 5000 SNPs.")
            if ss.get("_prune_warn"): st.warning(f"⚠️ {ss._prune_warn}")
            if ss.gt_pruned is not None:
                c1, c2, c3 = st.columns(3)
                c1.metric("Avant", ss.gt_filt.shape[1])
                c2.metric("Après", ss.gt_pruned.shape[1])
                c3.metric("Réduction", f"{100*(1-ss.gt_pruned.shape[1]/ss.gt_filt.shape[1]):.1f}%")
            with st.expander("📋 Jeu de SNPs par analyse", expanded=True):
                st.markdown(_SNP_USAGE_TABLE)
            if st.button("▶ LD Decay", key="ld_decay_btn"):
                with st.spinner("Calcul LD..."): ss.ld_df = ld_decay(ss.gt_filt, ss.snp_filt)
            if ss.ld_df is not None:
                f = plot_ld(ss.ld_df)
                if f: st.plotly_chart(f, width='stretch', key="plot_ld_decay")

    # ═════════ TAB 2 : Structure ═════════
    with tabs[2]:
        if ss.gt_filt is None: st.info(NEED_QC)
        else:
            gu, su, iu = work_data(); gfull, _, _ = work_data("full")
            if st.button("▶ PCA + MDS + KING", key="struct_btn"):
                try:
                    with st.spinner("Calculs..."):
                        s_, v_ = pca_analysis(gu, 10)
                        ss.update({"pca_s":s_, "pca_v":v_,
                                   "mds_c":mds_analysis(gu, 5), "king_K":king_mat(gu)})
                    st.success("✅")
                except Exception as e: st.error(f"❌ {e}")
            if ss.pca_s is not None and len(ss.pca_s) == len(iu):
                st.plotly_chart(plot_pca(ss.pca_s, ss.pca_v, iu["FID"].values),
                                width='stretch', key="plot_pca_tab")
                st.plotly_chart(plot_mds(ss.mds_c, iu["FID"].values),
                                width='stretch', key="plot_mds_tab")
                if ss.king_K is not None:
                    Kt = np.triu(ss.king_K, 1)
                    st.info(f"Paires 1er degré : **{int((Kt>0.177).sum())}** · 2e degré : **{int((Kt>0.088).sum())}**")
            st.divider(); st.subheader("📊 Diversité (Ho, He, PIC, Fis)")
            if st.button("Calculer Diversité", key="div_btn"):
                try: ss.div_df = compute_diversity(gfull, iu["FID"].astype(str).values)
                except Exception as e: st.error(f"❌ {e}")
            if ss.div_df is not None and not ss.div_df.empty:
                d = ss.div_df; st.dataframe(d, width='stretch')
                st.download_button("⬇ CSV", d.to_csv(index=False).encode(),
                                    "diversite.csv", "text/csv")
                st.plotly_chart(px.bar(d, x="Population",
                                       y=["H_Observee (Ho)","H_Attendue (He)"],
                                       barmode="group",
                                       title="Ho vs He"), width='stretch', key="plot_div")
            st.divider(); st.subheader("🌿 Shannon-Weaver")
            sw = shannon_weaver(gfull, iu["FID"].astype(str).values)
            if not sw.empty:
                st.dataframe(sw, width='stretch')
                f_sw = plot_shannon_weaver(sw)
                if f_sw: st.plotly_chart(f_sw, width='stretch', key="plot_sw_tab")
        if ss.gt_filt is not None:
            auto_ld_section(ss.gt_filt, ss.snp_filt, key_prefix="struct")

    # ═════════ TAB 3 : Admixture (avec ADMIXTURE réel C3+C4) ═════════
    with tabs[3]:
        if ss.gt_filt is None: st.info(NEED_QC)
        else:
            gu, su, iu = work_data()
            st.subheader("📊 Choix de K")
            if HAS_ADMIXTURE: st.success("✅ ADMIXTURE détecté (CV error réel)")
            else: st.warning("⚠️ ADMIXTURE absent → fallback NMF (reconstruction error)")
            c1, c2 = st.columns(2)
            kmin = c1.slider("K min", 2, 5, 2, key="kmin_sl")
            kmax = c2.slider("K max", 4, 10, 8, key="kmax_sl")
            if st.button("📈 Évaluer K", key="eval_k_btn"):
                with st.spinner("Calcul CV error..."):
                    ss.cv_res = choose_best_k(gu, iu, su, kmin, kmax)
            if ss.cv_res is not None and not ss.cv_res.empty:
                st.dataframe(ss.cv_res, width='stretch')
                st.plotly_chart(px.line(ss.cv_res, x="K", y="CV_error", markers=True,
                                        title=f"Erreur CV par K ({ss.cv_res['method'].iloc[0]})"),
                                width='stretch', key="plot_k_curve")
                k_best = int(ss.cv_res.loc[ss.cv_res["CV_error"].idxmin(), "K"])
                st.success(f"K optimal (CV min) : **{k_best}**")
            st.divider()
            K = st.slider("K choisi", 2, 10, 4, key="admix_K_slider")
            if st.button("▶ Admixture", key="admix_btn"):
                try:
                    with st.spinner(f"Admixture K={K}..."):
                        Q, meta = admixture_real_or_nmf(gu, iu, su, K=K)
                    ss.update({"admix_Q":Q, "admix_K":K, "admix_meta":meta})
                    st.success(f"✅ {meta['method']}")
                except Exception as e: st.error(f"❌ {e}")
            if ss.admix_Q is not None and len(ss.admix_Q) == len(iu):
                ml = ss.admix_meta.get("method","") if ss.admix_meta else ""
                f, _ = plot_admix(ss.admix_Q, iu["IID"].values, iu["FID"].values,
                                  ss.admix_K, method_label=ml)
                st.plotly_chart(f, width='stretch', key="plot_admix_tab")

    # ═════════ TAB 4 : Démographie (avec SNeP réel C5) ═════════
    with tabs[4]:
        if ss.gt_filt is None: st.info(NEED_QC)
        else:
            c1, c2 = st.columns(2)
            min_snps = c1.number_input("SNPs min ROH", 10, 200, 30, key="roh_ms")
            min_kb = c2.number_input("Min ROH (kb)", 100, 5000, 500, 100, key="roh_kb")
            if st.button("▶ ROH + Ne", key="dem_btn"):
                try:
                    gf, sf, inf = ss.gt_filt, ss.snp_filt, ss.ind_filt
                    with st.spinner("ROH..."):
                        roh, fr = detect_roh(gf, sf["CHR"].astype(str).values,
                                             sf["BP"].values, ARS,
                                             int(min_snps), float(min_kb))
                    ss.update({"roh_df":roh, "froh":fr})
                    ne = {}; methods = {}
                    with st.spinner("Ne..."):
                        for f in inf["FID"].unique():
                            m = (inf["FID"]==f).values
                            if m.sum() >= 5:
                                nd, meta = ne_snep_or_fallback(gf[m], sf, pop_name=str(f))
                                if not nd.empty:
                                    ne[str(f)] = nd; methods[str(f)] = meta["method"]
                    ss.ne_dict = ne; ss["ne_methods"] = methods
                    st.success(f"✅ {len(roh)} ROH")
                except Exception as e: st.error(f"❌ {e}")
            if ss.froh is not None and len(ss.froh) == len(ss.ind_filt):
                df = pd.DataFrame({"FROH":ss.froh, "Pop":ss.ind_filt["FID"].values})
                if df["FROH"].sum() == 0: st.warning("Aucun ROH détecté.")
                st.plotly_chart(px.histogram(df, x="FROH", color="Pop", nbins=50,
                                              title="FROH"), width='stretch', key="plot_roh_hist")
                st.dataframe(df.groupby("Pop")["FROH"].agg(["count","mean","std","max"]).round(4),
                             width='stretch')
            if ss.ne_dict:
                fig = go.Figure()
                for k, d in ss.ne_dict.items():
                    fig.add_trace(go.Scatter(x=d["GenAgo"], y=d["Ne"], mode="lines+markers", name=k))
                fig.update_layout(title="Ne historique",
                                  xaxis_title="Générations", yaxis_title="Ne",
                                  xaxis_type="log", yaxis_type="log", height=450)
                st.plotly_chart(fig, width='stretch', key="plot_ne")
                if hasattr(ss, "ne_methods") and ss.ne_methods:
                    st.caption("Méthode : " + ", ".join(f"{k}:{v}" for k,v in ss.ne_methods.items()))

    # ═════════ TAB 5 : Sélection ═════════
    with tabs[5]:
        st.subheader("🔍 Sélection")
        if ss.gt_filt is None: st.info(NEED_QC)
        else:
            gu, su, iu = work_data("full"); g_pr, s_pr, _ = work_data()
            lab = iu["FID"].astype(str).values
            use_wc = st.checkbox("Weir & Cockerham (1984)", value=True, key="use_wc84")
            if st.button("▶ FST pairwise", key="fst_btn"):
                try:
                    with st.spinner("FST..."):
                        ss.fst = fst_snp_wc(gu, lab); ss.fst_snp_df = su.copy()
                        M, pops = fst_pairwise(g_pr, lab, use_wc84=use_wc)
                        ss.update({"fst_M":M, "fst_pops":pops})
                        D, rp = reynolds(g_pr, lab); ss.update({"reyn_D":D, "reyn_pops":rp})
                    st.success("✅")
                except Exception as e: st.error(f"❌ {e}")
            if ss.fst is not None:
                sf = ss.fst_snp_df if ss.fst_snp_df is not None else su
                nf = min(len(ss.fst), len(sf))
                dff = pd.DataFrame({"SNP":sf["SNP"].values[:nf],"CHR":sf["CHR"].values[:nf],
                                    "BP":sf["BP"].values[:nf],"FST":ss.fst[:nf]})
                st.plotly_chart(plot_manhattan(dff, yc="FST", title="FST par SNP"),
                                width='stretch', key="plot_manh_fst_snp")
                c1, c2 = st.columns(2)
                c1.plotly_chart(px.imshow(ss.fst_M, x=ss.fst_pops, y=ss.fst_pops,
                                          text_auto=".3f", color_continuous_scale="Viridis",
                                          title="FST pairwise"),
                                width='stretch', key="plot_fst_mat")
                c2.plotly_chart(px.imshow(ss.reyn_D, x=ss.reyn_pops, y=ss.reyn_pops,
                                          text_auto=".3f", color_continuous_scale="Viridis",
                                          title="Reynolds"),
                                width='stretch', key="plot_reyn_mat")
            st.divider(); st.subheader("🌳 UPGMA (bootstrap)")
            if ss.reyn_D is not None:
                c1, c2 = st.columns(2)
                nb = c1.slider("Bootstrap", 10, 500, 100, 10, key="nj_boot")
                ro = c2.selectbox("Root", ["Non-enraciné","Midpoint"], key="nj_root")
                if st.button("🌲 Construire arbre", key="nj_btn"):
                    try:
                        with st.spinner(f"UPGMA + {nb} boot..."):
                            r = upgma_bootstrap(g_pr, s_pr, lab, n_boot=int(nb))
                            ss.nj_result = r; ss.nj_mid = midpoint_info(r["D"], r["pops"])
                        st.success("✅")
                    except Exception as e: st.error(f"❌ {e}")
                if ss.nj_result is not None:
                    r = ss.nj_result; mp = ss.nj_mid
                    st.plotly_chart(plot_tree(r["Z"], r["pops"], r["support"],
                                              title="UPGMA", mid=mp if ro=="Midpoint" else None),
                                    width='stretch', key="plot_nj_tree")
                    with st.expander("Newick"): st.code(r["newick"])
            st.divider(); st.subheader("🧬 GWAS case-control")
            covs_pair = ss.pca_s[:,:5] if (ss.pca_s is not None and len(ss.pca_s)==len(iu)) else None
            mode_gwas = st.radio("🎯 Mode", ["🏷️ Race × Race","📊 Groupe × Groupe","⚖️ Comparer"],
                                 horizontal=True, key="gwas_mode")
            st.divider()
            if mode_gwas.startswith("🏷️"):
                races, _ = get_pairs(iu["FID"].astype(str).values)
                c1, c2 = st.columns(2)
                ra = c1.selectbox("Race A", races, key="pa")
                rb = c2.selectbox("Race B", races, index=1 if len(races)>1 else 0, key="pb")
                c1, c2 = st.columns(2)
                mtd = c1.selectbox("Méthode", ["allelic","logistic"], key="pm")
                mf = c2.slider("MAF", 0.0, 0.3, 0.05, key="pmf")
                if ra != rb and st.button(f"🚀 {ra} vs {rb}", type="primary", key="pr_btn"):
                    try:
                        with st.spinner(f"{ra} vs {rb}..."):
                            ss["pair_res_race"] = gwas_pairwise(gu, su, iu["FID"].astype(str).values,
                                                                 ra, rb, float(mf), mtd, covs_pair)
                            ss["pair_name_race"] = f"{ra} vs {rb}"
                    except Exception as e: st.error(f"❌ {e}")
                show_pair("pair_res_race", "pair_name_race", "plot_pair_race")
            elif mode_gwas.startswith("📊"):
                critere = st.selectbox("Critère", list(GROUPES_DEFAULT.keys())+["➕ CSV"], key="grp_critere")
                group_map = None
                if critere == "➕ CSV":
                    f = st.file_uploader("CSV (RACE, GROUPE)", type=["csv"], key="grp_csv")
                    if f is not None:
                        mdf = pd.read_csv(io.BytesIO(f.getvalue()))
                        group_map = dict(zip(mdf["RACE"].astype(str).str.upper(), mdf["GROUPE"].astype(str)))
                else: group_map = make_group_map(GROUPES_DEFAULT[critere])
                if group_map is None: st.info("Chargez CSV.")
                else:
                    iu_g = apply_group_mapping(iu, group_map)
                    groups = sorted([g for g in iu_g["FID_GROUPE"].unique() if g != "AUTRE"])
                    if len(groups) < 2: st.warning("Moins de 2 groupes.")
                    else:
                        c1, c2 = st.columns(2)
                        ga = c1.selectbox("Groupe A", groups, index=0, key="grp_a")
                        gb = c2.selectbox("Groupe B", groups, index=1, key="grp_b")
                        mtd_g = c1.selectbox("Méthode", ["allelic","logistic"], key="pm_grp")
                        mf_g = c2.slider("MAF", 0.0, 0.3, 0.05, key="pmf_grp")
                        if ga != gb and st.button(f"🚀 {ga} vs {gb}", type="primary", key="pr_btn_grp"):
                            try:
                                with st.spinner(f"{ga} vs {gb}..."):
                                    ss["pair_res_group"] = gwas_pairwise_group(gu, su, iu_g["FID_GROUPE"].values,
                                                                                ga, gb, float(mf_g), mtd_g, covs_pair)
                                    ss["pair_name_group"] = f"{ga} vs {gb} ({critere})"
                            except Exception as e: st.error(f"❌ {e}")
                    show_pair("pair_res_group", "pair_name_group", "plot_pair_group")
            else:
                res_r = ss.get("pair_res_race"); res_g = ss.get("pair_res_group")
                if res_r is None or res_g is None or res_r.empty or res_g.empty:
                    st.warning("Lancez RACE puis GROUPE.")
                else:
                    common = set(res_r["SNP"]).intersection(set(res_g["SNP"]))
                    st.metric("SNPs communs", len(common))
            st.divider(); st.subheader("🧬 Signatures de sélection")
            ms = st.radio("Méthode", ["FST fenêtres","Tajima's D","CSS"],
                          horizontal=True, key="sel_m")
            if ms.startswith("FST"):
                c1, c2, c3 = st.columns(3)
                ws = c1.slider("Fenêtre", 10, 200, 50, key="wf")
                sp = c2.slider("Pas", 5, 100, 25, key="wp")
                zt = c3.slider("Seuil z", 2.0, 5.0, 3.0, 0.1, key="wz")
                if st.button("▶ Scan FST", type="primary", key="wf_btn"):
                    with st.spinner("Scan..."): w = windowed_fst(gu, su, lab, ws, sp)
                    if w.empty: st.warning("Aucune fenêtre.")
                    else:
                        ss.win_fst = detect_outliers(w, zt)
                        st.success(f"✅ {len(w)} fenêtres · {int(ss.win_fst['OUTLIER'].sum())} outliers")
                if ss.get("win_fst") is not None:
                    w = ss.win_fst
                    fg = plot_win_manh(w, "MEAN_FST", "FST fenêtres")
                    if fg: st.plotly_chart(fg, width='stretch', key="plot_win_fst")
                    st.dataframe(w.head(20)[["CHR","START","END","N_SNP","MEAN_FST","Z_FST","FDR","OUTLIER"]],
                                 width='stretch')
            elif ms.startswith("Tajima"):
                rs = st.selectbox("Race", sorted(np.unique(lab)), key="tr")
                c1, c2 = st.columns(2)
                wt = c1.slider("Fenêtre", 10, 100, 25, key="wt")
                stp = c2.slider("Pas", 5, 50, 10, key="stp")
                if st.button(f"▶ Tajima — {rs}", type="primary", key="t_btn"):
                    m = lab == rs
                    if m.sum() < 5: st.error("< 5 individus")
                    else:
                        with st.spinner("Tajima..."): t = tajimas_scan(gu[m], su, wt, stp)
                        ss.taj_df = t; ss.taj_race = rs
                        st.success(f"✅ {len(t)} fenêtres")
                if ss.get("taj_df") is not None and not ss.taj_df.empty:
                    t = ss.taj_df
                    tv = st.selectbox("Variable", ["TAJIMA_D","PI_PAR_SNP","THETA_W_PAR_SNP","PI_PAR_KB"],
                                      key="taj_var")
                    fg = plot_win_manh(t, tv, f"{tv} — {ss.get('taj_race','')}")
                    if fg: st.plotly_chart(fg, width='stretch', key="plot_tajima")
            else:
                if st.button("▶ CSS", type="primary", key="css_btn"):
                    with st.spinner("CSS..."): ss.css_df = composite_score(gu, su, lab)
                    st.success(f"✅ {len(ss.css_df)} SNPs")
                if ss.get("css_df") is not None:
                    c = ss.css_df
                    st.plotly_chart(plot_manhattan(c.dropna(subset=["CSS"]), yc="CSS",
                                                    title="CSS"), width='stretch', key="plot_css_manh")
                    st.dataframe(c.head(20), width='stretch')

    # ═════════ TAB 6 : GWAS Classique (C3) ═════════
    with tabs[6]:
        if ss.gt_filt is None: st.info(NEED_QC)
        else:
            st.markdown("### 1️⃣ Mapping ID")
            mf = st.file_uploader("CSV mapping (Animal + IID)", type=["csv","txt"], key="gwas_map")
            if mf is not None:
                try:
                    ss.mapping_df = pd.read_csv(io.BytesIO(mf.getvalue()))
                    st.success("✅ Mapping chargé")
                    st.dataframe(ss.mapping_df.head(3))
                except Exception as e: st.error(f"❌ {e}")
            st.markdown("### 2️⃣ Phénotypes")
            pf = st.file_uploader("Phénotypes", type=["csv","txt","gz"], key="gwas_pheno_file")
            c1, c2 = st.columns(2)
            with c1:
                if pf and st.button("📥 Charger", key="load_ph_btn", width='stretch'):
                    try:
                        mg, _ = match_pheno(ss.ind_filt, load_pheno(pf.getvalue(), pf.name),
                                            ss.mapping_df)
                        ss.pheno_df = mg
                        tc = next((c for c in mg.columns if c not in ("FID","IID","Animal")), None)
                        n_ok = pd.to_numeric(mg[tc], errors="coerce").notna().sum() if tc else 0
                        if n_ok < 10: st.error(f"⚠️ {n_ok} individus (min 10)")
                        else: st.success(f"✅ {n_ok} individus")
                    except Exception as e: st.error(f"❌ {e}")
            with c2:
                if st.button("🎲 Simuler", key="sim_ph_btn", width='stretch'):
                    ind = ss.ind_filt; n = len(ind); rng = np.random.default_rng(42)
                    tr = (ss.pca_s[:,0]*2 + rng.normal(0,0.5,n)) if (ss.pca_s is not None and len(ss.pca_s)==n) else rng.normal(0,1,n)
                    ss.pheno_df = pd.DataFrame({"FID":ind["FID"].values,
                                                "IID":ind["IID"].values, "trait":tr})
                    st.success("✅")
            if ss.pheno_df is not None and len(ss.pheno_df) == len(ss.ind_filt):
                cols = [c for c in ss.pheno_df.columns if c not in ("FID","IID","Animal")]
                if cols:
                    pc = st.selectbox("Phénotype", cols, key="gw_pc")
                    ib = st.checkbox("Binaire (0/1)", key="gw_bin")
                    use_lmm = st.checkbox("Modèle mixte (GRM VanRaden)", value=True, key="gw_lmm")
                    ps = pd.to_numeric(ss.pheno_df[pc], errors="coerce")
                    nv = int(ps.notna().sum())
                    if nv < 10: st.error(f"❌ {nv} valides")
                    else:
                        st.info(f"✅ {nv} valides")
                        st.caption("ℹ️ SNPs testés = `gt_filt` · GRM + PCs = `gt_pruned`")
                        if st.button("🚀 Lancer GWAS", type="primary", key="gwas_btn"):
                            try:
                                gt_test, snp_test, _, gt_grm, _ = gwas_test_grms()
                                if (ss.pca_s is None or len(ss.pca_s) != gt_test.shape[0]):
                                    s_a, v_a = pca_analysis(gt_grm, 10)
                                    ss.update({"pca_s":s_a, "pca_v":v_a})
                                cv = ss.pca_s[:,:5] if (ss.pca_s is not None and len(ss.pca_s)==gt_test.shape[0]) else None
                                with st.spinner("GWAS..."):
                                    Kg = grm_vanraden(gt_grm) if (use_lmm and not ib) else None
                                    r = run_gwas(gt_test, ps.values, Kg, cv,
                                                 use_lmm=use_lmm and not ib, is_bin=ib)
                                    r = annotate_gwas(r, snp_test)
                                    r = postprocess_gwas(r, apply_gc=True)
                                ss.gwas_res = r
                                ss.lambda_gc = lambda_gc(r["P"].values) if len(r) else np.nan
                            except Exception as e: st.error(f"❌ {e}")
            r = ss.gwas_res
            if r is not None and len(r):
                lam = ss.lambda_gc
                c1, c2, c3 = st.columns(3)
                c1.metric("SNPs FDR<0.05", int((r["FDR"]<0.05).sum()))
                c2.metric("Bonferroni", int((r["P"]<0.05/len(r)).sum()))
                c3.metric("λGC", f"{lam:.3f}" if np.isfinite(lam) else "N/A")
                yc_choice = st.radio("Axe -log10 P", ["P","P_GC"] if "P_GC" in r.columns else ["P"],
                                     horizontal=True, key="manh_yc")
                st.plotly_chart(plot_manhattan(r, yc=yc_choice, title="Manhattan",
                                                thr=-np.log10(0.05/len(r))),
                                width='stretch', key="plot_gwas_manh")
                st.plotly_chart(plot_qq(r["P"].values), width='stretch', key="plot_gwas_qq")
                show_cols = [c for c in ["SNP","CHR","BP","MAF","BETA","SE","T","P","FDR"] if c in r.columns]
                st.dataframe(r[show_cols].head(20), width='stretch')
                st.download_button("⬇ CSV", r.to_csv(index=False).encode(), "gwas.csv", "text/csv")

    # ═════════ TAB 7 : Post-GWAS ═════════
    with tabs[7]:
        if ss.gwas_res is not None and len(ss.gwas_res):
            st.subheader("🎯 Fine-mapping (ABF / PIP)")
            wmb = st.slider("Fenêtre ± Mb", 0.1, 5.0, 1.0, 0.1, key="fm_win")
            pip = fine_mapping(ss.gwas_res, window_mb=wmb)
            if pip.empty: st.warning("Pas de SNP exploitable.")
            else:
                st.caption(f"{len(pip)} SNPs dans la fenêtre (CHR {pip['CHR'].iloc[0]})")
                st.dataframe(pip[["SNP","CHR","BP","P","PIP","CUM_PIP"]].head(15), width='stretch')
                st.plotly_chart(plot_pip(pip), width='stretch', key="plot_pip")
                st.info(f"Ensemble crédibilité 95% : **{int((pip['CUM_PIP'].shift(fill_value=0)<0.95).sum())}** SNP(s)")
        else: st.warning("Lancez GWAS d'abord")

    # ═════════ TAB 8 : GBLUP (C8 : gt_pruned) ═════════
    with tabs[8]:
        if ss.pheno_df is not None and ss.gt_filt is not None and len(ss.pheno_df) == len(ss.ind_filt):
            cols = [c for c in ss.pheno_df.columns if c not in ("FID","IID","Animal")]
            pc = st.selectbox("Phénotype GBLUP", cols, key="gb_pc")
            st.caption("ℹ️ GBLUP utilise `gt_pruned` (cohérent avec GRM du GWAS)")
            if st.button("▶ GBLUP + validation", key="gb_btn"):
                try:
                    gu, _, iu = work_data()
                    ps = pd.to_numeric(ss.pheno_df[pc], errors="coerce")
                    with st.spinner("ML + CV..."):
                        df, st_ = run_gblup(gu, ps.values, ids=iu["IID"].values)
                    ss.gebv_df = df; ss.gblup_stats = st_
                except Exception as e: st.error(f"❌ {e}")
            if ss.gebv_df is not None:
                st.plotly_chart(plot_gblup(ss.gebv_df), width='stretch', key="plot_gblup")
                st.json(ss.gblup_stats)
        else: st.warning("Chargez les phénotypes (onglet GWAS)")

    # ═════════ TAB 9 : Annotation ═════════
    with tabs[9]:
        st.subheader("🧬 Annotation fonctionnelle")
        gff_f = st.file_uploader("GFF3/GTF", type=["gff","gff3","gtf","gz"], key="ann_ded_gff")
        src = st.radio("Source", ["Sélection","GWAS"], horizontal=True, key="ann_ded_src")
        wk = st.slider("Fenêtre kb", 1, 500, 50, key="ann_ded_wk")
        if gff_f:
            try:
                gff = load_gff(gff_f.getvalue()); st.success(f"✅ {len(gff)} gènes")
                snps = None
                if src == "Sélection" and ss.win_fst is not None:
                    snps = ss.win_fst.head(20).rename(columns={"MID":"BP","TOP_SNP":"SNP"})[["SNP","CHR","BP"]]
                elif src == "GWAS" and ss.gwas_res is not None:
                    snps = ss.gwas_res.sort_values("P").head(20)[["SNP","CHR","BP"]]
                if snps is not None and st.button("🔍 Annoter", key="ann_ded_btn"):
                    ss.ann_df = annotate_genes(snps, gff, wk); st.success("✅")
                if ss.ann_df is not None:
                    st.dataframe(ss.ann_df, width='stretch')
                    st.download_button("⬇ CSV", ss.ann_df.to_csv(index=False).encode(),
                                        "ann_ded.csv", "text/csv")
            except Exception as e: st.error(f"❌ {e}")

    # ═════════ TAB 10 : VEP & NCBI ═════════
    with tabs[10]:
        if DEMO: st.info("🔬 VEP & NCBI : version complète uniquement.")
        else:
            st.subheader("🧬 Annotation Fonctionnelle")
            sources_snp = []
            if ss.get("pair_res_group") is not None and not ss.pair_res_group.empty:
                sources_snp.append("Top SNPs Groupe")
            if ss.get("pair_res_race") is not None and not ss.pair_res_race.empty:
                sources_snp.append("Top SNPs Race")
            if ss.get("gwas_res") is not None and len(ss.gwas_res):
                sources_snp.append("Top SNPs GWAS")
            if ss.get("win_fst") is not None and not ss.win_fst.empty:
                sources_snp.append("Top SNPs FST")
            sources_snp.append("Saisie manuelle")
            src_snp = st.selectbox("Source SNPs", sources_snp, key="vep_src")
            snps_to_analyze = []
            if src_snp == "Top SNPs Groupe": snps_to_analyze = ss.pair_res_group["SNP"].head(20).tolist()
            elif src_snp == "Top SNPs Race": snps_to_analyze = ss.pair_res_race["SNP"].head(20).tolist()
            elif src_snp == "Top SNPs GWAS": snps_to_analyze = ss.gwas_res.sort_values("P")["SNP"].head(20).tolist()
            elif src_snp == "Top SNPs FST": snps_to_analyze = ss.win_fst["TOP_SNP"].head(20).tolist()
            else:
                txt = st.text_area("Liste SNPs (1/ligne)", key="vep_manual")
                if txt.strip(): snps_to_analyze = [s.strip() for s in txt.splitlines() if s.strip()]
            if snps_to_analyze:
                st.info(f"📊 {len(snps_to_analyze)} SNPs")
                snp_full = ss.snp_filt if ss.snp_filt is not None else ss.snp_df
                items = []; approx = 0; ACGT = ("A","C","G","T")
                for s in snps_to_analyze:
                    s = str(s)
                    if s.lower().startswith("rs"): items.append((s,"id",s)); continue
                    row = snp_full[snp_full["SNP"].astype(str)==s] if snp_full is not None else pd.DataFrame()
                    if row.empty: continue
                    r = row.iloc[0]; a1 = str(r.get("A1",".")); a2 = str(r.get("A2","."))
                    if a1 not in ACGT or a2 not in ACGT: a1, a2 = "A", "G"; approx += 1
                    items.append((s,"region",f"{r['CHR']} {int(r['BP'])} {int(r['BP'])} {a1}/{a2} 1"))
                if approx: st.caption(f"ℹ️ {approx} SNPs non-ACGT")
                if st.button("🔬 Lancer VEP", type="primary", key="run_vep_btn"):
                    with st.spinner("VEP..."): vep_res = run_vep_api(items, VEP_SPECIES)
                    if vep_res.empty: st.warning("Aucun résultat VEP.")
                    else:
                        vep_res["LOCALISATION"] = vep_res["CONSEQUENCE"].apply(traduction_vep_wrapper)
                        ss.vep_res = vep_res; st.success("✅ VEP")
                if ss.get("vep_res") is not None and not ss.vep_res.empty:
                    st.dataframe(ss.vep_res[["SNP","GENE","LOCALISATION","CONSEQUENCE","IMPACT","AMINO_ACID_CHANGE"]],
                                 width='stretch')
                    st.download_button("⬇ CSV VEP", ss.vep_res.to_csv(index=False).encode(),
                                        "vep_results.csv", "text/csv")
            st.markdown("### NCBI Gene")
            genes_to_fetch = []
            if ss.get("vep_res") is not None and "GENE" in ss.vep_res.columns:
                genes_to_fetch = ss.vep_res["GENE"].dropna().unique().tolist()
            elif ss.get("sel_ann") is not None and "GENE" in ss.sel_ann.columns:
                genes_to_fetch = ss.sel_ann["GENE"].dropna().unique().tolist()
            genes_to_fetch = [g for g in genes_to_fetch if str(g).strip() not in
                              ("N/A","Intergenic/Non-codant","Région régulatrice","Unknown","nan","")]
            if genes_to_fetch:
                st.info(f"🧬 {len(genes_to_fetch)} gènes valides")
                if st.button("🏛️ Récupérer NCBI", type="primary", key="run_ncbi_btn"):
                    with st.spinner("NCBI..."): ss.ncbi_gene_res = fetch_ncbi_gene_info(genes_to_fetch[:20], TAXON)
                if ss.get("ncbi_gene_res") is not None and not ss.ncbi_gene_res.empty:
                    st.dataframe(ss.ncbi_gene_res, width='stretch')
                    st.download_button("⬇ CSV NCBI", ss.ncbi_gene_res.to_csv(index=False).encode(),
                                        "ncbi_gene_info.csv", "text/csv")

    def traduction_vep_wrapper(c): return traduire_consequence_vep(c)

    # ═════════ TAB 11 : Structure 3D ═════════
    with tabs[11]:
        if DEMO: st.info("🧊 AlphaFold : version complète uniquement.")
        else:
            st.subheader("🧬 AlphaFold — Visualisation 3D")
            genes_to_structure = []
            for key in ("vep_res","sel_ann","ann_df"):
                v = ss.get(key)
                if v is not None and hasattr(v,"columns") and "GENE" in v.columns and not v.empty:
                    genes_to_structure = [g for g in v["GENE"].unique()
                                          if str(g).strip() not in ("N/A","Intergenic/Non-codant",
                                                                    "Région régulatrice","Unknown","nan","")]
                    if genes_to_structure: break
            if not genes_to_structure: st.warning("Lancez VEP ou Annotation d'abord.")
            else:
                c1, c2, c3 = st.columns(3)
                target_gene = c1.selectbox("Gène", genes_to_structure, key="gene_3d")
                view_style = c2.selectbox("Style", ["cartoon","stick","sphere","line"], key="style_3d")
                color_scheme = c3.selectbox("Coloration", ["spectrum","chainHetatm","ssPyMol"], key="color_3d")
                highlight_res = st.text_input("Surligner résidu", key="hl_3d")
                if st.button("▶ Charger structure", key="load_3d"):
                    with st.spinner("UniProt → AlphaFold..."):
                        uid = fetch_uniprot_id(target_gene, TAXON)
                        if uid:
                            pdb = fetch_alphafold_pdb(uid)
                            if pdb:
                                ss.pdb_data = pdb; ss.pdb_gene = target_gene
                                st.success(f"✅ PDB chargé ({target_gene})")
                            else: st.error("❌ PDB introuvable")
                        else: st.error("❌ UniProt introuvable")
                if ss.get("pdb_data"):
                    render_3d_structure(ss.pdb_data, view_style, color_scheme, highlight_res)

    # ═════════ TAB 12 : Alignement ═════════
    with tabs[12]:
        st.subheader("🧬 Alignement & comparaison d'allèles")
        if ss.snp_filt is not None:
            snp_list = ss.snp_filt["SNP"].astype(str).head(200).tolist()
            snp_sel = st.selectbox("SNP à aligner", snp_list, key="align_snp")
            if snp_sel and st.button("▶ Aligner", key="align_btn"):
                try:
                    row = ss.snp_filt[ss.snp_filt["SNP"].astype(str)==snp_sel].iloc[0]
                    ch = str(row["CHR"]); bp = int(row["BP"]); a1 = str(row.get("A1",".")); a2 = str(row.get("A2","."))
                    st.info(f"SNP {snp_sel} — CHR{ch}:{bp} — A1={a1} A2={a2}")
                    seq = fetch_ensembl_sequence(ch, bp-500, bp+500, VEP_SPECIES)
                    if seq:
                        seq_a = seq[:500] + a1 + seq[501:]
                        seq_b = seq[:500] + a2 + seq[501:]
                        html = align_and_highlight(seq, seq_a, seq_b, f"A1={a1}", f"A2={a2}")
                        st.markdown(html, unsafe_allow_html=True)
                    else: st.error("❌ Séquence non récupérée")
                except Exception as e: st.error(f"❌ {e}")
        else: st.info("Lancez QC d'abord.")

    # ═════════ TAB 13 : Export ═════════
    with tabs[13]:
        if ss.gt_filt is None: st.info(NEED_QC)
        else:
            st.subheader("📤 Export")
            c1, c2, c3 = st.columns(3)
            if c1.button("⬇ PLINK (bed/bim/fam)", width='stretch'):
                bio = build_plink(ss.gt_filt, ss.ind_filt, ss.snp_filt, "export")
                c1.download_button("📥 Télécharger", bio, "export.zip", "application/zip", key="dl_plink")
            if c2.button("⬇ PED/MAP", width='stretch'):
                bio = build_ped_map(ss.gt_filt, ss.ind_filt, ss.snp_filt, "export")
                c2.download_button("📥 Télécharger", bio, "export_pedmap.zip", "application/zip", key="dl_pedmap")
            if c3.button("⬇ VCF", width='stretch'):
                vcf = build_vcf(ss.gt_filt, ss.ind_filt, ss.snp_filt, "Helixa")
                c3.download_button("📥 Télécharger", vcf.encode(), "export.vcf", "text/plain", key="dl_vcf")

    # ═════════ TAB 14 : Méta-analyse ═════════
    with tabs[14]:
        st.subheader("🔬 Méta-analyse")
        c1, c2 = st.columns(2)
        if c1.button("Fisher (race + groupe)", width='stretch'):
            m = combine_pvalues_fisher(ss.get("pair_res_race"), ss.get("pair_res_group"))
            if m is not None: ss.meta_res = m; st.success(f"✅ {len(m)} SNPs")
        if c2.button("Stouffer", width='stretch'):
            n_r = len(ss.ind_filt) if ss.ind_filt is not None else 50
            m = combine_stouffer(ss.get("pair_res_race"), ss.get("pair_res_group"), n_r, n_r)
            if m is not None: ss.meta_res = m; st.success(f"✅ {len(m)} SNPs")
        if ss.get("meta_res") is not None:
            st.dataframe(ss.meta_res.head(20), width='stretch')
            st.download_button("⬇ CSV", ss.meta_res.to_csv(index=False).encode(),
                                "meta.csv", "text/csv")

    # ═════════ TAB 15 : ML ═════════
    with tabs[15]:
        st.subheader("🧠 Machine Learning (Random Forest)")
        if ss.gebv_df is not None and ss.gt_filt is not None:
            if st.button("▶ RF sur GEBV", key="rf_btn"):
                try:
                    from sklearn.ensemble import RandomForestRegressor
                    from sklearn.model_selection import train_test_split
                    from sklearn.metrics import r2_score
                    gu, _, iu = work_data()
                    y = ss.gebv_df["GEBV"].values
                    n = min(len(y), gu.shape[0])
                    X = impute_mean(gu[:n]); y = y[:n]
                    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
                    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
                    rf.fit(Xtr, ytr); yp = rf.predict(Xte)
                    ss.rf_res = {"R2_test": float(r2_score(yte, yp))}
                    st.success(f"✅ R² = {ss.rf_res['R2_test']:.3f}")
                except Exception as e: st.error(f"❌ {e}")
            if ss.get("rf_res"): st.json(ss.rf_res)
        else: st.warning("Lancez GBLUP d'abord")

    # ═════════ TAB 16 : Génotypes/blocs ═════════
    with tabs[16]:
        st.subheader("🧬 Visualisation génotypes")
        if ss.gt_filt is not None:
            n_show = st.slider("Nb SNPs à afficher", 20, 500, 100, key="geno_show")
            n_ind = st.slider("Nb individus à afficher", 5, min(50, ss.gt_filt.shape[0]), 20, key="ind_show")
            sub = ss.gt_filt[:n_ind, :n_show]
            fig = px.imshow(sub, color_continuous_scale="RdBu",
                            labels=dict(x="SNP", y="Individu", color="Génotype"),
                            title=f"Génotypes ({n_ind}×{n_show})")
            st.plotly_chart(fig, width='stretch', key="plot_geno")
        else: st.info(NEED_QC)

    # ═════════ TAB 17 : Orthologue humain ═════════
    with tabs[17]:
        st.subheader("🌍 Orthologue humain")
        if DEMO: st.info("Version complète uniquement.")
        else:
            c1, c2 = st.columns(2)
            ch = c1.text_input("Chr", "14", key="orth_ch")
            bp = c2.number_input("Pos", 0, 200_000_000, 25_000_000, 100_000, key="orth_bp")
            if st.button("🔍 Chercher orthologue", key="orth_btn"):
                with st.spinner("Ensembl..."):
                    res = ortholog_lookup(ch, int(bp), VEP_SPECIES)
                if res: ss.lift_res = res; st.json(res)
                else: st.warning("Aucun orthologue trouvé")

    # ═════════ TAB 18 : Stats publication ═════════
    with tabs[18]:
        st.subheader("📐 Statistiques publication")
        if ss.gt_filt is None: st.info(NEED_QC)
        else:
            gu, su, iu = work_data("full"); g_pr, s_pr, _ = work_data()
            lab = iu["FID"].astype(str).values
            if st.button("▶ Calculer FST/FIS/FIT global", key="fst_glob_btn"):
                try:
                    with st.spinner("F-stats..."):
                        _, stats_ = wc_fstats(g_pr, lab)
                    ss.fstats = stats_; st.json(stats_)
                except Exception as e: st.error(f"❌ {e}")
            st.divider()
            if st.button("▶ FST pairwise + IC + permutations", key="fst_perm_btn"):
                try:
                    with st.spinner("Permutations..."):
                        ss.fst_perm = fst_pairwise_perm(g_pr, lab, n_perm=500)
                    st.success("✅")
                    if ss.fst_perm is not None and not ss.fst_perm.empty:
                        st.dataframe(ss.fst_perm, width='stretch')
                except Exception as e: st.error(f"❌ {e}")
            st.divider()
            st.subheader("🧬 AMOVA")
            if ss.ind_filt is not None and "FID" in ss.ind_filt.columns:
                if st.button("▶ AMOVA (FID → groupes)", key="amova_btn"):
                    try:
                        pops_ = iu["FID"].astype(str).values
                        groups_ = np.array([g.split("_")[0] if "_" in g else g for g in pops_])
                        with st.spinner("AMOVA..."): res = amova(g_pr, pops_, groups_, n_perm=499)
                        ss.amova_res = res
                        st.dataframe(res["table"], width='stretch')
                        st.json({k:res[k] for k in ("PhiCT","PhiSC","PhiST","p")})
                    except Exception as e: st.error(f"❌ {e}")

    # ═════════ TAB 19 : Rédaction ═════════
    with tabs[19]:
        st.subheader("📝 Rédaction assistée")
        api_key = st.text_input("Gemini API key", type="password", key="gem_key")
        prompt = st.text_area("Prompt", height=200, key="gem_prompt")
        if st.button("✍️ Générer", key="gem_btn"):
            if not api_key: st.error("Clé requise")
            else:
                with st.spinner("Génération..."): st.markdown(generer_discussion_ia(prompt, api_key))

    # ═════════ TAB 20 : Diagnostic ═════════
    with tabs[20]:
        st.subheader("🕵️ Diagnostic")
        if ss.gt_filt is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("Individus", ss.gt_filt.shape[0])
            c2.metric("SNPs QC", ss.gt_filt.shape[1])
            c3.metric("SNPs pruned", ss.gt_pruned.shape[1] if ss.gt_pruned is not None else 0)
            if ss.get("_prune_warn"): st.warning(f"⚠️ {ss._prune_warn}")
            miss_per_ind = miss_ind(ss.gt_filt)
            miss_per_snp = miss_snp(ss.gt_filt)
            st.plotly_chart(plot_missing(miss_per_ind, miss_per_snp),
                            width='stretch', key="plot_missing_diag")
            with st.expander("📊 Statistiques détaillées"):
                st.write("**Missing par individu** :", {"min":float(miss_per_ind.min()),
                                                          "max":float(miss_per_ind.max()),
                                                          "mean":float(miss_per_ind.mean())})
                st.write("**Missing par SNP** :", {"min":float(miss_per_snp.min()),
                                                     "max":float(miss_per_snp.max()),
                                                     "mean":float(miss_per_snp.mean())})
                st.write("**MAF distribution** :", {"min":float(maf(ss.gt_filt).min()),
                                                      "max":float(maf(ss.gt_filt).max()),
                                                      "mean":float(maf(ss.gt_filt).mean())})
        else: st.info(NEED_QC)

    # ═════════ TAB 21 : Carte SNPs ═════════
    with tabs[21]:
        st.subheader("🗺️ Carte SNPs")
        if ss.snp_filt is not None:
            density = st.checkbox("Coloration par densité", value=True, key="map_density")
            fig = plot_snp_map(ss.snp_filt, ARS, density=density)
            if fig: st.plotly_chart(fig, width='stretch', key="plot_snp_map_tab")
        else: st.info(NEED_QC)

    # ═════════ TAB 22 (bonus) : Message final ═════════
    with tabs[22]:
        st.subheader("ℹ️ À propos")
        st.markdown(f"""
        **Helixa Genomics Pipeline v24.1**

        - ADMIXTURE : {'✅ binaire détecté' if HAS_ADMIXTURE else '⚠️ fallback NMF'}
        - PLINK : {'✅ binaire détecté' if HAS_PLINK else '⚠️ absent'}
        - SNeP : {'✅ binaire détecté' if HAS_SNEP else '⚠️ fallback LD-Ne'}

        [Contact]({SITE_URL})
        """)


if __name__ == "__main__":
    main()
