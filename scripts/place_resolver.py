# =============================================================================
#  PLACE-NAME RESOLVER  (name -> canonical English name + P-code)
#  -----------------------------------------------------------------------------
#  Turns a place name written in English, Dari, Pashto, or any common
#  spelling/misspelling into a single canonical English name and OCHA P-code,
#  so analytical filters and vector-store metadata filters land on the right
#  province/district instead of relying on exact string or embedding similarity.
#
#  Built from two datasets already in the corpus:
#    - afg_admgz.xlsx            (EN, Dari, alt-spelling columns, P-codes; ADM1+ADM2)
#    - afg_admin_boundaries.xlsx (extra Dari/Pashto name variants)
#
#  Entry points:
#    resolve_place(name) -> best single match (exact + fuzzy + partial)
#    find_places(text)   -> scan a translated-to-English question (exact only)
# =============================================================================
import re, unicodedata, difflib
import pandas as pd

# --- EDIT THESE PATHS to point at the two files in your corpus -----------------
ADMGZ_PATH  = "afg_admgz.xlsx"
ADMBND_PATH = "afg_admin_boundaries.xlsx"

# --- normalisation: make EN / Dari / Pashto variants comparable ----------------
_AR_MAP = {"ي":"ی", "ك":"ک", "ة":"ه", "ى":"ی",
           "‌":"", "‏":"", "‎":"", "ـ":""}
_AR_DIAC = re.compile("[ً-ْٰ]")

def norm(s):
    if s is None: return ""
    s = str(s).strip()
    if not s or s.lower() == "nan": return ""
    for a, b in _AR_MAP.items(): s = s.replace(a, b)
    s = _AR_DIAC.sub("", s)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    s = s.lower()
    s = re.sub(r"[\s\-_'’.]+", "", s)
    s = re.sub(r"^(province|district|of|the)+", "", s)
    return s

# --- common English spellings OCHA renders differently -------------------------
_ALIAS = {
    "helmand":"Hilmand", "jowzjan":"Jawzjan", "kondoz":"Kunduz", "panjshir":"Panjsher",
    "daikundi":"Daykundi", "urozgan":"Uruzgan", "oruzgan":"Uruzgan", "bamiyan":"Bamyan",
    "bamian":"Bamyan", "wardak":"Maidan Wardak", "paktia":"Paktya", "saripul":"Sar-e-Pul",
    "saripol":"Sar-e-Pul", "nangahar":"Nangarhar", "herat":"Hirat",
}

def build_gazetteer():
    idx, meta = {}, {}
    def add(name, pcode, canon, level, parent):
        n = norm(name)
        if n and n not in idx:
            idx[n] = (pcode, canon, level, parent)
    xl = pd.ExcelFile(ADMGZ_PATH)
    a1, a2 = xl.parse("ADM1"), xl.parse("ADM2")
    for _, r in a1.iterrows():
        pc, en = r["ADM1_PCODE"], r["ADM1_EN"]
        meta[pc] = {"pcode": pc, "name": en, "level": "province", "parent": None}
        for c in ["ADM1_EN","ADM1_DA","ADM1ALT1_EN","ADM1ALT2_EN","ADM1ALT1_DA","ADM1ALT2_DA"]:
            add(r.get(c), pc, en, "province", None)
    for _, r in a2.iterrows():
        pc, en, par = r["ADM2_PCODE"], r["ADM2_EN"], r["ADM1_EN"]
        meta[pc] = {"pcode": pc, "name": en, "level": "district", "parent": par}
        for c in ["ADM2_EN","ADM2_DA","ADM2ALT1_EN","ADM2ALT2_EN","ADM2ALT1_DA","ADM2ALT2_DA"]:
            add(r.get(c), pc, en, "district", par)
    try:
        xb = pd.ExcelFile(ADMBND_PATH)
        for _, r in xb.parse("afg_admin1").iterrows():
            pc, en = r["adm1_pcode"], r["adm1_name"]
            for c in ["adm1_name","adm1_name1","adm1_name2","adm1_name3"]:
                add(r.get(c), pc, en, "province", None)
        for _, r in xb.parse("afg_admin2").iterrows():
            pc, en, par = r["adm2_pcode"], r["adm2_name"], r["adm1_name"]
            for c in ["adm2_name","adm2_name1","adm2_name2","adm2_name3"]:
                add(r.get(c), pc, en, "district", par)
    except Exception as e:
        print("admin_boundaries skipped:", e)
    for al, canon in _ALIAS.items():
        for pc, m in meta.items():
            if m["level"] == "province" and norm(m["name"]) == norm(canon):
                idx.setdefault(norm(al), (pc, m["name"], "province", None)); break
    return idx, meta

_IDX, _META = build_gazetteer()
_KEYS = list(_IDX.keys())

def resolve_place(name, cutoff=0.82):
    """Best single match for a place string. Returns dict or None."""
    n = norm(name)
    if not n: return None
    if n in _IDX:
        pc, en, lvl, par = _IDX[n]
        return {"pcode": pc, "name": en, "level": lvl, "parent": par, "match": "exact"}
    hit = difflib.get_close_matches(n, _KEYS, n=1, cutoff=cutoff)
    if hit:
        pc, en, lvl, par = _IDX[hit[0]]
        return {"pcode": pc, "name": en, "level": lvl, "parent": par, "match": "fuzzy"}
    if len(n) >= 4:
        cand = {}
        for k in _KEYS:
            if n in k or (k in n and len(k) >= 4):
                cand[_IDX[k][0]] = _IDX[k]
        if len(cand) == 1:
            pcode, en, lvl, par = next(iter(cand.values()))
            return {"pcode": pcode, "name": en, "level": lvl, "parent": par, "match": "partial"}
    return None

def find_places(text, max_ngram=3):
    """Scan (English) text for place names; exact match only to avoid false hits."""
    toks = re.findall(r"[\w؀-ۿ\-]+", str(text))
    found, used, i = [], set(), 0
    while i < len(toks):
        matched = False
        for size in range(min(max_ngram, len(toks) - i), 0, -1):
            span = list(range(i, i + size))
            if any(j in used for j in span): continue
            n = norm(" ".join(toks[i:i+size]))
            if len(n) >= 3 and n in _IDX:
                pc, en, lvl, par = _IDX[n]
                found.append({"pcode": pc, "name": en, "level": lvl, "parent": par,
                              "query": " ".join(toks[i:i+size])})
                used.update(span); i += size; matched = True; break
        if not matched: i += 1
    seen, out = set(), []
    for f in found:
        if f["pcode"] not in seen:
            seen.add(f["pcode"]); out.append(f)
    return out

# =============================================================================
#  HOW TO WIRE INTO analytical_answer  (sketch)
# -----------------------------------------------------------------------------
#  q_en   = to_english(question)
#  places = find_places(q_en)
#  if places:
#      p = places[0]
#      hint = (f"The place in this question is {p['name']} "
#              f"(P-code {p['pcode']}, {p['level']}). Filter by this exact name; "
#              f"if the dataframe has a P-code column, filter on '{p['pcode']}'.")
#      rules += "\n- " + hint
#      # if the frame is keyed by P-code you can also pre-filter directly:
#      # for col in ('PCODE','adm1_pcode','ADM1_PCODE'):
#      #     if col in df.columns: df = df[df[col] == p['pcode']]; break
# =============================================================================

if __name__ == "__main__":
    print("gazetteer:", len(_IDX), "name variants,", len(_META), "places")
    for t in ["Kandahar","قندهار","Herat","Helmand",
              "Maidan Wardak","Pul-e-Alam","Kandhar"]:
        r = resolve_place(t)
        print(f"  {t:14} -> " + (f"{r['name']} ({r['pcode']}, {r['match']})" if r else "no match"))
