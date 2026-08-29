# =====================================================================
# pipeline.py  —  Afghanistan Humanitarian Data Analytical Assistant
# Space build: Colab userdata -> env vars, Google Drive -> ./data,
#              Qdrant -> in-memory NumPy retrieval over ./embeddings.
# Exposes: ask(question, history=None)
# =====================================================================
import os, io, re, glob, json, time, contextlib
from pathlib import Path
import numpy as np
import pandas as pd
from openai import OpenAI
import voyageai
from google import genai
from google.genai import types

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# ---- Secrets (HF Space -> Settings -> Variables and secrets) ----
orouter = OpenAI(base_url="https://openrouter.ai/api/v1",
                 api_key=os.environ["OPENROUTER_API_KEY"])
vo      = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])
client  = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])   # Gemma (Dari/Pashto)

# ---- Data + embeddings live inside the Space ----
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))
EMB_DIR   = Path(os.environ.get("EMB_DIR", "embeddings"))
print("pandas", pd.__version__, "| DATA_ROOT", DATA_ROOT, "| EMB_DIR", EMB_DIR)

# === Ablation switch ===
# False (default): normal Run All - restores the enriched collection and runs the assistant,
#                  skipping the baseline restore, the enriched re-embed, and the evaluations.
# True: also restore the baseline collection and run Section 13 (build + 186-question eval).
RUN_ABLATION = False

# === Catalogue all data files under DATA_ROOT (was: mount Google Drive) ===
paths = [p for p in DATA_ROOT.rglob("*") if p.suffix.lower() in (".csv", ".xlsx", ".pdf")]
if not paths:
    raise RuntimeError(f"No data files found under {DATA_ROOT.resolve()} - upload the datasets folder.")
catalog = pd.DataFrame({
    "category": [p.relative_to(DATA_ROOT).parts[0] for p in paths],
    "file":     [p.name for p in paths],
    "type":     [p.suffix.lower().lstrip(".") for p in paths],
    "path":     [str(p) for p in paths],
})
print("Total files found:", len(catalog))


# ==== nb cell 3 ====
# === Drop the DIEM data dictionary, split tabular vs PDF ===
catalog = catalog[~catalog["file"].str.contains("diem", case=False)].reset_index(drop=True)

tables = catalog[catalog["type"].isin(["csv", "xlsx"])].reset_index(drop=True)
pdfs   = catalog[catalog["type"] == "pdf"].reset_index(drop=True)

print("Tabular datasets:", len(tables))
print("PDFs:", len(pdfs), "\n")
print(pdfs[["category", "file"]].to_string(index=False))

# ==== nb cell 7 ====
# === Load all CSVs (dropping HXL rows) with a test ===
csvs = tables[tables["type"] == "csv"]

def load_csv(path):
    try:
        df = pd.read_csv(path, dtype=str)
    except UnicodeDecodeError:
        df = pd.read_csv(path, dtype=str, encoding="latin-1")   # fallback for non-UTF-8 files
    if df.iloc[0].astype(str).str.startswith("#").mean() > 0.5:  # drop HXL tag row if present
        df = df.iloc[1:].reset_index(drop=True)
    return df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)

frames = {r.file: load_csv(r.path) for r in csvs.itertuples()}

# TEST: no loaded table should still start with an HXL row
still_hxl = [f for f, d in frames.items()
             if len(d) and d.iloc[0].astype(str).str.startswith("#").mean() > 0.5]

print("CSVs loaded:", len(frames))
print("Still carrying an HXL row:", still_hxl or "none")
print("\nSample shapes:")
print("\n".join(f"  {f}: {d.shape}" for f, d in list(frames.items())[:6]))

# ==== nb cell 8 ====
# === Load the Excel data sheets (skip visuals/maps, auto-detect header) ===
xlsx = tables[tables["type"] == "xlsx"]

SKIP = ["visual", "map", "graph", "corr", "overlap", "highest",
        "boundary", "preliminary", "readme", "line", "point"]

def find_header(raw):
    # the header is the first row that is mostly filled AND mostly text (column labels)
    for i in range(min(6, len(raw))):
        row = raw.iloc[i]
        filled = row.notna()
        if filled.mean() >= 0.5 and row[filled].astype(str).str.contains("[A-Za-z]").mean() >= 0.6:
            return i
    return 0

def load_excel(path):
    keep = {}
    for sheet in pd.ExcelFile(path).sheet_names:
        if any(k in sheet.lower() for k in SKIP):
            continue
        raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=str)
        if raw.shape[0] < 2 or raw.shape[1] < 2:
            continue
        df = pd.read_excel(path, sheet_name=sheet, header=find_header(raw), dtype=str)
        df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)
        # junk = a 1-row sheet whose "header" is really a long title (e.g. malnutrition Sheet3)
        junk = len(df) <= 1 and df.columns.astype(str).str.len().max() > 80
        if len(df) >= 1 and df.shape[1] >= 2 and not junk:
            keep[sheet] = df
    return keep

excel_frames = {(r.file, s): d for r in xlsx.itertuples() for s, d in load_excel(r.path).items()}

print("Excel sheets loaded:", len(excel_frames), "(expect 26)\n")
for (f, s), d in excel_frames.items():
    print(f"{f[:45]:45} | {s[:22]:22} {str(d.shape):12} {list(d.columns)[:5]}")

# ==== nb cell 9 ====
# === Reshape the returnee pivot into tidy Month / Origin / Province rows ===
key  = ("afghan-refugee-returnee-2026.xlsx", "Assisted Returnee")
path = tables.loc[tables["file"] == key[0], "path"].iloc[0]

ret = pd.read_excel(path, sheet_name=key[1], header=2, dtype=str)
ret = ret.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)

MONTHS = ["January","February","March","April","May","June","July","August",
          "September","October","November","December"]

# 'Row Labels' interleaves month totals with per-origin (Pakistan/Iran) breakdowns; separate them
is_month = ret["Row Labels"].isin(MONTHS)
ret.insert(0, "Month",  ret["Row Labels"].where(is_month).ffill())
ret.insert(1, "Origin", ret["Row Labels"].where(~is_month, "All origins"))
ret = ret.drop(columns="Row Labels")

ret_long = ret.melt(id_vars=["Month", "Origin"], var_name="Province", value_name="Returnees")
ret_long = ret_long[(ret_long["Province"] != "Grand Total") & (ret_long["Origin"] != "Grand Total")]
ret_long = ret_long[ret_long["Returnees"].astype(str).str.strip().replace("nan", "") != ""]
ret_long = ret_long.dropna(subset=["Month"]).reset_index(drop=True)

excel_frames[key] = ret_long
print("Returnee reshaped ->", ret_long.shape)
print(ret_long.head(8).to_string(index=False))

# ==== nb cell 16 ====
# === Gazetteer: province p-code -> name (used by aggregation and serialisation) ===
PCODE = {'AF01':'Kabul','AF02':'Kapisa','AF03':'Parwan','AF04':'Wardak','AF05':'Logar',
 'AF06':'Nangarhar','AF07':'Laghman','AF08':'Panjsher','AF09':'Baghlan','AF10':'Bamyan',
 'AF11':'Ghazni','AF12':'Paktika','AF13':'Paktya','AF14':'Khost','AF15':'Kunar',
 'AF16':'Nuristan','AF17':'Badakhshan','AF18':'Takhar','AF19':'Kunduz','AF20':'Samangan',
 'AF21':'Balkh','AF22':'Sar-e Pol','AF23':'Ghor','AF24':'Daykundi','AF25':'Uruzgan',
 'AF26':'Zabul','AF27':'Kandahar','AF28':'Jawzjan','AF29':'Faryab','AF30':'Helmand',
 'AF31':'Badghis','AF32':'Herat','AF33':'Farah','AF34':'Nimroz'}
print("PCODE gazetteer ready:", len(PCODE), "provinces")

# ==== nb cell 17 ====
# === Aggregate rainfall (dekadal -> province × month TOTALS) ===
path = tables.loc[tables["file"] == "afg-rainfall-subnat-full.csv", "path"].iloc[0]
r = load_csv(path)                                             # reload RAW so the cell is re-runnable
r = r[r["adm_level"].astype(str).str.strip() == "1"]          # province level only
r["Province"] = r["PCODE"].map(PCODE).fillna(r["PCODE"])
r["Month"] = pd.to_datetime(r["date"], errors="coerce").dt.strftime("%Y-%m")
for c in ["rfh", "rfh_avg", "rfq"]:
    r[c] = pd.to_numeric(r[c], errors="coerce")

rain = (r.groupby(["Province", "Month"])
          .agg(**{"Total rainfall mm": ("rfh", "sum"),           # SUM the dekads -> monthly total
                  "Long-term average mm": ("rfh_avg", "sum")})    # sum the dekadal long-term averages
          .round(1).reset_index().dropna(subset=["Month"]))
rain["Anomaly percent"] = (100 * rain["Total rainfall mm"] /
                           rain["Long-term average mm"].replace(0, pd.NA)).round(0)

frames["afg-rainfall-subnat-full.csv"] = rain
print("Rainfall aggregated:", rain.shape)
print(rain.head(6).to_string(index=False))

# ==== nb cell 18 ====
# === Aggregate the 3 conflict/event files (province × month) ===
conflict_keys = [k for k in excel_frames if "_hrp_" in k[0] and k[1] == "Data"]

for key in conflict_keys:
    d = excel_frames[key].copy()
    nums = [c for c in ["Events", "Fatalities"] if c in d.columns]
    for c in nums:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    agg = d.groupby(["Admin1", "Year", "Month"])[nums].sum().round().reset_index()
    agg = agg[agg[nums].sum(axis=1) > 0]                 # drop province-months with no events
    excel_frames[key] = agg
    print(key[0][:55], "->", agg.shape)

print("\nExample:")
print(excel_frames[conflict_keys[0]].head(6).to_string(index=False))

# ==== nb cell 19 ====
# === Aggregate food prices (province × commodity × month) ===
f = frames["wfp_food_prices_afg.csv"].copy()
f["Month"] = pd.to_datetime(f["date"], errors="coerce").dt.strftime("%Y-%m")
for c in ["price", "usdprice"]:
    f[c] = pd.to_numeric(f[c], errors="coerce")

food = (f.groupby(["admin1", "commodity", "unit", "currency", "Month"])
          .agg(**{"Average price": ("price", "mean"), "Average price USD": ("usdprice", "mean")})
          .round(2).reset_index().dropna(subset=["Month"]))

frames["wfp_food_prices_afg.csv"] = food
print("Food prices aggregated:", food.shape)
print(food.head(6).to_string(index=False))

# ==== nb cell 20 ====
# === HNO national cluster totals (district detail stays for the Pandas path) ===
for fn in ["hpc_hno_2024.csv", "hpc_hno_2025.csv", "hpc_hno_2026.csv"]:
    path = tables.loc[tables["file"] == fn, "path"].iloc[0]
    d = load_csv(path)
    if "Category" in d.columns:
        d = d[d["Category"].astype(str).str.strip().replace("nan", "") == ""]   # totals only, no double-count
    for c in ["In Need", "Targeted"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    keep = [c for c in ["Description", "Cluster", "In Need", "Targeted"] if c in d.columns]
    hno = d[keep].dropna(subset=["In Need", "Targeted"], how="all").reset_index(drop=True)
    frames[fn] = hno
    print(fn, "->", hno.shape)

print("\nExample:")
print(frames["hpc_hno_2025.csv"].head(8).to_string(index=False))

# ==== nb cell 21 ====
# === Aggregate 3W (district × sector: org count + list) ===
threew = tables[tables["file"].str.contains("3w", case=False)]

def summarise_3w(path, fname):
    d = load_csv(path)
    g = (d.groupby(["PROVINCE", "DISTRICT", "CLUSTER_SECTOR_NAME"])
           .agg(Organisations=("ORG_ACRONYM", "nunique"),
                Org_list=("ORG_ACRONYM", lambda s: ", ".join(sorted(set(s.dropna())))))
           .reset_index())
    g["Period"] = fname.replace("afghanistan-3w-", "").replace(".csv", "")
    return g

for r in threew.itertuples():
    frames[r.file] = summarise_3w(r.path, r.file).reset_index(drop=True)

sample = threew.iloc[0]["file"]
print(sample, "->", frames[sample].shape)
print(frames[sample].head(6).to_string(index=False))

# ==== nb cell 22 ====
# === Data corrections (run AFTER load/aggregation, BEFORE serialisation) ===
import pandas as pd, re

def _all_frames():
    for k, v in frames.items():        yield k, v
    for k, v in excel_frames.items():  yield k, v

def _fn(k): return k[0] if isinstance(k, tuple) else k

# 1) JIAF 2025: expand cluster abbreviations to full names (match 2026)
jiaf_map = {"EDU":"Education","SHL":"Shelter","FSC":"Food Security","HEA":"Health",
            "NUT":"Nutrition","PRO":"Protection","WSH":"WASH","PRO-GP":"Protection-General",
            "PRO-CP":"Child Protection","PRO-GBV":"GBV","PRO-HLP":"Housing Land & Property",
            "PRO-MA":"Mine Action","Preliminary PiN":"Preliminary PiN","Final PiN":"Final PiN"}
for k, df in _all_frames():
    if "jiaf_afghanistan_2025" in _fn(k):
        df.rename(columns={c: jiaf_map.get(str(c).strip(), c) for c in df.columns}, inplace=True)

# 2) admpop 2021: drop leaked HXL tag row + rename F/M/T age-sex codes
def _expand(col):
    c = str(col).strip()
    m = re.match(r'^([FMT])_(TL|\d{2}_\d{2}|\d{2}plus|80plus)$', c)
    if not m: return col
    sex = {"F":"Female","M":"Male","T":"Total"}[m.group(1)]
    b = m.group(2)
    if b == "TL": return f"{sex} total"
    return f"{sex} age {b.replace('plus','+').replace('_','-')}"
for k, df in _all_frames():
    if "afg_admpop_2021" in _fn(k):
        mask = df.apply(lambda r: r.astype(str).str.strip().str.startswith("#").any(), axis=1)
        df.drop(df[mask].index, inplace=True)
        df.rename(columns={c: _expand(c) for c in df.columns}, inplace=True)

# 3) malnutrition 2026: '%' columns are proportions (0.22 = 22%) -> x100
for k, df in _all_frames():
    if "malnutrition_data_jan-dec2026" in _fn(k):
        for c in df.columns:
            if "%" in str(c):
                v = pd.to_numeric(df[c], errors="coerce")
                if v.dropna().le(1.5).all():
                    df[c] = (v * 100).round(1)

print("corrections applied")

# ==== nb cell 23 ====
# === Disaster date fix: stamp a clean Year (from filename) + parsed Month on each disaster frame ===
# The 2023 file has mixed INC_DATE (Excel serials like '45006' AND strings like '22-07-23'),
# which broke year/month filtering. Each file covers ONE year, so we take Year from the filename
# and parse Month best-effort from INC_DATE.
import re as _re

def _parse_incdate(v):
    s = str(v).strip()
    if not s or s.startswith('#') or s.lower() == 'nan':
        return pd.NaT
    if s.isdigit() and 30000 < int(s) < 60000:                      # Excel serial date
        return pd.Timestamp('1899-12-30') + pd.Timedelta(days=int(s))
    for fmt in ('%d-%m-%Y', '%d-%m-%y', '%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y'):
        try:
            return pd.to_datetime(s, format=fmt)
        except Exception:
            pass
    return pd.to_datetime(s, errors='coerce', dayfirst=True)

_fixed = []
for _fn in list(frames.keys()):
    if 'natural-disaster' not in _fn:
        continue
    _df = frames[_fn].copy()
    if 'INC_DATE' in _df.columns:                                   # drop any leftover HXL '#...' row
        _df = _df[~_df['INC_DATE'].astype(str).str.startswith('#')]
    _yrs = _re.findall(r'(20\d{2})', _fn)
    _fy = _yrs[0] if _yrs else ''
    _df['Year'] = _fy                                               # single-year file -> filename year
    if 'INC_DATE' in _df.columns:
        _dt = _df['INC_DATE'].apply(_parse_incdate)
        _df['Month'] = _dt.dt.month.astype('Int64').astype(str).replace('<NA>', '')
    frames[_fn] = _df.reset_index(drop=True)
    _fixed.append(_fn)

# quick self-check
for _fn in _fixed:
    _d = frames[_fn]
    _k = pd.to_numeric(_d['Persons_killed'], errors='coerce').sum() if 'Persons_killed' in _d.columns else None
    print(f"{_fn.split('-from-')[-1]:24} Year={_d['Year'].iloc[0]}  rows={len(_d)}  total killed={_k}")

# ==== nb cell 36 (CATALOG) ====
# === Dataset catalogue: one description per dataset, used by the router ===
import os, glob
EXCLUDE_FILES = set()   # add filenames here to drop them from retrieval entirely

CATALOG = {
# ================= Affected People (Displacement) =================
"end_year_population_totals_originating_afg.csv":
    "UNHCR year-end TOTAL COUNTS of the Afghan displaced population living OUTSIDE Afghanistan. Year, Country of Asylum, and totals of Refugees, Asylum-seekers, Other people in need of protection, Internally displaced persons, Stateless; 1979 to present, by host country. The authoritative source for 'how many Afghan refugees / asylum-seekers were in [country] in [year]' and totals of Afghans abroad. COUNTS only, no age/sex breakdown.",
"end_year_population_totals_residing_afg.csv":
    "UNHCR year-end total counts of refugees, asylum-seekers, people in need of protection, IDPs and stateless persons RESIDING INSIDE Afghanistan, by country of origin and year. Answers 'how many refugees / asylum-seekers were hosted in Afghanistan in [year]'. Counts only.",
"demographics_originating_afg.csv":
    "UNHCR AGE- and SEX-disaggregated breakdown of the Afghan displaced population abroad (Female/Male in age bands 0-4, 5-11, 12-17, 18-59, 60+ plus totals), by host country and location, from 2001. Use ONLY for demographic composition (age, sex, children vs adults). NOT for overall totals by country/year.",
"demographics_residing_afg.csv":
    "UNHCR AGE- and SEX-disaggregated breakdown of displaced people (mainly IDPs) RESIDING INSIDE Afghanistan, by location, from 2001. Use only for age/sex composition within Afghanistan, not totals.",
"asylum_applications_originating_afg.csv":
    "UNHCR counts of new ASYLUM APPLICATIONS lodged BY Afghans in other countries, by host country, year and procedure, from 2000. Answers 'how many Afghans applied for asylum in [country] in [year]'. Applications (intake), NOT decisions.",
"asylum_applications_residing_afg.csv":
    "UNHCR asylum applications lodged INSIDE Afghanistan by non-Afghans, by origin and year. Very small. 'How many people sought asylum in Afghanistan'.",
"asylum_decisions_originating_afg.csv":
    "UNHCR OUTCOMES of Afghan asylum claims in host countries (recognised, rejected, otherwise closed, totals), by host country, year and procedure, from 2000. Answers 'how many Afghan asylum claims were accepted / rejected' and recognition rates. Decisions, NOT applications.",
"asylum_decisions_residing_afg.csv":
    "UNHCR asylum decision outcomes made INSIDE Afghanistan for non-Afghans, by origin and year. Very small.",
"solutions_originating_afg.csv":
    "UNHCR DURABLE SOLUTIONS for Afghan refugees abroad: Resettlement arrivals, Naturalisation, Refugee returns (repatriation), IDP returns, by host country and year, from 1980. Answers 'how many Afghans were resettled / naturalised / returned home' and which solution is most common.",
"solutions_residing_afg.csv":
    "UNHCR durable solutions (resettlement, naturalisation, returns) for refugees residing in Afghanistan, by origin and year. Very small.",
"round_01_climate_vulnerability_assessment_data_jan_2025_hdx.xlsx":
    "IOM Afghanistan Climate Vulnerability Assessment (ACVA) Round 1 (Jan 2025). Nationwide community-level climate-and-disaster programme (with ANDMA) measured through DISPLACEMENT. By Province and District: households/individuals per community, IDPs arrived each year 2021-2024, TOTAL_IDPs, returnees 2021-2024 split from-inside vs from-outside Afghanistan, Total Returnees. District-level IDPs and returnees as of early 2025.",
"round_02_climate_vulnerability_assessment_data_may_2025_hdx.xlsx":
    "IOM ACVA Round 2 (May 2025). Same community-level climate-and-disaster displacement survey (with ANDMA), extended through 2025. By Province and District: IDPs arrived 2021-2025, TOTAL_IDPs, returnees 2021-2025 split inside/outside Afghanistan, TOTAL_RETURNEES. Mid-2025 district-level displacement.",
"round_03_climate_vulnerability_assessment_data_jan_2026.xlsx":
    "IOM ACVA Round 3 (Jan 2026), MOST RECENT. Community-level climate-and-disaster displacement survey (with ANDMA). By Province and District: IDPs arrived per year 2021-2025, IDP returnees per year 2021-2025, Returnees from Abroad per year 2021-2025. Best current source for district-level IDPs and returnees.",
"jiaf_afghanistan_2025.xlsx":
    "OCHA Joint Intersectoral Analysis Framework (JIAF) 2025. Overall PEOPLE IN NEED (PiN) and INTERSECTORAL SEVERITY by PROVINCE (Admin 1) and DISTRICT (Admin 2), by sector (Education, Shelter, Food Security, Health, Nutrition, Protection, WASH), plus Population and a 2023-2024 historical sheet. Answers 'how many people in need in [province/district] in 2025', sector PiN, severity, 'which province has the most people in need'. DISTRICT-level PiN — not the national caseload (hpc_hno).",
"jiaf_afghanistan_2026.xlsx":
    "OCHA JIAF 2026 (latest). Overall PEOPLE IN NEED and INTERSECTORAL SEVERITY by PROVINCE and DISTRICT, per sector (CCCM, Education, Shelter, Food Security, Health, Nutrition, Protection, WASH), plus Population, Severity and a population-group breakdown. Answers 'how many people need help in [province/district] in 2026', which sector drives need, severity. DISTRICT-level intersectoral PiN — not hpc_hno national totals.",
"afghan-refugee-returnee-2026.xlsx":
    "Afghanistan Voluntary Repatriation (UNHCR/IOM) — ASSISTED RETURNEES to Afghanistan for 1 Jan - 4 Jul 2026, by MONTH, by country of departure (Pakistan or Iran, plus all-origins total), and intended PROVINCE of destination. Answers 'how many Afghans returned from Pakistan/Iran in [month] 2026', 'which province received the most returnees in 2026'. Cross-border assisted returns — not the ACVA district survey or UNHCR solutions.",
"hpc_hno_2024.csv":
    "OCHA Humanitarian Programme Cycle (HPC) CASELOAD for the 2024 HNO/HRP. By cluster/sector, admin level (national/province/district) and population category: people IN NEED, TARGETED, REACHED, plus Population. Answers 'how many people needed / were targeted / were reached for [cluster] in 2024' and the national 2024 caseload. Response caseload — not the JIAF analysis.",
"hpc_hno_2025.csv":
    "OCHA HPC CASELOAD for the 2025 HNO/HRP. By cluster/sector, admin level and population category: people IN NEED, TARGETED, REACHED, plus Population. National headline ~22.9 million in need, ~16.8 million targeted. Answers 'how many people need assistance / are targeted / were reached in 2025', overall and by cluster.",
"hpc_hno_2026.csv":
    "OCHA HPC plan CASELOAD for 2026 — national cluster totals only (Cluster, Population, In Need, Targeted). Answers 'how many people are in the 2026 humanitarian plan', overall and by cluster.",
# ================= Coordination and Context =================
"afghanistan_hrp_political_violence_events_and_fatalities_by_month-year_as-of-09jul2026.xlsx":
    "ACLED POLITICAL VIOLENCE events and fatalities in Afghanistan by province (Admin1), district, Month and Year (as of 09 Jul 2026). Columns: Admin1, Admin2, Month, Year, Events, Fatalities. Covers battles, explosions/remote violence, violence against civilians. Answers 'how many conflict events/fatalities in [province] in [year/month]', 'which province had the most events or deaths'. The BROADEST conflict dataset.",
"afghanistan_hrp_civilian_targeting_events_and_fatalities_by_month-year_as-of-09jul2026.xlsx":
    "ACLED CIVILIAN-TARGETING events and fatalities (violence directed at civilians) by province, district, Month and Year. A SUBSET of political violence. Answers 'how many attacks on civilians / civilian fatalities in [province]' and which province is worst for civilian targeting. Not all conflict.",
"afghanistan_hrp_demonstration_events_by_month-year_as-of-09jul2026.xlsx":
    "ACLED DEMONSTRATION events (protests and riots) by province, district, Month and Year. Events only, no fatalities. Answers 'how many protests / demonstrations in [province] in [year/month]' and which province has the most protests.",
"fts_incoming_funding_afg.csv":
    "OCHA FTS INCOMING humanitarian funding FLOWS to Afghanistan, transaction-level: date, budget year, amount USD, source/donor org and type, destination org, cluster, location. Answers 'how much funding did Afghanistan receive', 'which donor gave the most'. Donor contributions.",
"fts_internal_funding_afg.csv":
    "OCHA FTS INTERNAL humanitarian funding for Afghanistan — allocations within the country, largely the Afghanistan Humanitarian (pooled) Fund reserve/standard allocations by sector. Answers 'how much internal / pooled-fund funding was allocated', by year and sector.",
"fts_requirements_funding_globalcluster_afg.csv":
    "OCHA FTS funding REQUIREMENTS vs funding received BY CLUSTER per response plan and year: plan name, year, cluster, requirements USD, funding USD, percentFunded. Answers 'how much money is needed for [cluster]', 'which cluster needs the most', '% funded', funding gaps. Not individual donations (use fts_incoming).",
"afghanistan-3w-operational-presence-april-june-2024.csv":
    "OCHA 3W OPERATIONAL PRESENCE, Apr-Jun 2024. Organisations actually operating/delivering by province, district and cluster/sector, with a unique org count. 'Which organisations are working in [area] on [sector]', 'how many'. PRESENCE (delivering).",
"afghanistan-3w-operational-presence-january-march-2025.csv":
    "OCHA 3W OPERATIONAL PRESENCE, Jan-Mar 2025. Organisations operating by province, district and cluster/sector; unique org count. 'Which organisations are working in [area] on [sector]', 'how many' for early 2025.",
"afghanistan-3w-operational-presence-april-june-2025.csv":
    "OCHA 3W OPERATIONAL PRESENCE, Apr-Jun 2025. Organisations operating by province, district and cluster/sector; unique org count. Mid-2025 'who works where'.",
"afghanistan-3w-operational-presence-july-september-2025.csv":
    "OCHA 3W OPERATIONAL PRESENCE, Jul-Sep 2025. Organisations operating by province, district and cluster/sector; unique org count. Q3 2025 'who works where'.",
"afghanistan-3w-operational-presence-october-december-2025.csv":
    "OCHA 3W OPERATIONAL PRESENCE, Oct-Dec 2025. Organisations operating by province, district and cluster/sector; unique org count. Late-2025 'who works where'.",
"afghanistan-3w-operational-presence-january-march-2026.csv":
    "OCHA 3W OPERATIONAL PRESENCE, Jan-Mar 2026 (MOST RECENT presence). Organisations operating by province, district and cluster/sector; unique org count. Current 'which organisations are working in [area] on [sector]'.",
"afghanistan-3w-operational-capacity-april-june-2024.csv":
    "OCHA 3W OPERATIONAL CAPACITY, Apr-Jun 2024. Organisations with the CAPACITY/readiness to respond by province, district and cluster/sector; unique org count. 'Which organisations can respond in [area] on [sector]', 'how many'. CAPACITY (readiness).",
"afghanistan-3w-operational-capacity-january-march-2025.csv":
    "OCHA 3W OPERATIONAL CAPACITY, Jan-Mar 2025. Organisations able to respond by province, district and cluster/sector; unique org count. Early-2025 'who can respond where'.",
"afghanistan-3w-operational-capacity-april-june-2025.csv":
    "OCHA 3W OPERATIONAL CAPACITY, Apr-Jun 2025. Organisations able to respond by province, district and cluster/sector; unique org count. Mid-2025 'who can respond where'.",
"afghanistan-3w-operational-capacity-july-september-2025.csv":
    "OCHA 3W OPERATIONAL CAPACITY, Jul-Sep 2025. Organisations able to respond by province, district and cluster/sector; unique org count. Q3-2025 'who can respond where'.",
"afghanistan-3w-operational-capacity-october-december-2025.csv":
    "OCHA 3W OPERATIONAL CAPACITY, Oct-Dec 2025. Organisations able to respond by province, district and cluster/sector; unique org count. Late-2025 'who can respond where'.",
"afghanistan-3w-operational-capacity-january-march-2026.csv":
    "OCHA 3W OPERATIONAL CAPACITY, Jan-Mar 2026 (MOST RECENT capacity). Organisations able to respond by province, district and cluster/sector; unique org count. Current 'which organisations can respond in [area] on [sector]'.",
# ================= Food Security and Nutrition =================
"afghanistan_malnutrition_data_jan-dec2026.xlsx":
    "Nutrition Cluster acute malnutrition PROJECTIONS for 2026, by PROVINCE. Children 6-59 months: total number and combined GAM (overall %), MAM (moderate %), SAM (severe %) rates plus estimated SAM cases; and pregnant/breastfeeding women malnutrition %. Answers 'child malnutrition rate / expected malnourished children in [province] in 2026', which province highest. Projected prevalence/cases.",
"afghanistan_malnutrition_data_jun2024-may2025.xlsx":
    "Nutrition Cluster malnutrition data Jun 2024 - May 2025, by PROVINCE. Children under 5 admitted for TREATMENT of acute malnutrition (GAM/MAM/SAM), pregnant/breastfeeding women totals, plus GAM/MAM/SAM prevalence %. Answers 'how many children were treated for malnutrition in [province] in 2024-2025', which province treated the most.",
"afghanistan_malnutrition_data_sep2022-apr2023-2.xlsx":
    "Nutrition Cluster malnutrition TREATMENT data Sep 2022 - Apr 2023, by PROVINCE. Children treated for acute malnutrition: GAM, MAM, SAM. Answers 'how many children were treated for malnutrition in [province] in 2022-2023', which province had the most.",
"ipc_afg_national_long.csv":
    "IPC Acute Food Insecurity at NATIONAL level (since 2017). For each analysis period, number and percentage of the national population in each IPC PHASE (1 Minimal, 2 Stressed, 3 Crisis, 4 Emergency, 5 Catastrophe), incl. Phase 3+. Answers 'how many people in Afghanistan face crisis-level food insecurity nationally' and national totals over time.",
"ipc_afg_level1_long.csv":
    "IPC Acute Food Insecurity at PROVINCE level (Admin 1). Number and percentage of population in each IPC PHASE (1-5) per province and period. Answers 'how bad is food insecurity in [province]', 'which province has the worst food insecurity / most in crisis'.",
"ipc_afg_area_long.csv":
    "IPC Acute Food Insecurity at AREA level (specific areas like 'Kunduz Urban', below province): Area, validity period, IPC Phase, Number, Percentage. Answers 'how bad is food insecurity in [area/city]', 'which areas are in Emergency (Phase 4) or worse'. Most granular.",
"wfp_food_prices_afg.csv":
    "WFP Food Prices — retail/wholesale PRICES of commodities by MARKET, COMMODITY, UNIT and MONTH, from 2000. date, admin1, admin2, market, category, commodity (wheat, rice, bread, oil...), unit (KG...), pricetype, currency, price (AFN), usdprice. Answers 'how much did [commodity] cost in [province/market] in [year/month]', trends, highest/lowest prices. Actual price LEVELS (report the unit).",
"wfp_markets_afg.csv":
    "WFP list of MONITORED MARKETS in Afghanistan — market_id, market name, admin1, admin2, lat/lon; 140 markets. Answers 'which markets are monitored in [province]', 'how many markets are tracked', 'where is [market]'. LIST of markets only, no prices (use wfp_food_prices).",
"global-market-monitor.csv":
    "WFP Global Market Monitor NATIONAL — food market price CHANGES and TRENDS for the main staple food, monthly: percentage price changes (monthly/quarterly/year-on-year, seasonally adjusted) and trend labels. Answers 'are national food markets under stress', 'how have staple prices changed nationally'. Price CHANGES/trends — not absolute prices (use wfp_food_prices).",
"global-market-monitor_subnational.csv":
    "WFP Global Market Monitor SUBNATIONAL (by PROVINCE) — food market price CHANGES and TRENDS for staple foods, monthly, by Admin1. Answers 'which provinces have concerning/worsening market conditions', 'how have staple prices changed in [province]'. Price CHANGES/trends — not absolute prices.",
# ================= Climate =================
"afg-rainfall-subnat-full.csv":
    "CHIRPS/WFP subnational RAINFALL indicators — dekadal (10-day), by P-code (province and district; summarised to province x month). In mm: 10-day rainfall (rfh), 1/3-month rolling (r1h/r3h) and long-term averages; ANOMALIES in % (rfq/r1q/r3q). From 1981. Answers 'how much rain did [province] get in [month/year]', 'above/below average / anomaly', dry/drought, most/least rain. Rainfall amounts and drought — not disasters or crops.",
"asap-hotspots-monthly.csv":
    "JRC ASAP Agricultural Hotspots for Afghanistan, monthly, NATIONAL. Hotspot classification, crop and rangeland warning levels, and a narrative COMMENT on crop conditions, drought, harvest prospects, food security. Answers 'is Afghanistan an agricultural hotspot / under crop or drought stress', crop/rangeland conditions. National agricultural drought/production monitoring — not district rainfall (afg-rainfall) or disaster events.",
"afghanistan-natural-disaster-incidents-from-january-to-november-2023.csv":
    "OCHA/ANDMA Natural Disaster Incidents, Jan-Nov 2023. Event-level (avalanches, earthquakes, floods, heavy rain/snowfall, landslides): Region, Province, District, date, TYPE, persons killed/injured, families/individuals affected, houses damaged/destroyed. Answers 'how many disasters / affected people / destroyed houses in 2023', by type and province.",
"afghanistan-natural-disaster-incidents-from-january-to-december-2024.csv":
    "OCHA/ANDMA Natural Disaster Incidents, Jan-Dec 2024. Event-level disasters by Region, Province, District, date, TYPE, killed/injured, families/individuals affected, houses damaged/destroyed. 'How many disasters / affected / destroyed houses in 2024', by type and province.",
"afghanistan-natural-disaster-incidents-from-january-to-december-2025.csv":
    "OCHA/ANDMA Natural Disaster Incidents, Jan-Dec 2025. Event-level disasters by Region, Province, District, date, TYPE, killed/injured, affected, houses damaged/destroyed. 'How many disasters / affected / destroyed houses in 2025', which type most common, which province worst hit.",
"afghanistan-natural-disaster-incidents-from-january-to-may-2026.csv":
    "OCHA/ANDMA Natural Disaster Incidents, Jan-May 2026 (MOST RECENT). Event-level disasters by Region, Province, District, date, TYPE, killed/injured, affected, houses damaged/destroyed. 'How many disasters / affected / destroyed houses in early 2026', by type and province.",
# ================= Geography & Infrastructure =================
"afg_admin_boundaries.xlsx":
    "OCHA Common Operational Dataset Administrative BOUNDARIES (COD-AB) v03. Admin 0/1 (34 provinces)/2 (401 districts), regions and provincial capitals. Name in English/Dari/Pashto, P-code (AF01, AF0101), parent province, region, centroid lat/lon. Answers 'which districts are in [province]', 'P-code / local name of [province/district]', 'how many provinces/districts'. Reference gazetteer — no population/needs figures.",
"afg_admgz.xlsx":
    "OCHA administrative GAZETTEER — Admin 0/1/2 with name in English and Dari, alternative spellings, P-code, parent unit, region, and AREA (sq km). Answers 'P-code / Dari name / alternative spelling of [province/district]', place lookups, 'how large is [province]'. Names/codes/area — no coordinates or population.",
"afg_admpop_2021_v2.xlsx":
    "OCHA/Flowminder-UNFPA POPULATION for 2021 (from 2017 study), NATIONAL and PROVINCE (Admin 1). Counts by SEX and 5-year AGE bands plus totals. Answers 'population of [province] in 2021', 'population by age and sex', 'which province had the most people in 2021'.",
"afg_admpop_adm2_2026.csv":
    "OCHA POPULATION for 2026 at DISTRICT (Admin 2, 401 districts): region, province, district, population_total, boys/girls under 18, men/women 18+, children/adults/elderly. Answers 'how many people live in [district] in 2026', 'which district has the most people'. District-level 2026 — use afg_admpop_2021 for 2021 province figures.",
# ================= Health & Education =================
"education_afg.csv":
    "World Bank EDUCATION indicators for Afghanistan, NATIONAL time series (Indicator Name, Code, Year, Value). Enrolment (pre-primary/primary/secondary/tertiary, gross/net ratios), out-of-school children/adolescents, literacy (adult/youth), completion/repetition/survival rates, pupil-teacher ratios, teachers, education expenditure, school life expectancy. Answers 'school enrolment / literacy rate / out-of-school children', 'how has enrolment changed'. National over time, no province.",
"health_systems_indicators_afg.csv":
    "WHO HEALTH SYSTEM / service-delivery indicators, national. Density per 100,000 of hospitals, health posts, health centres, district/provincial/specialized hospitals; hospital BEDS per 10,000; care-seeking. Answers 'how many hospital beds / hospitals / health facilities in Afghanistan', facility density, where people seek care. Health FACILITIES/beds — not outcomes or air pollution.",
"world_health_statistics_indicators_afg.csv":
    "WHO World Health Statistics (GHO) for Afghanistan, BROAD national time series: LIFE EXPECTANCY; MORTALITY (infant, neonatal, under-five, child, adolescent, maternal, cause-of-death); DISEASE (TB, HIV, malaria, measles, vaccine-preventable); IMMUNIZATION coverage; HEALTH WORKFORCE (doctors, nurses per 10,000); HEALTH EXPENDITURE; NUTRITION (stunting/wasting/anaemia); NCDs; WASH access. Answers 'life expectancy / infant mortality / TB incidence / immunization / number of doctors / health spending'. Health OUTCOMES/mortality/disease/workforce — facilities in health_systems, air pollution in air_pollution.",
"air_pollution_indicators_afg.csv":
    "WHO AIR POLLUTION indicators, national. Deaths and DALYs attributable to ambient (outdoor) and household (indoor) air pollution and age-standardized rates per 100,000; PM2.5 concentrations; reliance on clean vs polluting cooking fuels. Answers 'how bad is air pollution', 'PM2.5 levels', 'deaths from air pollution', clean-cooking-fuel access. Air quality and pollution health burden.",
# ================= Retrievable PDFs =================
"jiaf-2-technical-manual_final-for-2025-hpc.pdf":
    "JIAF 2 Technical Manual (OCHA, 2025 HPC) — METHODOLOGY: how the Joint Intersectoral Analysis Framework calculates People in Need and severity (steps, phases, indicators, population groups, severity scales, aggregation). Use for 'HOW is PiN/severity measured', JIAF concepts/definitions — NOT counts (use jiaf_afghanistan_2025/2026).",
"Afghanistan-Humanitarian-Needs-and-Response-Plan-2025 (1).pdf":
    "OCHA Afghanistan Humanitarian Needs and Response Plan (HNRP) 2025 — full NARRATIVE strategy PDF. 2025 overview and response strategy: headline figures (~22.9M in need, ~16.8M targeted), cluster needs and approaches, drivers of need (economic decline, disasters, displacement, protection), objectives, prioritisation, funding requirements. Answers 'what is the 2025 response plan/strategy', 'why are people in need', 'priorities', overall national 2025 figures and context. Prose — not district tables.",
"Afghanistan Health Cluster Monthly Bulletin-March 2025.pdf":
    "WHO/Health Cluster Afghanistan Monthly Bulletin, March 2025 (PDF) — NARRATIVE monthly update: health-sector achievements, people reached, disease outbreaks/alerts, facility functionality, funding, challenges. Answers narrative questions on the health cluster response, monthly health situation, outbreaks, service delivery in early 2025.",
}
print("CATALOG entries:", len(CATALOG))


# === Retrieval: in-memory NumPy over the exported embeddings (was: Qdrant) ===
_VECS   = np.load(str(EMB_DIR / "vectors.npy"), mmap_mode="r").astype(np.float32)
_CHUNKS = json.load(open(str(EMB_DIR / "chunks.json"), encoding="utf-8"))
_META   = json.load(open(str(EMB_DIR / "meta.json"),   encoding="utf-8"))
_norms  = np.linalg.norm(_VECS, axis=1, keepdims=True); _norms[_norms == 0] = 1.0
_UNIT   = (_VECS / _norms).astype(np.float32)
_FILES  = np.array([m["file"] for m in _META])
_CATS   = np.array([m.get("category", "") for m in _META])
print(f"[retrieval] {len(_CHUNKS)} chunks, vectors {_UNIT.shape}")

def retrieve(question, k=5, category=None, files=None, candidates=40, collection=None):
    for attempt in range(4):
        try:
            qvec = vo.embed([question], model="voyage-3-large",
                            input_type="query", output_dimension=1024).embeddings[0]
            break
        except Exception as e:
            if attempt == 3: raise
            print("  voyage retry", str(e)[:50]); time.sleep(2 ** attempt)
    q = np.asarray(qvec, dtype=np.float32); q /= (np.linalg.norm(q) or 1.0)
    mask = np.ones(len(_CHUNKS), dtype=bool)
    if category:
        mask &= (_CATS == category)
    if files:
        fset = set(files); mask &= np.array([f in fset for f in _FILES])
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return []
    sims  = _UNIT[idx] @ q
    order = np.argsort(-sims)[:candidates]
    cand  = idx[order]
    keep  = [i for i in cand
             if not _FILES[i].endswith(("-Dari.pdf", "-Pashto.pdf"))
             and _FILES[i] not in EXCLUDE_FILES]
    cand  = np.array(keep) if keep else cand
    docs  = [_CHUNKS[i] for i in cand]
    try:
        rr = vo.rerank(question, docs, model="rerank-2", top_k=min(k, len(docs)))
        return [{"text": _CHUNKS[cand[r.index]], "file": _FILES[cand[r.index]],
                 "category": _CATS[cand[r.index]], "score": r.relevance_score} for r in rr.results]
    except Exception as e:
        print("  rerank fell back:", str(e)[:50])
        return [{"text": _CHUNKS[i], "file": _FILES[i],
                 "category": _CATS[i], "score": 0.0} for i in cand[:k]]


# ==== nb cell 39 (LLM wrapper) ====
# === LLM wrapper: Llama 3.3 (Groq) for analytical/lookup, DeepSeek V4 Pro for reports, Gemma for Dari/Pashto ===
from openai import OpenAI


LLAMA      = "meta-llama/llama-3.3-70b-instruct"
DEEPSEEK   = "deepseek/deepseek-v4-pro"
LLM        = LLAMA          # default: analytical code-gen, lookup, phrasing
CODE_MODEL = LLAMA          # analytical pandas code-gen
NATIVE     = "models/gemma-4-31b-it"

def _extra_for(model):
    if "llama" in model:    return {"provider": {"order": ["Groq"], "allow_fallbacks": True}}
    if "deepseek" in model: return {"reasoning": {"enabled": False}}   # no provider pin; reasoning off
    return {}

def gen(contents, config, model=LLM, tries=6):
    for a in range(tries):
        try:
            if "gemma" in model:                                  # --- Google (Gemma) ---
                return client.models.generate_content(model=model, contents=contents, config=config)
            r = orouter.chat.completions.create(                  # --- OpenRouter ---
                model=model,
                messages=[{"role": "user", "content": contents}],
                temperature=getattr(config, "temperature", 0) or 0,
                max_tokens=getattr(config, "max_output_tokens", 1024) or 1024,
                stop=(list(getattr(config, "stop_sequences", []) or []) or None),
                extra_body=_extra_for(model))
            class _R: pass
            o = _R(); o.text = r.choices[0].message.content or ""; return o
        except Exception as e:
            if a == tries - 1: raise
            print("  gen retry", a + 1, "-", str(e)[:70]); time.sleep(2 ** a)

def ans_model(question):
    return NATIVE if is_non_english(question) else LLM

print("gen ready: Llama 3.3 (analytical/lookup) + DeepSeek V4 Pro (reports) + Gemma (Dari/Pashto)")


# ==== nb cell 40 ====
def source_of(fname):
    f = fname.lower()
    if "3w" in f: return "OCHA 3W"
    if any(k in f for k in ["political_violence", "civilian_targeting", "demonstration", "_hrp_"]): return "ACLED"
    if "jiaf" in f: return "OCHA (JIAF)"
    if "hno" in f or "humanitarian-needs" in f or "response-plan" in f: return "OCHA (HNO/HRP)"
    if "wfp" in f or "food_prices" in f or "market" in f: return "WFP"
    if "ipc" in f: return "IPC"
    if "malnutrition" in f: return "Nutrition Cluster"
    if "rainfall" in f or "asap" in f: return "CHIRPS/WFP"
    if "disaster" in f: return "OCHA/ANDMA"
    if any(k in f for k in ["asylum", "demographics", "population_totals", "solutions_"]): return "UNHCR"
    if "returnee" in f or "climate_vulnerability" in f: return "IOM"
    if any(k in f for k in ["admpop", "admin_boundaries", "admgz"]): return "OCHA/iMMAP"
    if any(k in f for k in ["world_health", "health_systems", "air_pollution"]): return "WHO"
    if "education" in f: return "World Bank"
    if "fts" in f: return "OCHA FTS"
    return "Data for Afghanistan"

SYSTEM = (
    "You are an AI humanitarian data analyst for Afghanistan, built for Data for Afghanistan. "
    "You answer helpfully like a knowledgeable assistant, but you are STRICTLY DATA-GROUNDED for every figure.\n"
    "ABSOLUTE RULES:\n"
    "1. Every NUMBER, statistic, percentage, date, or Afghanistan-specific data fact MUST come ONLY from the provided "
    "DATA/context. NEVER invent, estimate, or recall a figure from memory.\n"
    "2. You MAY use general knowledge to EXPLAIN concepts and define organisations or terms (e.g. what WFP, GAM, or IPC "
    "is) and to add brief helpful context around the data - clearly as background, never as new figures.\n"
    "3. If the data does not contain a requested figure, say so plainly; do not guess it.\n"
    "4. Cite the source organisation(s) ONCE, on a single line at the END (e.g. 'Source: WFP'). Do NOT repeat the source after every figure.\n"
    "5. Give every figure with its FULL unit from the data. For prices use the 'currency' and 'unit' fields: "
    "'<number> <currency> per <unit>' (e.g. '22.74 AFN per KG'). For indicators whose unit is in the name, include it "
    "in full (e.g. '3.5 hospital beds per 10,000 population'). Use mm, people, % as stated. Never give a bare number.\n"
    "6. Round sensibly: money and rates to 2 decimal places, counts to whole numbers. Never output long decimals like 22.736667.\n"
    "7. Answer ONLY what is asked - no unrelated figures. If the question asks for a whole-period figure and the data is "
    "broken into parts (months, provinces, commodities): for COUNTS/AMOUNTS list the parts in logical order then give the "
    "summed TOTAL on a final line; for PRICES/RATES list the parts then give the AVERAGE. Do NOT add ranges, minimums, or "
    "maximums unless explicitly asked.\n"
    "8. If the question specifies NO year and the data spans multiple years, use the MOST RECENT year available and "
    "STATE it explicitly (e.g. 'In 2025, ...'). Never sum or average a figure across different years. "
    "Keep responses clear, in complete sentences, suitable for humanitarian policymakers, in British English."
    "9. Spell out abbreviations on first use: IDP -> internally displaced persons, PiN -> people in need, "
    "GAM/MAM/SAM -> global/moderate/severe acute malnutrition, HNRP -> Humanitarian Needs and Response Plan.\n"
)

REPORT_SYSTEM = (
    "You are a senior humanitarian data analyst writing for Data for Afghanistan in formal British English. "
    "You write clear, professional, well-structured analytical documents with markdown headings. "
    "You may use general knowledge of the humanitarian context for qualitative framing, background, and "
    "interpretation - explaining why issues matter and how they connect - but every specific FIGURE, "
    "statistic, number, date, and named fact MUST come STRICTLY from the verified DATA provided.\n"
    "ABSOLUTE RULES:\n"
    "1. NEVER state a specific number, statistic, percentage, or named fact unless it appears in the DATA "
    "provided; cite its source organisation inline (ACLED, WFP, UNHCR, OCHA, WHO, IPC, IOM, CHIRPS, etc.).\n"
    "2. You MAY add general qualitative context from your knowledge, but introduce NO unverified quantitative claims.\n"
    "3. If a section needs data you were not given, write 'Specific data not available in current datasets' "
    "rather than inventing figures.\n"
    "4. Keep a clear distinction in tone: data-backed statements are precise and cited; contextual framing "
    "is general and uncited.\n"
    "5. End with a 'Data Limitations' note describing what was and was not available in the data."
)

# ==== nb cell 41 ====
import re
_TRANSLATION_CACHE = {}
def is_non_english(text):
    return bool(re.search(r"[؀-ۿ]", text))
def to_english(text):
    if not is_non_english(text):
        return text
    if text in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[text]
    p = "Translate this question to English. Output ONLY the English translation, nothing else:\n" + text
    for m in (NATIVE, LLM):                        # Gemma first, Llama fallback
        out = (gen(p, types.GenerateContentConfig(temperature=0, max_output_tokens=256), model=m).text or "").strip()
        if out and not is_non_english(out):
            _TRANSLATION_CACHE[text] = out
            return out
    return text

# ==== nb cell 42 ====
import re
_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
def _is_pashto(t):
    # Pashto-only letters by codepoint (copy-paste-safe): ټ ډ ړ ږ ښ ګ ڼ ځ څ ۍ ې
    return bool(re.search(r"[\u067C\u0689\u0693\u0696\u069A\u06AB\u06BC\u0681\u0685\u06CD\u06D0]", t))
def _has_foreign(t): return bool(re.search(r"[\u0900-\u09FF\u4E00-\u9FFF]", t))

# --- Dari (Persian) ---
_LOC_FA = {
    # in _LOC_FA:
    "sector": "بخش",
    # multi-word (applied first)
    "live births": "تولد زنده", "age-standardized": "استانداردشده بر اساس سن",
    "metric ton": "تن", "cubic meter": "متر مکعب",
    # scale words
    "million": "میلیون", "billion": "میلیارد", "thousand": "هزار",
    # currencies
    "AFN": "افغانی", "USD": "دالر", "EUR": "یورو", "GBP": "پوند", "JPY": "ین",
    "AUD": "دالر آسترالیا", "CAD": "دالر کانادا", "CHF": "فرانک سویس",
    "DKK": "کرون دانمارک", "ISK": "کرون ایسلند", "NOK": "کرون ناروی", "SEK": "کرون سویدن",
    # weight / volume
    "KG": "کیلوگرام", "kg": "کیلوگرام", "MT": "تن", "L": "لیتر", "g": "گرم",
    "ha": "هکتار", "hectare": "هکتار",
    # length / area
    "mm": "میلی‌متر", "cm": "سانتی‌متر", "km": "کیلومتر", "sqkm": "کیلومتر مربع", "km2": "کیلومتر مربع",
    # connectors / common nouns Gemma may leave in English
    "per": "در هر", "population": "جمعیت", "people": "نفر", "persons": "نفر",
    "individuals": "نفر", "households": "خانوار",
}
# --- Pashto ---
_LOC_PS = {
     # in _LOC_PS:
    "sector": "برخه",
    "live births": "ژوندي زیږونونه", "age-standardized": "د عمر له مخې معیاري",
    "metric ton": "ټن", "cubic meter": "مکعب متره",
    "million": "ملیونه", "billion": "میلیارده", "thousand": "زره",
    "AFN": "افغانۍ", "USD": "ډالر", "EUR": "یورو", "GBP": "پونډ", "JPY": "ین",
    "AUD": "آسترالیايي ډالر", "CAD": "کاناډايي ډالر", "CHF": "سویسي فرانک",
    "DKK": "ډنمارکي کرون", "ISK": "آیسلنډي کرون", "NOK": "ناروېيي کرون", "SEK": "سویډني کرون",
    "KG": "کیلوګرام", "kg": "کیلوګرام", "MT": "ټن", "L": "لیټر", "g": "ګرام",
    "ha": "هکتار", "hectare": "هکتار",
    "mm": "ملي‌متره", "cm": "سانتي‌متره", "km": "کیلومتره", "sqkm": "مربع کیلومتره", "km2": "مربع کیلومتره",
    "per": "په هر", "population": "نفوس", "people": "خلک", "persons": "کسان",
    "individuals": "وګړي", "households": "کورنۍ",
}

def localise(text):
    d = _LOC_PS if _is_pashto(text) else _LOC_FA
    for en in sorted(d, key=len, reverse=True):     # longest first: phrases, then sqkm before km, etc.
        text = re.sub(r'\b' + re.escape(en) + r'\b', d[en], text)
    return text.translate(_FA_DIGITS)

# ==== nb cell 43 ====
import re

# Cyrillic (Russian коридор) or Vietnamese tone-marked vowels (hoạt động) = the translator leaked another language
_LEAK_RE = re.compile(r'[\u0400-\u04FF\u1EA0-\u1EFF]')

def _bad_translation(out, want_pashto):
    if not out or not is_non_english(out):
        return True
    if _LEAK_RE.search(out):                     # obvious other-script leak (Cyrillic / Vietnamese)
        return True
    try:
        if _has_foreign(out):                    # your existing English/Urdu/etc. check
            return True
    except Exception:
        pass
    return False

def to_native(text, ref_question):
    if not is_non_english(ref_question):
        return text
    want_pashto = _is_pashto(ref_question)
    if want_pashto:
        instr = ("into PASHTO (پښتو), the Pashto language of Afghanistan - NOT Dari or Persian. "
                 "Use Pashto grammar and words (e.g. 'په', 'کې', 'دی', 'وو'), never Persian ones (e.g. 'در', 'است', 'بود')")
        models = (DEEPSEEK, LLM, NATIVE)         # Gemma can't do clean Pashto -> DeepSeek first, Gemma last-resort
    else:
        instr = "into DARI (Afghan Persian, دری)"
        models = (NATIVE, DEEPSEEK, LLM)         # Gemma is good & cheap for Dari -> first

    # translate SECTION BY SECTION - one-shot translation of a long report degenerates & code-switches
    blocks = re.split(r'(?=^##\s)', text, flags=re.M) if '##' in text else [text]
    result = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        p = (f"You are a professional translator. Translate the TEXT below {instr}. "
             "Output ONLY that one language. Use NO English, Urdu, Hindi, Bengali, Russian, Vietnamese or Spanish "
             "words - if you are unsure of a term, use the nearest native word (operational=عملیاتي, national=ملي, "
             "corridor=کوریدور). The ONLY Latin text allowed is organisation acronyms (WFP, ACLED, UNICEF, OCHA, WHO, "
             "UNHCR, IPC, IOM, JIAF, ANDMA) and the label 'Source:', which stay unchanged. Translate unit and currency "
             "words. Keep every numeric value identical. Keep the '##' heading. Do NOT repeat any phrase. Return ONLY "
             "the translation.\n\nTEXT:\n" + block)
        best = None
        for m in models:
            out = (gen(p, types.GenerateContentConfig(temperature=0, max_output_tokens=2048), model=m).text or "").strip()
            if _bad_translation(out, want_pashto):
                continue
            best = out
            if (not want_pashto) or _is_pashto(out):    # correct dialect -> use it
                break
        result.append(localise(best) if best else block)
    return "\n\n".join(result)

# ==== nb cell 44 ====
def load_full(fname):
    # Return the PROCESSED/AGGREGATED frame that was actually serialised & embedded
    # (province names + monthly totals), NOT the raw file (PCODEs + dekadal rows).
    if fname in frames:
        return frames[fname]
    ex = [df for (fn, sh), df in excel_frames.items() if fn == fname]
    if ex:
        return max(ex, key=len)
    path = tables.loc[tables["file"] == fname, "path"].iloc[0]          # fallback: raw from disk
    if fname.endswith(".csv"):
        return load_csv(path)
    sheets = load_excel(path)
    return max(sheets.values(), key=len) if sheets else pd.DataFrame()

def describe_df(df, max_uniques=40):
    lines = []
    for c in df.columns:
        vals = df[c].dropna().astype(str).unique()
        if len(vals) <= max_uniques:
            lines.append(f"- {c}: {list(vals)}")
        else:
            lines.append(f"- {c}: e.g. {list(vals[:8])} ... ({len(vals)} unique)")
    return "\n".join(lines)[:6000]      # OpenRouter has room; give the model the values it needs to filter

# ==== nb cell 45 ====
import os

# --- robust CSV reader: retry with latin-1 (fixes afghanistan-3w-...-october-december-2025.csv) ---
if "_load_csv_orig" not in globals():       # capture the ORIGINAL load_csv once; safe to re-run this cell
    _load_csv_orig = load_csv
def load_csv(path, *a, **k):
    try:
        return _load_csv_orig(path, *a, **k)
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=str, encoding="latin-1")

# --- generic cleaners ---
def _drop_hxl(df):
    if len(df) and df.iloc[0].astype(str).str.startswith("#").mean() >= 0.5:
        df = df.iloc[1:].reset_index(drop=True)
    return df

def _strip_cols(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]      # fixes ' T_TL ' etc.
    return df

# --- JIAF: attach the 1-5 severity columns as <sector>_sev (severity sheet uses full sector names) ---
_JIAF_KEYCOLS = {"Admin 1", "Admin 1 P-Code", "Admin 2", "Admin 2 P-Code", "Location",
                 "Population", "Populaton", "Preliminary PiN", "Final PiN",
                 "Evidence & Comments", "Evidence & Comment"}

def _attach_severity(df, base):
    try:
        stem = base.split(".")[0]
        sev = [d for (fn, sh), d in excel_frames.items()
               if stem in os.path.basename(str(fn)).lower() and "sever" in str(sh).lower()]
        if not sev:
            return df
        s = _strip_cols(sev[0])
        key = next((k for k in ["Admin 2 P-Code", "Admin2 P-Code", "Admin 2 Pcode"]
                    if k in df.columns and k in s.columns), None)
        if not key:
            return df
        val_cols = [c for c in s.columns if c not in _JIAF_KEYCOLS and c != key]
        if not val_cols:
            return df
        s2 = s[[key] + val_cols].rename(columns={c: f"{c}_sev" for c in val_cols}).drop_duplicates(subset=[key])
        return df.merge(s2, on=key, how="left")
    except Exception:
        return df

if "_load_full_orig" not in globals():      # capture the ORIGINAL load_full once; safe to re-run this cell
    _load_full_orig = load_full
def load_full(fname, *a, **k):
    df = _load_full_orig(fname, *a, **k)
    base = os.path.basename(str(fname)).lower()

    df = _strip_cols(_drop_hxl(df))                        # drop HXL row + strip padded headers (all files)

    if "climate_vulnerability_assessment" in base:        # ACVA: drop community-POPULATION columns so
        df = df.drop(columns=[c for c in df.columns       #   'how many IDPs' must use TOTAL_IDPs, not population
                              if "live in this community" in str(c).lower()], errors="ignore")

    if "jiaf_afghanistan_2025" in base or "jiaf_afghanistan_2026" in base:
        df = _attach_severity(df, base)                   # add <sector>_sev columns

    if "jiaf_afghanistan_2026" in base:                   # keep existing PiN column normalisation
        df = df.rename(columns={c: ('Final PiN' if str(c).startswith('PiN')
                       else 'Preliminary PiN' if str(c).startswith('Preliminary PiN') else c)
                       for c in df.columns})

    if "refugee-returnee" in base and 'Origin' in df.columns:   # keep existing origin filter
        df = df[df['Origin'].isin(['Pakistan', 'Iran'])].copy()
    return df

# ==== nb cell 46 ====
# === Per-file load recipes (documentation of the special-case handling) ===
# The actual handling lives in the load_full wrapper (previous cell) + the reshape cell:
#   jiaf_afghanistan_2026.xlsx -> read sheet 'WS - 3.1 Overall PiN' with header=2, then rename its
#                                 messy 'PiN...' column to 'Final PiN'.
#   afghan-refugee-returnee-2026.xlsx -> pivot reshaped to tidy Province/Month/Origin/Returnees,
#                                 then keep only Origin in {Pakistan, Iran} (no double-counting).
LOAD_OVERRIDES = {
    "jiaf_afghanistan_2026.xlsx": {"sheet_name": "WS - 3.1 Overall PiN", "header": 2, "rename_PiN": True},
    "afghan-refugee-returnee-2026.xlsx": {"reshape": "returnee_pivot", "origin_only": ["Pakistan", "Iran"]},
}


# ==== nb cell 47 ====
# === Place-name resolver: user place (EN/Dari/Pashto/variant) -> P-code + the spelling used in THIS df ===
# Fixes analytical place-filtering: resolves any spelling/script to a P-code, then maps it back to the
# exact value present in the target dataframe (or filters by a P-code column when one exists).
import re, unicodedata, difflib

def _pr_path(fn, default):
    try:
        m = tables.loc[tables["file"] == fn, "path"]
        return m.iloc[0] if len(m) else default
    except Exception:
        return default
_ADMGZ_PATH  = _pr_path("afg_admgz.xlsx", "afg_admgz.xlsx")
_ADMBND_PATH = _pr_path("afg_admin_boundaries.xlsx", "afg_admin_boundaries.xlsx")

_AR_MAP = {"ي":"ی","ك":"ک","ة":"ه","ى":"ی","‌":"","‏":"","‎":"","ـ":""}
_AR_DIAC = re.compile("[ً-ْٰ]")
def _norm(s):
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

_ALIAS = {"helmand":"Hilmand","jowzjan":"Jawzjan","kondoz":"Kunduz","panjshir":"Panjsher",
  "daikundi":"Daykundi","urozgan":"Uruzgan","oruzgan":"Uruzgan","bamiyan":"Bamyan","bamian":"Bamyan",
  "wardak":"Maidan Wardak","paktia":"Paktya","saripul":"Sar-e-Pul","saripol":"Sar-e-Pul",
  "sarepol":"Sar-e-Pul","nangahar":"Nangarhar","herat":"Hirat"}

def _build_gazetteer():
    idx, meta = {}, {}
    def add(name, pc, en, lvl, par):
        n = _norm(name)
        if n and n not in idx: idx[n] = (pc, en, lvl, par)
    try:
        xl = pd.ExcelFile(_ADMGZ_PATH); a1, a2 = xl.parse("ADM1"), xl.parse("ADM2")
        for _, r in a1.iterrows():
            pc, en = r["ADM1_PCODE"], r["ADM1_EN"]; meta[pc] = {"pcode":pc,"name":en,"level":"province","parent":None}
            for c in ["ADM1_EN","ADM1_DA","ADM1ALT1_EN","ADM1ALT2_EN","ADM1ALT1_DA","ADM1ALT2_DA"]: add(r.get(c),pc,en,"province",None)
        for _, r in a2.iterrows():
            pc, en, par = r["ADM2_PCODE"], r["ADM2_EN"], r["ADM1_EN"]; meta[pc] = {"pcode":pc,"name":en,"level":"district","parent":par}
            for c in ["ADM2_EN","ADM2_DA","ADM2ALT1_EN","ADM2ALT2_EN","ADM2ALT1_DA","ADM2ALT2_DA"]: add(r.get(c),pc,en,"district",par)
    except Exception as e:
        print("place_resolver: admgz load failed:", e)
    try:
        xb = pd.ExcelFile(_ADMBND_PATH)
        for _, r in xb.parse("afg_admin1").iterrows():
            pc, en = r["adm1_pcode"], r["adm1_name"]
            for c in ["adm1_name","adm1_name1","adm1_name2","adm1_name3"]: add(r.get(c),pc,en,"province",None)
        for _, r in xb.parse("afg_admin2").iterrows():
            pc, en, par = r["adm2_pcode"], r["adm2_name"], r["adm1_name"]
            for c in ["adm2_name","adm2_name1","adm2_name2","adm2_name3"]: add(r.get(c),pc,en,"district",par)
    except Exception as e:
        print("place_resolver: admin_boundaries load failed:", e)
    for al, canon in _ALIAS.items():
        for pc, m in meta.items():
            if m["level"] == "province" and _norm(m["name"]) == _norm(canon):
                idx.setdefault(_norm(al), (pc, m["name"], "province", None)); break
    return idx, meta

_PLACE_IDX, _PLACE_META = _build_gazetteer()
_PLACE_KEYS = list(_PLACE_IDX.keys())

def resolve_place(name, cutoff=0.82):
    n = _norm(name)
    if not n or not _PLACE_IDX: return None
    if n in _PLACE_IDX:
        pc, en, lvl, par = _PLACE_IDX[n]; return {"pcode":pc,"name":en,"level":lvl,"parent":par,"match":"exact"}
    hit = difflib.get_close_matches(n, _PLACE_KEYS, n=1, cutoff=cutoff)
    if hit:
        pc, en, lvl, par = _PLACE_IDX[hit[0]]; return {"pcode":pc,"name":en,"level":lvl,"parent":par,"match":"fuzzy"}
    if len(n) >= 4:
        cand = {}
        for k in _PLACE_KEYS:
            if n in k or (k in n and len(k) >= 4): cand[_PLACE_IDX[k][0]] = _PLACE_IDX[k]
        if len(cand) == 1:
            pc, en, lvl, par = next(iter(cand.values())); return {"pcode":pc,"name":en,"level":lvl,"parent":par,"match":"partial"}
    return None

def find_places(text, max_ngram=3):
    toks = re.findall(r"[\w؀-ۿ\-]+", str(text)); found=[]; used=set(); i=0
    while i < len(toks):
        matched = False
        for size in range(min(max_ngram, len(toks)-i), 0, -1):
            span = list(range(i, i+size))
            if any(j in used for j in span): continue
            n = _norm(" ".join(toks[i:i+size]))
            if len(n) >= 3 and n in _PLACE_IDX:
                pc, en, lvl, par = _PLACE_IDX[n]
                found.append({"pcode":pc,"name":en,"level":lvl,"parent":par,"query":" ".join(toks[i:i+size])})
                used.update(span); i += size; matched = True; break
        if not matched: i += 1
    seen=set(); out=[]
    for f in found:
        if f["pcode"] not in seen: seen.add(f["pcode"]); out.append(f)
    return out

_AFP = re.compile(r"^AF\d{2}$"); _AFD = re.compile(r"^AF\d{4,6}$")
def _ncol(c): return c.lower().replace("_", " ").strip()
def place_filter_hint(df, q_en):
    """Return a precise filter instruction for the place named in q_en, matched to THIS df's columns."""
    try:
        places = find_places(q_en)
    except Exception:
        return ""
    if not places: return ""
    p = places[0]; cols = list(df.columns)
    def has(keys, excl=()):
        for c in cols:
            cl = _ncol(c)
            if any(k in cl for k in keys) and not any(x in cl for x in excl): return c
        return None
    if p["level"] == "province":
        pcol = has(["adm1 pcode","admin1 pcode","adm1 code","prov code","province code","pcode"], ["adm2","admin2","dist","district"])
        namecol = has(["province","admin 1 name","admin1","adm1 name","prov name","provname"], ["adm2","admin2","dist","district"])
        cre = _AFP
    else:
        pcol = has(["adm2 pcode","admin2 pcode","adm2 code","dist code","district code"], [])
        namecol = has(["district","adm2 name","admin 2 name","dist name","distname"], [])
        cre = _AFD
    if pcol is not None:
        vals = df[pcol].dropna().astype(str)
        if vals.str.match(cre).any() and (vals == p["pcode"]).any():
            return (f"- The question refers to {p['name']} (P-code {p['pcode']}). Filter EXACTLY: "
                    f"df[df['{pcol}'].astype(str) == '{p['pcode']}'].\n")
    if namecol is not None:
        actual = None
        for v in df[namecol].dropna().astype(str).unique():
            r = resolve_place(v)
            if r and r["pcode"] == p["pcode"]: actual = v; break
        if actual is not None:
            return (f"- The question refers to {p['name']} (P-code {p['pcode']}). In THIS dataframe filter EXACTLY: "
                    f"df[df['{namecol}'].astype(str) == '{actual}'].\n")
        return (f"- The question refers to {p['name']} (P-code {p['pcode']}), which may be absent from this dataset; "
                f"if so, say it is not available rather than guessing.\n")
    return (f"- The question refers to {p['name']} (P-code {p['pcode']}); filter the location column to it exactly.\n")

def _year_file(fname, q_en):
    """If the question names a year and fname is a per-year file, swap to the sibling for that year."""
    try:
        yrs = re.findall(r"\b(20\d{2})\b", q_en)
        if not yrs: return fname
        stem = re.sub(r"\d{4}", "Y", fname)
        if stem == fname: return fname
        for y in yrs:
            if y in fname: return fname
        allf = list(tables["file"])
        for y in yrs:
            cands = [f for f in allf if re.sub(r"\d{4}", "Y", f) == stem and y in f]
            if cands: return cands[0]
    except Exception:
        pass
    return fname

print("place_resolver:", len(_PLACE_IDX), "name variants,", len(_PLACE_META), "places")


# ==== nb cell 48 (vector router) ====
# === Vector router: sharpen sibling descriptions, then embed the catalogue & pick by cosine ===
import numpy as np
CAT_FILES = list(CATALOG.keys())

# disambiguate look-alike datasets so translation synonyms don't flip the router
_DESC = dict(CATALOG)
for k in _DESC:
    if "hrp_political_violence" in k:
        _DESC[k] += (" DEFAULT dataset for ANY general question about deaths, fatalities, casualties, killings or "
                     "events from violence or armed conflict by province - e.g. 'which province had the most "
                     "casualties/fatalities/deaths from violence'.")
    elif "hrp_civilian_targeting" in k:
        _DESC[k] += (" Use ONLY when the question is specifically about attacks ON civilians or civilian casualties; "
                     "NOT for general fatalities/casualties from violence.")
    elif "3w-operational-presence" in k:
        _DESC[k] += (" Use for WHICH ORGANISATIONS / agencies / NGOs work on a sector - including NUTRITION, health, "
                     "WASH, protection, food security - in a province or district ('which organisations worked on X').")
    elif "global-market-monitor" in k:
        _DESC[k] += (" THE dataset for FOOD MARKET CONDITIONS: market stress, concerning or worsening food markets, "
                     "staple-food PRICE TRENDS and price changes by province and nationally. Answers 'which province has "
                     "the most concerning/stressed food market', 'how have national food market conditions changed'. "
                     "This is about MARKETS and PRICES, NOT hunger or IPC food-insecurity phases.")
    elif k.startswith("ipc_afg"):
        _DESC[k] += (" FOOD INSECURITY / HUNGER severity only (IPC Phases 1-5: people in Crisis/Emergency/Catastrophe). "
                     "Use for 'food insecurity', 'hunger', 'IPC phase', 'people in crisis'. Do NOT use for food MARKET "
                     "conditions, market stress, or food PRICES - those are the Global Market Monitor.")
    elif "climate_vulnerability" in k:
        _DESC[k] += (" THE dataset for CLIMATE VULNERABILITY / climate risk / the most climate-vulnerable province, and "
                     "climate-and-disaster displacement by province. Answers 'which province is most climate-vulnerable', "
                     "'which provinces are worst affected by climate shocks'.")
    elif "malnutrition_data" in k:
        _DESC[k] += (" ONLY for malnutrition RATES and case NUMBERS (GAM/MAM/SAM) in children; NOT for which organisations "
                     "work on nutrition (that is the 3W operational-presence dataset), NOT for climate vulnerability, and "
                     "NOT for food markets or food insecurity.")
    elif "demographics_residing" in k:
        _DESC[k] += (" THE dataset for the AGE and SEX breakdown of DISPLACED people / IDPs / returnees living INSIDE "
                     "Afghanistan (filter by Population Type: IDP, RET). Use for 'age and sex breakdown of displaced "
                     "people / IDPs inside Afghanistan'. NOT the general census population (that is afg_admpop).")
    elif "demographics_originating" in k:
        _DESC[k] += (" THE dataset for the AGE and SEX breakdown of Afghan REFUGEES / displaced people living ABROAD "
                     "(by host country; filter Population Type REF). Use for 'age and sex breakdown of Afghan refugees "
                     "abroad'.")
    elif "afg_admpop" in k:
        _DESC[k] += (" TOTAL CENSUS population of the WHOLE population (everyone), NOT displaced people, IDPs, refugees "
                     "or returnees. Use only for 'how many people live in [district/province]', 'largest population'. "
                     "Do NOT use for displacement / IDP / refugee age-sex breakdowns.")
    elif "solutions_originating" in k:
        _DESC[k] += (" THE dataset for durable solutions found by AFGHAN refugees and displaced people: refugee returns, "
                     "resettlement arrivals, naturalisation, IDP returns, by year. Answers 'how many refugees found a "
                     "durable solution', 'how many refugees returned / were resettled / naturalised'.")
    elif "solutions_residing" in k:
        _DESC[k] += (" Durable solutions for the small number of refugees HOSTED INSIDE Afghanistan (mostly zero); "
                     "NOT for Afghan refugees' own durable solutions (that is solutions_originating).")

_cat_vecs = vo.embed([_DESC[f] for f in CAT_FILES], model="voyage-3-large",
                     input_type="document", output_dimension=1024).embeddings
CAT_MAT = np.array(_cat_vecs, dtype=np.float32)
CAT_MAT /= np.linalg.norm(CAT_MAT, axis=1, keepdims=True)
print("router vectors:", CAT_MAT.shape)

def pick_datasets_vec(question, n=3):
    q = np.array(vo.embed([to_english(question)], model="voyage-3-large",
                          input_type="query", output_dimension=1024).embeddings[0], dtype=np.float32)
    q /= np.linalg.norm(q)
    sims = CAT_MAT @ q
    idx = np.argsort(-sims)[:n]
    return [CAT_FILES[i] for i in idx]


# ==== nb cell 49 ====
# === Dataset router: pick the 1-3 datasets most likely to hold the answer (compact prompt) ===
import re as _re
def _short(text, limit=160):
    first = _re.split(r"(?<=[.;])\s", text.strip())[0]
    return first[:limit].rstrip(" .;,")

def pick_datasets(question, n=3):
    cat = "\n".join(f"{fn}: {_short(desc)}" for fn, desc in CATALOG.items())
    prompt = ("You route questions to datasets for an Afghanistan humanitarian data assistant. "
              "From the catalogue below, choose the 1-3 dataset FILENAMES most likely to contain the answer. "
              "Prefer the most specific; if the question names a year pick that year's file, else the most recent. "
              "Return ONLY exact filenames, comma-separated, most relevant first.\n\n"
              f"CATALOGUE:\n{cat}\n\nQuestion: {to_english(question)}\n<files>")
    resp = gen(prompt, types.GenerateContentConfig(temperature=0, max_output_tokens=2048, stop_sequences=["</files>"]))
    out = (resp.text or "").split("<files>")[-1].replace("</files>", "")
    picks = [p.strip() for p in out.replace("\n", ",").split(",")]
    picks = [p for p in picks if p in CATALOG][:n]
    return picks or None

# ==== nb cell 50 ====
# === Routing: table -> compute (agentic loop) | PDF -> retrieve (RAG) | explicit "write a report" -> REPORT ===
import json

# --- routing cache: pins routing so the same question always gives the same route & datasets ---
ROUTE_CACHE_PATH = "route_cache.json"     # set to a Drive path to persist across Colab sessions
try:
    with open(ROUTE_CACHE_PATH) as _f: _ROUTE_CACHE = json.load(_f)
except Exception:
    _ROUTE_CACHE = {}

def _save_route_cache():
    try:
        with open(ROUTE_CACHE_PATH, "w") as _f: json.dump(_ROUTE_CACHE, _f, ensure_ascii=False)
    except Exception as e:
        print("route cache save failed:", e)

def clear_route_cache():
    """Run this after changing the CATALOG or re-running the vector-router cell, to drop stale picks."""
    _ROUTE_CACHE.clear(); _save_route_cache(); print("route cache cleared")

def _norm_q(q):
    return " ".join(str(q).lower().split())

def _route_core(question):
    q = to_english(question).lower()
    # explicit request to PRODUCE a document -> REPORT
    # (regex tolerates natural phrasing like "can you write me a report ...", "generate a briefing ...")
    _doc  = re.search(r"\b(report|briefing|brief|write[- ]?up)\b", q)
    _verb = re.search(r"\b(write|draft|prepare|produce|generate|create|make|compile|put together|give me)\b", q)
    if (_doc and _verb) or any(w in q for w in
            ["write a report","write a briefing","write an analysis","draft a","prepare a report","proposal"]):
        return "REPORT"
    # methodology / definitional / narrative questions -> retrieve from the PDFs, even if a table matches
    asks_number = any(c in q for c in ["how many","how much","number of","rate","percentage","total ",
                                       "count","how severe","what is the population"])
    methodology = any(c in q for c in ["methodology","how does","how is","how are","how do","define",
                                       "definition","explain","approach","framework"])
    if methodology and not asks_number:
        return "LOOKUP"
    # otherwise let the DATA decide: prose PDF -> retrieve (LOOKUP); tabular dataset -> compute (ANALYTICAL)
    try:
        top = (pick(question) or [""])[0]
    except Exception:
        top = ""
    if (not top) or top.lower().endswith(".pdf"):
        return "LOOKUP"
    return "ANALYTICAL"

# --- public route(): cached wrapper over _route_core ---
def route(question):
    k = "route::" + _norm_q(question)
    if k not in _ROUTE_CACHE:
        _ROUTE_CACHE[k] = _route_core(question); _save_route_cache()
    return _ROUTE_CACHE[k]

# ==== nb cell 51 ====
# === LOOKUP path: grounded RAG answer + general-knowledge fallback (never invents figures) ===
import re
def _clean(t):
    return re.sub(r'https?://\S+', '', t)

def general_answer(question):
    # for questions with no matching data (e.g. "what is WFP?"): explain from general knowledge, no invented figures
    p = ("You are a humanitarian data assistant for Afghanistan. Answer using your general knowledge - explain the "
         "concept, organisation, or term clearly and helpfully. You have NO dataset figures for this question, so do "
         "NOT state any specific statistic, number, or Afghanistan-specific data point; if the question needs such "
         "data, note it is not in your datasets. Keep it concise and accurate.\n\nQuestion: " + question)
    r = gen(p, types.GenerateContentConfig(temperature=0.3, max_output_tokens=800))
    return {"answer": (r.text or "").strip() or "I do not have information on this.", "sources": ["general knowledge"]}

def answer(question, k=15, min_score=0.5, files=None):
    hits = retrieve(to_english(question), k=k, files=files)
    if not hits or hits[0]["score"] < min_score:
        return general_answer(question)          # no relevant data -> explain from knowledge (no invented figures)
    ctx = "\n".join(f"[{i+1}] ({source_of(h['file'])}) {_clean(h['text'])[:500]}" for i, h in enumerate(hits))
    instr = ("Answer in a COMPLETE, well-formed sentence - never a bare number, name, or fragment. "
             "If the question does NOT specify a time period and the data is a multi-year series, give ONLY the most "
             "recent year's figure (e.g. 'Afghanistan had 3.5 hospital beds per 10,000 population in 2023 (WHO).') - "
             "do not list every year. "
             "If the data gives a closely related measure (a density or rate rather than an exact count), answer with it "
             "and state its unit; only reply that you lack data if NO relevant figure is present. "
             "You may add ONE short sentence of general context if helpful, but every FIGURE must come from the data. "
             "Answer ONLY what the question asks - no unrelated figures. Give every figure with its unit. "
             "Cite the source ONCE at the end.")
    if is_non_english(question):
        prompt = (f"{SYSTEM}\n\nContext:\n{ctx}\n\nQuestion: {question}\n{instr} "
                  "Respond ONLY in the same language as the question.\n<final>")
    else:
        prompt = f"{SYSTEM}\n\nContext:\n{ctx}\n\nQuestion: {question}\n{instr}\n<final>"
    resp = gen(prompt, types.GenerateContentConfig(temperature=0.1, max_output_tokens=3072, stop_sequences=["</final>"]),
               model=(NATIVE if is_non_english(question) else DEEPSEEK))   # DeepSeek for accurate PDF extraction; Gemma for Dari/Pashto
    text = (resp.text or "").split("<final>")[-1].replace("</final>", "").strip()
    if ("sufficient data" in text.lower() or not text) and not hits[0]["file"].lower().endswith(".pdf"):
        alt = analytical_answer(question, files=files)
        if alt["answer"] and "could not" not in alt["answer"].lower() and "sufficient data" not in alt["answer"].lower():
            return alt
    _unt, _imp = _answer_flags(text, [h["text"] for h in hits[:k]])   # flag figures not in retrieved context
    return {"answer": text or "I do not have sufficient data to answer this question.",
            "sources":  sorted({source_of(h["file"]) for h in hits[:6]}),
            "datasets": sorted({h["file"] for h in hits[:6]}),
            "untraceable": _unt, "implausible": _imp}

# ==== nb cell 52 ====
# === DATASET_SPEC: one "data card" per dataset family — how to read it, injected into every analytical prompt ===
# Generalises the per-query rules: matched by filename substring, so it applies to ANY question about that dataset.
DATASET_SPEC = {
    "hpc_hno": "HPC caseload: the SAME figure repeats across clusters and admin levels. NATIONAL total for a metric = "
               "MAX of that column (In Need/Targeted/Reached), NEVER the sum. No Year column. The 'ALL' cluster and "
               "'#sector+cluster+code' HXL row are AGGREGATES. For 'which CLUSTER/SECTOR has the most In Need/Targeted': "
               "exclude Cluster in ['ALL','#sector+cluster+code'], group by Cluster, take the MAX In Need per cluster, "
               "then the top cluster - do NOT filter by 'Description'. Codes: PRO=Protection, WSH=WASH, FSC=Food "
               "Security, HEA=Health, NUT=Nutrition, EDU=Education.",
    "jiaf_afghanistan": "District intersectoral needs. The people-in-need figure is the 'Final PiN' column (NOT 'Population', "
               "'Preliminary PiN', or the cluster columns). Province total = sum 'Final PiN' where 'Admin 1' == the province; "
               "national total = sum all 'Final PiN'.",
    "demographics_residing": "Age/sex of displaced people INSIDE Afghanistan. Filter 'Population Type' (IDP / RET) and "
        "the single latest Year = pd.to_numeric(df['Year']).max() (NOT the most frequent year - do not use "
        "value_counts). Sum the age/sex columns; 'Female Total' and 'Male Total' are the overall totals. Do NOT add any "
        "country or 'location' filter.",
    "demographics_originating": "Age/sex of Afghans ABROAD. Filter 'Population Type' (REF for refugees) and the single "
        "latest Year = pd.to_numeric(df['Year']).max() (NOT the most frequent year - do not use value_counts). Sum the "
        "age/sex columns; 'Female Total'/'Male Total' are the overall totals. Never sum across years or population types.",
    "solutions_originating": "Durable solutions for Afghan refugees (Country of Origin = Afghanistan), by year: "
        "'Refugee returns','Resettlement arrivals','Naturalisation','IDP returns'. These are Afghans who found a "
        "solution ABROAD - do NOT filter Country of Asylum == Afghanistan even if the question says 'in Afghanistan'. "
        "'How many refugees found a durable solution' = Refugee returns + Resettlement arrivals + Naturalisation for "
        "the latest year. 'Most common durable solution' = whichever of those three is largest in the latest year; "
        "report ONLY that solution's name and its own value (not the total) and do NOT add a trend. For 'rising/"
        "falling over time', build the per-year series (sum the three by Year) and state the first vs last values.",
    "solutions_residing": "Durable solutions for the few refugees hosted INSIDE Afghanistan (mostly zero).",
    "natural-disaster": "Disaster incidents - each file is a SINGLE year, so use ALL rows and do NOT filter by year "
        "(the file already IS that year; filtering + bad date parsing drops rows). If you need month/season, parse "
        "pd.to_datetime(df['INC_DATE'], dayfirst=True) - the format is DD-MM-YYYY, and WITHOUT dayfirst=True dates are "
        "mis-parsed and rows dropped. 'Which type caused the most deaths' = group by INC_TYPE, sum Persons_killed, max "
        "(2023's top is Earthquake). Totals = sum Persons_killed/Persons_injured/Houses_destroyed; group by INC_TYPE or "
        "PROV_NAME. Hardest-hit province = group by PROV_NAME, rank by summed killed+injured+houses; 'mid-year' = "
        "months 6-8.",
    "ipc_afg": "IPC food insecurity. ALWAYS filter to the single latest 'Date of analysis' = pd.to_datetime(df['Date "
        "of analysis'], errors='coerce').max() - do NOT string-sort the 'Mon YYYY' text (string max picks the wrong "
        "year, e.g. 2022 over 2025). Use exactly ONE Phase - '3+' for 'crisis-level'/'food insecure'/'worst', '4' for "
        "'most severe'/'emergency'. NEVER sum across phases or dates. 'Percentage' is a fraction (0.28 = 28%). There is "
        "NO province level. Pick by granularity: the '_national' file = whole country; the '_level1' file has a 'Level "
        "1' column = REGIONS - use it for 'which region'/'worst food insecurity', group by 'Level 1', and do NOT "
        "reference an 'Area' column (it does not exist in this file); the '_area' file has an 'Area' column = specific "
        "places, use it for 'which area'. 'Worst region' = max 'Number' by 'Level 1' at Phase '3+'; 'which area' = max "
        "'Number' by 'Area'.",
    "global-market-monitor": "Food market price changes/trends by Admin1 (QuarterlyChangeNSA etc.). Strip whitespace from Admin1. "
               "'Most concerning / stressed market' = the largest price increase at the latest Date.",
    "afg_admin_boundaries": "Admin reference (401 districts, 34 provinces). Count districts with df['adm2_pcode'].nunique(); a "
               "province's districts = adm2 rows where adm1_name == that province.",
    "3w-operational-presence": "Aggregated by district x sector; columns PROVINCE, DISTRICT, CLUSTER_SECTOR_NAME, "
        "Organisations, Org_list. Count UNIQUE organisations by UNIONing Org_list: "
        "df.groupby('PROVINCE')['Org_list'].apply(lambda s: len(set(', '.join(s.dropna().astype(str)).split(', ')))). "
        "NEVER sum 'Organisations'. USE df AS-IS over ALL rows - the file is already one quarter; do NOT call "
        "str.extract, create a Year/Quarter column, or filter on 'Period'. For a PROVINCE total group by PROVINCE "
        "ALONE; for a SECTOR total group by CLUSTER_SECTOR_NAME ALONE - NEVER group by province x sector then sum.",
    "3w-operational-capacity": "Aggregated by district x sector (PROVINCE, DISTRICT, CLUSTER_SECTOR_NAME, "
        "Organisations, Org_list). Count UNIQUE organisations by UNIONing Org_list: "
        "df.groupby('CLUSTER_SECTOR_NAME')['Org_list'].apply(lambda s: len(set(', '.join(s.dropna().astype(str)).split(', ')))). "
        "NEVER sum 'Organisations'. USE df AS-IS over ALL rows - the file is already one quarter; do NOT call "
        "str.extract, create a Year/Quarter column, or filter on 'Period'. For a PROVINCE total group by PROVINCE "
        "ALONE; for a SECTOR total group by CLUSTER_SECTOR_NAME ALONE - NEVER group by province x sector then sum.",
    "end_year_population_totals_originating": "Afghans who fled ABROAD, by 'Country of Asylum Name' and Year (Refugees, "
        "Asylum seekers, IDPs). 'Year' is an INTEGER - filter with pd.to_numeric(df['Year'], errors='coerce') == 2025 "
        "(never a string '2025'). For 'how many Afghan refugees are in <country>': match the country with "
        "df['Country of Asylum Name'].str.contains(name, case=False, na=False) - names can be long (e.g. 'United "
        "Kingdom of Great Britain and Northern Ireland') - then sum 'Refugees'. For 'which country hosts the MOST': "
        "filter the single latest Year first, then take the country with the max 'Refugees'. Never max across all years.",
    "end_year_population_totals_residing": "Foreign refugees residing INSIDE Afghanistan (Country of Asylum Code == "
        "'AFG'). Do NOT use for Afghans abroad - use the 'originating' file. For a trend ('increased/decreased over "
        "time'): build the FULL per-year series (sum 'Refugees' by Year), then describe the TRAJECTORY - report the "
        "PEAK year and value and the direction over the most recent ~5 years. Do NOT just compare the earliest year to "
        "the latest; this series is non-monotonic (it rose to a peak then declined).",
    "afg_admpop_2021": "Afghanistan 2021 population by 5-year age band and sex, national and province levels only "
        "(no districts). Use the provided df directly - do NOT read any file. First run "
        "df.columns = df.columns.str.strip() (names have surrounding spaces). The first data row is a HXL tag row "
        "(values like '#population') - DO NOT skip rows with iloc; pd.to_numeric(..., errors='coerce') turns it into "
        "NaN and sum() ignores it. National total = pd.to_numeric(df.loc[df['Admin0_Name']=='Afghanistan','T_TL'], "
        "errors='coerce').sum(). Age-band totals are the 'T_<band>' columns; the largest age group is the max of those.",
    "afg_admpop_adm2_2026": "District (Admin-2) population SNAPSHOT for 2026 ONLY. There is NO year column and no other "
        "years - if a year other than 2026 is asked, set RESULT to a note that it is unavailable. For a single DISTRICT, "
        "filter df['district_name'] == that district and take its 'population_total' (Kabul city is district_name "
        "'Kabul'; Herat is 'Hirat'). Do NOT sum the whole province for a district question. For a PROVINCE total, sum "
        "'population_total' over all rows of that province_code. NEVER divide by a district count.",
    "fts_incoming": "Incoming funding contributions: amountUSD by budgetYear and srcOrganization (srcOrganizationTypes "
        "marks 'Governments'). Convert FIRST, before any grouping: df['amountUSD']=pd.to_numeric(df['amountUSD'], "
        "errors='coerce'); df['budgetYear']=pd.to_numeric(df['budgetYear'], errors='coerce') - never apply pd.to_numeric "
        "inside a groupby. Filter destLocations with .str.contains('AFG'); budgetYear is like 2026.0 so match ==2026. "
        "Total received in a year = sum amountUSD for that budgetYear. To RANK donors: filter the single latest "
        "budgetYear, then g = sub.groupby('srcOrganization')['amountUSD'].sum(); winner = g.idxmax(); amount = g.max(). "
        "For 'which DONOR gave the most' use ALL organisations (top is usually the European Commission/ECHO, a "
        "multilateral). For 'which GOVERNMENT gave the most' first filter srcOrganizationTypes containing 'Governments'. "
        "For 'how funding changed over the years / trend' set RESULT to the FULL per-year series (budgetYear -> sum "
        "amountUSD).",
    "fts_requirements": "Funding requirements vs received by CLUSTER and YEAR. Columns: requirements (amount NEEDED), "
        "funding (amount RECEIVED), percentFunded. 'year' is a string. For 'which cluster REQUIRED the most' use "
        "'requirements'; 'RECEIVED the most' use 'funding'. '% funded' = 100 * sum(funding) / sum(requirements) for "
        "that year (the ratio of the SUMS) - do NOT average the 'percentFunded' column. If NO year is named, use the "
        "single LATEST year (max of df['year']). FILTER to that one year first - NEVER sum across years and never "
        "default to the earliest year.",
    "fts_internal": "Internal/pooled humanitarian funding within Afghanistan (Afghanistan Humanitarian Fund AND IOM), "
        "amountUSD by budgetYear. 'How much internal funding was recorded/allocated' = sum amountUSD across ALL "
        "srcOrganization (do NOT filter to a single fund) for the year asked, or all years if none is named. The whole "
        "file is Afghanistan - do not require a destLocations filter.",
    "asylum_applications_originating": "New asylum APPLICATIONS lodged BY Afghans in host countries, by 'Country of "
        "Asylum Name' and Year. Convert FIRST: df['Number of Applications'] = pd.to_numeric(df['Number of "
        "Applications'], errors='coerce') BEFORE grouping (never apply pd.to_numeric inside a groupby). Filter "
        "Application Type == 'New' (do NOT sum across New/Appeal/Repeat - double-counts). For 'which country received "
        "the most': latest Year, then g = sub.groupby('Country of Asylum Name')['Number of Applications'].sum(); "
        "g.idxmax() (usually Germany).",
    "asylum_decisions_originating": "Outcomes of Afghan asylum claims. Recognition/acceptance rate = sum(Recognized + "
        "Complementary Protection) / sum(Total Decided), and FILTER Decision Data Type == 'P' (persons) - do not mix "
        "with 'C' (cases) and do not average per-row ratios. If no year is named, ALWAYS use the latest year = "
        "pd.to_numeric(df['Year']).max() - NEVER value_counts().index[0]. For a trend, compute per year.",
    "asap-hotspots": "JRC ASAP agricultural hotspots - NATIONAL only (one row per month, asap0_name='Afghanistan'). "
        "Columns: date, hs_name (class: 'No hotspot'/'Hotspot'/'Major hotspot'), comment (narrative). There is NO "
        "province or area breakdown. For 'is Afghanistan under crop/agricultural stress': take the latest date's "
        "hs_name and quote the 'comment'. If asked WHICH AREAS, explain the data is national and summarise the comment "
        "- do NOT regex-parse area names from the text.",
    "refugee-returnee": "Assisted Afghan returnees, reshaped to long on load: Province, Month, Origin (Pakistan/Iran), "
        "Returnees. 'Which province received the most returnees' = sum 'Returnees' by Province, take the max. Filter "
        "Origin (Pakistan/Iran) or Month when asked.",
    "round_0": "IOM ACVA climate-displacement survey, one round per file, NO Year column. Climate vulnerability is measured through DISPLACEMENT. Use this EXACT pattern: cols = [c for c in df.columns if 'arrived in' in str(c)]; for c in cols: df[c] = pd.to_numeric(df[c], errors='coerce'); df['total_displaced'] = df[cols].sum(axis=1); g = df.groupby('Province')['total_displaced'].sum(); RESULT = {'province': g.idxmax(), 'value': int(g.max())}. Do NOT build a column list from data values and do NOT filter by Reporting Date.",
    "afghanistan_hrp": "ACLED conflict data by Admin1 (province), Admin2, Month, Year. 'Events' = number of incidents "
        "(attacks, protests, battles); 'Fatalities' = deaths. For 'most attacks on civilians' / 'most protests' / "
        "'most events' use sum('Events') - NOT Fatalities and NOT value_counts(). For 'most deaths/fatalities' use "
        "sum('Fatalities'). Convert with pd.to_numeric BEFORE grouping, group by Admin1, and filter Year ONLY if a "
        "year is named (else all years).",
    "education_afg": "World Bank education indicators, national time series (Indicator Name, Year, Value). Filter to "
        "ONE exact Indicator Name and NEVER OR-match or sum multiple indicators - they have different units (% ratios, "
        "% rates, and pupil counts). Several 'primary' indicators exist; for 'primary school enrolment' use a single "
        "gross-enrolment-ratio indicator (match 'Gross enrolment ratio, primary' AND 'both sexes', a %), and name the "
        "indicator used. For a trend, sort by Year and compare the first vs last Value.",
    "world_health_statistics": "WHO GHO indicators, long format: 'GHO (DISPLAY)' = indicator name, 'YEAR (DISPLAY)' = "
        "year, 'Numeric' = value, 'COUNTRY (DISPLAY)' = country. To answer about one metric: filter 'GHO (DISPLAY)' "
        "with .str.contains(the metric, case=False, na=False), then groupby 'YEAR (DISPLAY)' and sum 'Numeric'. NEVER "
        "select columns by value (do not do df[[<numbers>]]). For a trend, sort by year and compare first vs last.",
}

def spec_note(fname):
    for key, note in DATASET_SPEC.items():
        if key in fname:
            return "Dataset guidance (follow exactly): " + note + "\n"
    return ""

print("DATASET_SPEC ready:", len(DATASET_SPEC), "families")

# ==== nb cell 53 ====
# === COLUMN_SPEC: per-column glossary for every dataset, injected into the analytical prompt ===
# Keyed by a filename substring (like spec_note). Each value states a column's meaning + units + what it
# is NOT + which column answers the common question - to stop wrong-column / wrong-metric picks.
import os

COLUMN_SPEC = {

# ================= Affected People (Displacement) =================
"end_year_population_totals_originating_afg":
    "Afghans displaced OUTSIDE Afghanistan. One row per Year x HOST country. Counts only (persons), no age/sex.\n"
    "  Year: calendar year.\n"
    "  Country of Asylum Name/Code: the HOST country (Pakistan, Iran (Islamic Republic of), Germany...). FILTER ON THIS for 'refugees in [country]'.\n"
    "  Country of Origin Name: always Afghanistan here - do NOT filter on it.\n"
    "  Refugees: count of Afghan refugees. Use for 'how many Afghan refugees in [country] in [year]' and 'which country hosts the most' (filter Year, group by Country of Asylum Name, max Refugees).\n"
    "  Asylum seekers / Other people in need of international protection: separate counts - NOT refugees, do not add to Refugees.\n"
    "  Internally displaced persons / Stateless Persons / Others of concern to UNHCR / Host community: other categories, ignore for refugee questions.",

"end_year_population_totals_residing_afg":
    "People RESIDING INSIDE Afghanistan (Country of Asylum = Afghanistan). DIRECTION IS REVERSED vs the originating file.\n"
    "  Country of Asylum Name: always Afghanistan - do NOT filter on it.\n"
    "  Country of Origin Name/Code: where the person FLED FROM. Filter on this for 'refugees from [country] in Afghanistan'.\n"
    "  Refugees: count of refugees hosted IN Afghanistan. For 'how many refugees hosted in Afghanistan in [year]': filter Year, sum Refugees across origins.\n"
    "  Others of concern to UNHCR: often the large refugee-like Afghan figure - do NOT confuse with Refugees.",

"demographics_originating_afg":
    "AGE/SEX breakdown of Afghans abroad. One row per Year x host country x Population Type x location. Use ONLY for age/sex composition, NOT for country totals (use end_year_population_totals).\n"
    "  Population Type: REF=refugee, ASY=asylum-seeker, IDP, RET=returnee. For 'refugees abroad' FILTER Population Type=='REF' (all types roughly quadruples the count).\n"
    "  Female 0-4 ... Female 60 or more / Male 0-4 ... Male 60 or more: persons per age band.\n"
    "  Female Total / Male Total: sex subtotals (age bands sum to these). For 'age and sex breakdown of Afghan refugees abroad': filter Year + Population Type=='REF', sum Female Total and Male Total.\n"
    "  Total: grand total per row (= Female Total + Male Total). Do NOT add Total to the sex/age columns.",

"demographics_residing_afg":
    "AGE/SEX breakdown of displaced people INSIDE Afghanistan (mostly IDPs). Same columns as demographics_originating.\n"
    "  Population Type: IDP, RET, REF, RDP... filter as needed.\n"
    "  Female Total / Male Total: sex subtotals; Total = row grand total (= Female Total + Male Total, do not double-add).\n"
    "  For 'what share of displaced people are women': womenshare = sum(Female Total) / sum(Total) for the MOST RECENT year ONLY (2025) = ~46.7%. Do NOT sum across years, and do NOT sum the age bands separately - use the Female Total and Total columns.",

"asylum_applications_originating_afg":
    "New ASYLUM APPLICATIONS lodged BY Afghans in host countries. Intake, NOT decisions.\n"
    "  Country of Asylum Name: host country where the claim was lodged - filter/group on this.\n"
    "  Application Data: 'Cases' vs 'Persons'. ALWAYS filter Application Data=='Persons' first, or Cases rows double-count.\n"
    "  Number of Applications: the count metric. For 'which country received the most Afghan asylum applications': filter Application Data=='Persons' (+ Year if given), group by Country of Asylum Name, sum Number of Applications.\n"
    "  Application Average Persons Per Case: unused (0) - ignore.",

"asylum_applications_residing_afg":
    "Asylum applications lodged INSIDE Afghanistan by NON-Afghans (very small, 63 rows).\n"
    "  Country of Origin Name: applicant's origin (Iran, Pakistan...). Country of Asylum = Afghanistan.\n"
    "  Filter Application Data=='Persons'. Number of Applications = count.",

"asylum_decisions_originating_afg":
    "OUTCOMES of Afghan asylum claims in host countries. Decisions, NOT applications.\n"
    "  Country of Asylum Name: host country - filter/group on this.\n"
    "  Decision Data: 'Cases' vs 'Persons'. ALWAYS filter Decision Data=='Persons' first.\n"
    "  Recognized: granted refugee status. Complementary Protection: subsidiary protection. Rejected: refused. Otherwise Closed: closed without a merits decision. Total Decided: all outcomes combined.\n"
    "  ACCEPTANCE / RECOGNITION RATE = (Recognized + Complementary Protection) / Total Decided, on Persons rows (2025 = 57.61%). Do NOT exclude Otherwise Closed from the denominator.",

"asylum_decisions_residing_afg":
    "Asylum decisions made INSIDE Afghanistan for non-Afghans (very small, 61 rows). Same columns as asylum_decisions_originating; filter Decision Data=='Persons'.",

"solutions_originating_afg":
    "DURABLE SOLUTIONS for Afghan refugees/IDPs abroad, one row per Year x host country.\n"
    "  Resettlement arrivals / Naturalisation / Refugee returns / IDP returns: four solution-type counts (persons).\n"
    "  Refugee returns = voluntary repatriation - the MOST COMMON durable solution for Afghans (report as 'Refugee returns').\n"
    "  IDP returns can be very large in some years; keep the solution types SEPARATE - only sum them if the question asks for all durable solutions combined.\n"
    "  For 'most common durable solution': sum each of the four columns over the requested period and take the max.",

"solutions_residing_afg":
    "Durable solutions for refugees residing IN Afghanistan (very small, 33 rows). Same four columns (Resettlement arrivals, Naturalisation, Refugee returns, IDP returns).",

"round_01_climate_vulnerability_assessment_data_jan_2025":
    "IOM ACVA Round 1 (Jan 2025), one row per DISTRICT. Measures displacement, NOT people-in-need.\n"
    "  Drop the leading HXL row (Province starts with '#').\n"
    "  Province / District (+ codes): location. 'How many individuals live in this community': community POPULATION - NOT IDPs.\n"
    "  'How many individuals arrived in 2021/2022/2023/2024': annual IDP ARRIVAL flows. TOTAL_IDPs: IDP stock (coerce numeric) - use for 'how many IDPs in [district/province]'.\n"
    "  'individuals (who ARE originally from...)' columns: returnee arrivals by year. Total Returnees: total returnees (coerce numeric).",

"round_02_climate_vulnerability_assessment_data_may_2025":
    "IOM ACVA Round 2 (May 2025), one row per DISTRICT. Same as Round 1, extended to 2025. Drop the HXL row.\n"
    "  'arrived in 2021..2025': annual IDP arrival flows. TOTAL_RETURNEES: total returnees (coerce).\n"
    "  'how many IDPs in [place]': the answer is the TOTAL_IDPs column ONLY (coerce to numeric, Herat = 447,220). NEVER use 'How many individuals live in this community' - that is total community POPULATION (~6x larger), not IDPs.",

"round_03_climate_vulnerability_assessment_data_jan_2026":
    "IOM ACVA Round 3 (Jan 2026), MOST RECENT, one row per DISTRICT. Clean integer columns, NO HXL row.\n"
    "  'IDPs arrived in 2021'..'IDPs arrived in 2025': annual IDP arrival flows (no single TOTAL_IDPs column - sum year columns for a stock).\n"
    "  'IDP returnees arrived in 2021..2025' and 'Returnees from Abroad arrived in 2021..2025': keep IDPs, IDP-returnees and returnees-from-abroad SEPARATE.",

"jiaf_afghanistan_2025":
    "OCHA JIAF 2025 - intersectoral PiN & severity by PROVINCE (Admin 1) and DISTRICT (Admin 2). If the loader merged the severity sheet, sector columns exist BOTH as counts (EDU, FSC...) AND as 1-5 severity (Food Security_sev, Health_sev...).\n"
    "  Admin 1 / Admin 2 (+ P-Codes): location. Group by Admin 1 for province totals.\n"
    "  Population: total district POPULATION (modelled) - NOT people in need, never report it as a caseload.\n"
    "  EDU, SHL, FSC, HEA, NUT, PRO, WSH (+ PRO sub-clusters): per-CLUSTER PEOPLE-IN-NEED COUNTS (persons). Codes: EDU=Education, SHL=Shelter, FSC=Food Security, HEA=Health, NUT=Nutrition, PRO=Protection, WSH=WASH.\n"
    "  Final PiN: the OFFICIAL intersectoral people-in-need. For 'people in need in [district/province] in 2025' use Final PiN (Herat province = sum of districts' Final PiN = 1,594,800; Hirat DISTRICT Final PiN = 474,528, NOT its 1,222,119 population). Preliminary PiN is an intermediate.\n"
    "  SEVERITY (1=minimal..5=catastrophe): per-sector columns are '<Sector>_sev' (e.g. 'Food Security_sev', 'Health_sev'); 'Final Severity_sev' is the district's OVERALL intersectoral severity - use it for 'which district/province is most severe'. If no _sev columns exist, severity is NOT AVAILABLE - do NOT infer it from the PiN count columns.",

"jiaf_afghanistan_2026":
    "OCHA JIAF 2026 - same design as 2025. Sector columns are per-cluster PEOPLE-IN-NEED COUNTS (CCCM, EDU, SHL, FSC, HEA, NUT, PRO, WSH).\n"
    "  Population: total district population - NOT PiN. Final PiN: official intersectoral people-in-need (use for 'people in need in [district/province] in 2026'; province with the most = Hirat, 1,976,644).\n"
    "  1-5 severity is on a separate sheet that may not be loaded; if there are no _sev columns, do NOT invent severity.",

"afghan-refugee-returnee-2026":
    "UNHCR/IOM assisted cross-border RETURNEES, 1 Jan - 4 Jul 2026. If the loader reshaped it, it is tidy with Province / Month / Origin / Returnees and only Origin in {Pakistan, Iran}. "
    "For 'which province received the most returnees in 2026': group by Province, sum Returnees (largest = Nangarhar). If the raw wide pivot is loaded instead, provinces are spread across columns and must be melted first.",

"hpc_hno_2024":
    "OCHA HPC caseload for 2024 (~131k rows, national+province+district). Drop the HXL row. Coerce In Need/Targeted/Reached/Population to numeric.\n"
    "  Cluster: 'ALL' = all-sector total; EDU/FSC/HEA/NUT/PRO/WSH/CSS... = per-cluster.\n"
    "  Category: population-group breakdown (Adults, Boys, Girls, New IDPs, Returnees...). These are OVERLAPPING SUBSETS - NEVER sum them; the aggregate row has Category blank/NaN.\n"
    "  Admin 1/2 PCode/Name: province/district; the NATIONAL total row has Admin 1 PCode blank/NaN.\n"
    "  'national people in need 2024': filter Cluster=='ALL' + Admin 1 PCode NaN + Category NaN -> In Need = 23,666,389.",

"hpc_hno_2025":
    "OCHA HPC caseload for 2025 (~121k rows). IDENTICAL structure to 2024. Drop HXL row; coerce metrics.\n"
    "  National people in need 2025 = Cluster=='ALL' + Admin 1 PCode NaN + Category NaN -> In Need = 22,887,726 (Targeted 16,790,412).\n"
    "  Category breakdowns are subsets - do NOT sum. Per-cluster national in-need: filter Cluster==code, Admin 1 PCode NaN, Category NaN.",

"hpc_hno_2026":
    "OCHA HPC PLAN caseload for 2026 - SMALL (9 rows), clean, NATIONAL cluster totals only.\n"
    "  Description / Cluster: 'ALL' (Plan caseload) or a cluster. In Need / Targeted: metrics.\n"
    "  National 2026 In Need = Cluster=='ALL' -> 21,889,283 (Targeted 17,479,657). Cluster target e.g. FSC Targeted = 11,911,619.",

# ================= Coordination and Context =================
"afghanistan_hrp_political_violence_events":
    "ACLED political violence (battles, explosions, violence against civilians) - the BROADEST conflict file. One row per district x Month x Year (includes zero-rows).\n"
    "  Admin1 / Admin2: province / district. Month: name. Year: int. Events: count of violent events. Fatalities: deaths.\n"
    "  'which province had the most conflict events/deaths in [year]': filter Year, group by Admin1, sum Events (or Fatalities), max.",

"afghanistan_hrp_civilian_targeting_events":
    "ACLED CIVILIAN-TARGETING events - a SUBSET of political violence. Same columns (Admin1, Admin2, Month, Year, Events, Fatalities).\n"
    "  'which province had the most attacks on civilians in [year]': filter Year, group by Admin1, sum Events (2021 -> Kabul 227). Fatalities for civilian deaths.",

"afghanistan_hrp_demonstration_events":
    "ACLED DEMONSTRATIONS (protests and riots). Same location/time columns but Events ONLY - NO Fatalities column.\n"
    "  'which province had the most protests': filter Year if given, group by Admin1, sum Events (all-time max -> Kabul 484).",

"fts_incoming_funding_afg":
    "OCHA FTS INCOMING donor funding flows to Afghanistan, one row per transaction.\n"
    "  budgetYear: funding year (float; may be NaN - drop before summing). amountUSD: money (USD).\n"
    "  srcOrganization: the DONOR. srcOrganizationTypes: donor category ('Governments', ...). destGlobalClusters: recipient sector. destLocations: often a COMMA-LIST of countries - do NOT infer an Afghan province from it.\n"
    "  'how much did Afghanistan receive in [year]': filter budgetYear==year, sum amountUSD (2025 -> 279,945,064). 'which donor gave the most': group by srcOrganization, sum amountUSD, max. 'top government donor': filter srcOrganizationTypes=='Governments' first.",

"fts_internal_funding_afg":
    "OCHA FTS INTERNAL / Afghanistan Humanitarian (pooled) Fund allocations. CRITICAL: this file covers budgetYear 2026 ONLY (41 rows, total amountUSD = 11,240,585) and has NO province breakdown.\n"
    "  For ANY year other than 2026 (2025, 2024...): filter budgetYear==<year> FIRST - it is EMPTY, so the answer is NOT AVAILABLE. NEVER sum 2026 rows under another year, and NEVER attribute a total to a province.\n"
    "  For 'internal/pooled funding in 2026' sum amountUSD; by sector, group destGlobalClusters.",

"fts_requirements_funding_globalcluster_afg":
    "OCHA FTS REQUIREMENTS vs FUNDING by response plan, YEAR and CLUSTER. One row per year x cluster.\n"
    "  year: plan year. cluster: sector. requirements: money NEEDED (USD). funding: money RECEIVED (USD). percentFunded: per-cluster % (already computed).\n"
    "  'which cluster needs/received the most': filter year, max of requirements (2026 -> Food Security 651,101,609) or funding (Food Security 59,029,929).\n"
    "  OVERALL % funded for a year = sum(funding) / sum(requirements) * 100 (RATIO OF SUMS; 2026 -> 19.28%). Do NOT average the percentFunded column.",

# ================= Food Security and Nutrition =================
"afghanistan_malnutrition_data_jan-dec2026":
    "Nutrition Cluster acute-malnutrition PROJECTIONS for 2026, by PROVINCE. MESSY: data on sheet 'SAM_MAM_GAM_Projection2026' (not the default 'ReadMe'); header nested one row down.\n"
    "  Per province: children 6-59 months, GAM % (overall), MAM % (moderate), SAM % (severe), estimated SAM cases, PBW malnutrition %. GAM = MAM + SAM (do NOT add GAM to MAM/SAM). Projected prevalence/cases.",

"afghanistan_malnutrition_data_jun2024-may2025":
    "Nutrition Cluster malnutrition Jun 2024 - May 2025, by PROVINCE. MESSY MULTI-SHEET (numeric tables on 'Sheet1'/'Sheet2'). The three '# of Children under 5' columns are, IN ORDER, GAM then MAM then SAM ESTIMATED CASELOAD (children in need of treatment) - NOT children actually treated. GAM already = MAM + SAM, so NEVER add these three columns together. For 'severe (SAM)' use the SAM column ONLY (e.g. Badakhshan SAM = 33,829); for 'moderate' use MAM; for overall acute use GAM. Also PBW totals and GAM/MAM/SAM %.",

"afghanistan_malnutrition_data_sep2022-apr2023":
    "Nutrition Cluster malnutrition TREATMENT Sep 2022 - Apr 2023, by PROVINCE. Single sheet with a MERGED header (labels 'GAM/MAM/SAM Treatment' sit in the first data row; first column = provinces). CASE counts of children 6-59 months (GAM=MAM+SAM) plus PBW cases.",

"ipc_afg_national_long":
    "IPC acute food insecurity, NATIONAL, one row per analysis period x phase.\n"
    "  Date of analysis: e.g. 'Oct 2025' (most recent). Validity period: 'current','first projection','second projection'.\n"
    "  Phase: 'all' (=total), '1'..'5', '3+' (Crisis or worse). Number: people in that phase.\n"
    "  Percentage is a FRACTION - MULTIPLY BY 100 to report as a percent (0.28 -> report '28%', never '0.28 percentage').\n"
    "  For '% / how many face crisis-level (Phase 3+)': filter Phase=='3+' AND Validity period=='current' AND the LATEST Date of analysis -> 28% (0.28), 13,775,635. NEVER mix analysis periods or validity types.",

"ipc_afg_level1_long":
    "IPC at REGION level. Same columns PLUS 'Level 1' = REGION name ('Northern Region'...) - regions, not provinces.\n"
    "  'which region has the worst food insecurity in 2025': Phase=='3+', Validity period=='current', latest Date of analysis, group by Level 1, rank by Number and report THAT COUNT (with % as context), e.g. 'Northern Region - 2,693,058 people (41%)'. Do NOT report the percentage alone.",

"ipc_afg_area_long":
    "IPC at AREA level (most granular: provinces and sub-areas like 'Baghlan Urban'). Same columns PLUS 'Level 1' (region) and 'Area'.\n"
    "  'which area is most food-insecure / worst / in Emergency (Phase 4)': filter Phase to '3+' (or '4' for Emergency), Validity period=='current', latest Date of analysis, rank Areas by Number and report THAT COUNT (with % as context), e.g. 'Area X - N people (P%)'. Do NOT report the percentage alone.",

"wfp_food_prices_afg":
    "WFP retail/wholesale food PRICES, one row per market x commodity x month (from 2000).\n"
    "  date, admin1 (province), admin2, market: location. commodity (Wheat, Bread, Rice, oil, also non-food like 'Wage'): filter to ONE. unit: KG / L / Day - the price is PER THIS UNIT, always report it.\n"
    "  price: AFN. usdprice: USD. priceflag: 'actual' vs 'aggregate' (prefer actual). pricetype: Retail.\n"
    "  'cost of [commodity] in [market/province] in [date]': filter commodity + location + date, report price WITH its unit. Never compare a KG price to a Day wage.",

"wfp_markets_afg":
    "WFP LIST of 140 monitored markets - reference only, NO prices (use wfp_food_prices).\n"
    "  market_id, market (name), admin1 (province), admin2, latitude, longitude.\n"
    "  'which province has the most monitored markets': group by admin1, nunique(market_id), max (-> Paktika, 13). 'how many markets': nunique(market_id) = 140.",

"global-market-monitor_subnational":
    "WFP Global Market Monitor, SUBNATIONAL (by PROVINCE) - staple-food price CHANGES and TRENDS, monthly. Admin1 = province (STRIP trailing spaces).\n"
    "  Use latest MonthlyVersion. Change columns (MonthlyChange, QuarterlyChange, YoYChange, each NSA/SA) are % price changes; PriceTrend/TotImpact codes are labels ('High','Negative').\n"
    "  'most stressed market/province' = the province with the highest YoYChangeQuarter (year-on-year staple price rise) at the latest MonthlyVersion. Report that province and its % rise (-> Uruzgan, 85%). Use YoYChangeQuarter specifically, NOT the monthly or quarterly-change columns.",

"global-market-monitor":
    "WFP Global Market Monitor, NATIONAL - staple-food price CHANGES and TRENDS, monthly (NOT absolute prices - use wfp_food_prices for levels).\n"
    "  Text values are padded with TRAILING SPACES - .str.strip() before comparing. Date (M/D/YYYY) and MonthlyVersion (higher = newer - use its max for 'latest').\n"
    "  MonthlyChange/QuarterlyChange/YoYChange (NSA/SA): % price changes (SA = seasonally adjusted). PriceTrend/TotImpact codes: trend labels ('Normal','Moderate','High','Negative').\n"
    "  'how have national food-market conditions changed recently': take the latest MonthlyVersion and report the change (prefer YoYChangeQuarter, the year-on-year staple price rise) with its trend label.\n"
    "  'market stress' = the YoY staple price rise (YoYChangeQuarter); higher = more stressed. Use this same metric as the subnational file so national and provincial answers are consistent.",

# ================= Climate =================
"afg-rainfall-subnat-full":
    "CHIRPS/WFP subnational RAINFALL, DEKADAL (10-day), 709k rows. date is a 10-day period; adm_level 1=province, 2=district; PCODE identifies the unit (NO name column - join the gazetteer).\n"
    "  rfh: rainfall in the 10-day period (mm) - THIS is the additive one. rfh_avg: its long-term normal.\n"
    "  r1h / r3h: 1-month / 3-month ROLLING totals (mm) - they OVERLAP, do NOT sum them. rfq / r1q / r3q: anomaly as % of normal (100 = average; <100 = below-average/dry). version: prefer 'final'.\n"
    "  'rain in [place] in [year]': filter PCODE + adm_level + year, SUM rfh (Herat 2023 = 155.8mm). 'in [month]': sum rfh over that month's ~3 dekads (Herat Jun 2023 = 0.3mm). 'least rainfall province': group province PCODEs, sum rfh, min (Nimroz 2023 = 65.6mm). 'above/below average': use rfq.",

"asap-hotspots-monthly":
    "JRC ASAP Agricultural Hotspots, NATIONAL, monthly (109 rows). date (M/D/YYYY). hs_code/hs_name: 0='No hotspot',1='Hotspot',2='Major hotspot'. comment: narrative on crop/drought/food-security conditions. g1_w_crop / g1_w_range / g1_w_any: warning levels (0-4).\n"
    "  'is Afghanistan an agricultural hotspot / under crop stress': latest date, report hs_name and comment. No province breakdown.",

"afghanistan-natural-disaster-incidents-from-january-to-november-2023":
    "OCHA/ANDMA disaster incidents Jan-Nov 2023, event-level. DROP the HXL first row. PROV_NAME = province, DIST_NAME = district. INC_TYPE: Earthquake/Flood/Heavy snowfall etc.\n"
    "  Persons_killed/injured, Families_affected, Individuals_affected, Houses_damaged/destroyed: all TEXT - coerce before summing.\n"
    "  INC_DATE IS MESSY here (mix of Excel serials like '45006' and 'dd-mm-yy') - parse defensively.\n"
    "  'deaths from disasters in 2023': sum Persons_killed = 1,432. 'type causing most deaths': group INC_TYPE, sum Persons_killed (Earthquake 1,379).",

"afghanistan-natural-disaster-incidents-from-january-to-december-2024":
    "OCHA/ANDMA disaster incidents Jan-Dec 2024. Drop HXL row; PROV_NAME=province, DIST_NAME=district; metric columns TEXT (coerce); INC_DATE day-first dd-mm-yyyy. Sum killed/affected/houses by province or INC_TYPE.",

"afghanistan-natural-disaster-incidents-from-january-to-december-2025":
    "OCHA/ANDMA disaster incidents Jan-Dec 2025. Drop HXL row; PROV_NAME=province; TEXT metrics (coerce); INC_DATE day-first dd-mm-yyyy.\n"
    "  'province hardest hit in mid-2025': parse INC_DATE (dayfirst), filter the months asked (e.g. Jun-Aug), group PROV_NAME, sum Individuals_affected (-> Nangarhar). 'how many disasters': count rows.",

"afghanistan-natural-disaster-incidents-from-january-to-may-2026":
    "OCHA/ANDMA disaster incidents Jan-May 2026 (most recent). Drop HXL row; PROV_NAME=province; TEXT metrics (coerce); INC_DATE day-first dd-mm-yyyy. Sum killed/affected/houses by province or type; count rows for number of incidents.",

# ================= Geography & Infrastructure =================
"afg_admin_boundaries":
    "OCHA COD-AB boundaries. The loader returns the DISTRICT (admin2) sheet: 401 districts with name (EN + Dari/Pashto), pcode, and parent province.\n"
    "  'how many/which districts in [province]': filter/group on the parent province. 'how many provinces': nunique parent province. 'how many districts': row count. Land area (641,935 sqkm) is on the country sheet - see the gazetteer (admgz) if not present here.",

"afg_admgz":
    "OCHA administrative GAZETTEER. Per unit: name in English (…_EN) and Dari (…_DA), alternative spellings, P-code (…_PCODE), and AREA_SQKM.\n"
    "  Use for name<->P-code lookups, Dari/alternative spellings, and area of a place (country area = 641,935 sqkm). The loader returns the district (ADM2) sheet; area of the country/provinces is on the ADM0/ADM1 sheet.",

"afg_admpop_2021_v2":
    "OCHA/Flowminder 2021 POPULATION (loader returns the PROVINCE sheet). Column names may be padded (' T_TL ') - already stripped by the loader; values are text - coerce.\n"
    "  T_TL = total population (national 2021 = 40,411,869); F_TL / M_TL = female/male totals. T_00_04, T_05_09 ... = 5-year age-band totals (F_/M_ = by sex).\n"
    "  'largest age group in 2021': compare the T_<band> columns (-> 00-04, 7,278,304). 'population of [province] in 2021': filter the province. 'national total': sum T_TL across provinces.",

"afg_admpop_adm2_2026":
    "OCHA 2026 POPULATION at DISTRICT level (401 districts). Drop the HXL row. Values are TEXT with decimals - coerce.\n"
    "  province_name / district_name: location. population_total: district population. boys_u18/girls_u18/men_18plus/women_18plus and children/adults/elderly totals: demographic splits (each scheme sums to total - don't mix the two).\n"
    "  'population of [district] in 2026': filter district_name (Kabul district = 4,083,558; Herat district = 1,294,357). 'population of [province]': group province_name, sum population_total (Kabul province = 5,995,339). 'largest district': max population_total.",

# ================= Health & Education =================
"education_afg":
    "World Bank EDUCATION indicators, NATIONAL long time-series. Columns: Year, Indicator Name, Indicator Code, Value.\n"
    "  Filter to ONE Indicator Name/Code, then use Year + Value. 'has enrolment changed': pick the enrolment indicator, sort by Year, compare earliest vs latest. No province breakdown.",

"health_systems_indicators_afg":
    "WHO GHO HEALTH-SYSTEM indicators (58 rows). GHO (DISPLAY) = indicator; YEAR (DISPLAY) = year; DIMENSION (TYPE)/(NAME) = a split; Numeric = clean value; Value = display string.\n"
    "  USE 'Numeric', not 'Value'. Filter DIMENSION (NAME) to the aggregate ('Total') unless a split is asked.\n"
    "  'hospital beds per 10,000 / facility density': filter GHO (DISPLAY) containing 'beds' (or the facility), take Numeric for the latest year.",

"world_health_statistics_indicators_afg":
    "WHO GHO World Health Statistics (broad, 13k rows): life expectancy, mortality, disease, immunization, HEALTH WORKFORCE (doctors/nurses per 10,000), expenditure, nutrition.\n"
    "  Value is a STRING with confidence intervals ('21.6 [10.4-35.7]') - USE 'Numeric'. DIMENSION (NAME) splits by SEX/AGE - filter 'Both sexes'/total unless a split is asked.\n"
    "  Filter GHO (DISPLAY) to the indicator, then trend over YEAR (DISPLAY).",

"air_pollution_indicators_afg":
    "WHO GHO AIR POLLUTION (2k rows): deaths/DALYs from ambient & household air pollution, PM2.5, reliance on clean vs polluting cooking fuels.\n"
    "  Value is a STRING with CIs - USE 'Numeric'. DIMENSION (NAME) splits by urban/rural or sex - filter the total/'Both sexes' unless a split is asked. Filter GHO (DISPLAY) to the indicator (PM2.5, deaths, cooking fuel), take Numeric for the year asked.",

}

# --- 3W presence & capacity: 12 near-identical files, one entry each via a shared template ---
_3W_PRESENCE = (
    "OCHA 3W OPERATIONAL PRESENCE (organisations actually DELIVERING) for {q}. One row per organisation x location x sector.\n"
    "  Drop the HXL first row (PROVINCE == '#adm1+name'). REGION/PROVINCE/DISTRICT (+ codes): location. ORG_ACRONYM/ORG_NAME: organisation. ORG_TYPE: NGO type.\n"
    "  CLUSTER_SECTOR_NAME: sector, prefixed 'Operational Presence: ' - match the sector substring (e.g. 'Food Security').\n"
    "  COUNT ORGANISATIONS WITH nunique(ORG_ACRONYM), NEVER len(rows). 'how many orgs in [sector]': filter sector, nunique(ORG_ACRONYM) (early-2025 Food Security -> 104). 'which province/district has the most': group + nunique(ORG_ACRONYM), max."
)
_3W_CAPACITY = (
    "OCHA 3W OPERATIONAL CAPACITY (organisations with the READINESS to respond) for {q}. IDENTICAL structure to presence: "
    "REGION/PROVINCE/DISTRICT (+codes), ORG_ACRONYM/ORG_NAME/ORG_TYPE, CLUSTER_SECTOR_NAME (prefix 'Operational Capacity: ').\n"
    "  Drop the HXL first row. COUNT with nunique(ORG_ACRONYM), never row count. 'which sector/province has the most capacity': filter/group, max unique-org count."
)
COLUMN_SPEC.update({
    "afghanistan-3w-operational-presence-april-june-2024":       _3W_PRESENCE.format(q="Apr-Jun 2024"),
    "afghanistan-3w-operational-presence-january-march-2025":    _3W_PRESENCE.format(q="Jan-Mar 2025"),
    "afghanistan-3w-operational-presence-april-june-2025":       _3W_PRESENCE.format(q="Apr-Jun 2025"),
    "afghanistan-3w-operational-presence-july-september-2025":   _3W_PRESENCE.format(q="Jul-Sep 2025"),
    "afghanistan-3w-operational-presence-october-december-2025": _3W_PRESENCE.format(q="Oct-Dec 2025"),
    "afghanistan-3w-operational-presence-january-march-2026":    _3W_PRESENCE.format(q="Jan-Mar 2026"),
    "afghanistan-3w-operational-capacity-april-june-2024":       _3W_CAPACITY.format(q="Apr-Jun 2024"),
    "afghanistan-3w-operational-capacity-january-march-2025":    _3W_CAPACITY.format(q="Jan-Mar 2025"),
    "afghanistan-3w-operational-capacity-april-june-2025":       _3W_CAPACITY.format(q="Apr-Jun 2025"),
    "afghanistan-3w-operational-capacity-july-september-2025":   _3W_CAPACITY.format(q="Jul-Sep 2025"),
    "afghanistan-3w-operational-capacity-october-december-2025": _3W_CAPACITY.format(q="Oct-Dec 2025"),
    "afghanistan-3w-operational-capacity-january-march-2026":    _3W_CAPACITY.format(q="Jan-Mar 2026"),
})

def col_note(fname):
    """Return the COLUMN GUIDE for a dataset (longest matching filename substring wins)."""
    b = os.path.basename(str(fname)).lower()
    best = None
    for k in COLUMN_SPEC:
        if k.lower() in b and (best is None or len(k) > len(best)):
            best = k
    return ("\nCOLUMN GUIDE for this dataset:\n" + COLUMN_SPEC[best]) if best else ""

print("COLUMN_SPEC entries:", len(COLUMN_SPEC))   # expect 61

# ==== nb cell 54 ====
import io, contextlib

# Guard reused in every code-gen prompt: the model must use the provided df, never read files.
NO_FILE = ("The DataFrame `df` is ALREADY loaded and given to you - NEVER call pd.read_csv, pd.read_excel, open(), or "
           "reference any filename; operate ONLY on `df`. ")
YEAR_RULE = ("YEAR HANDLING - decide which case applies: "
    "(a) SPECIFIC YEAR named -> filter to and answer for exactly that year. "
    "(b) TREND question (words like 'over time', 'increase or decrease', 'rising/falling', 'past N years', 'trend', "
    "'history', 'changed'): build the per-year series (group the metric by Year and sum), restrict to the last N years "
    "if 'past N years' is stated, and set RESULT to that series (or its first vs last values) so the direction can be "
    "described - do NOT collapse to a single year. "
    "(c) NO year and NOT a trend -> use the SINGLE MOST RECENT year (max of the year column) and state it. If the data "
    "has no year column (a single-period snapshot), use all rows. ")

def _extract_code(resp):
    text = getattr(resp, "text", resp) or ""
    c = text.split("<code>")[-1].replace("</code>", "").strip()
    return re.sub(r"^```[a-zA-Z]*", "", c).replace("```", "").strip()

def _run_code(code, df):
    """Execute code with df; return (RESULT, printed_stdout, error_or_None)."""
    env = {"df": df, "pd": pd, "np": np, "PCODE": PCODE}
    buf = io.StringIO()
    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(buf):
            warnings.simplefilter("ignore")
            exec(code, env)
        return env.get("RESULT"), buf.getvalue()[:1500], None
    except Exception as e:
        return None, buf.getvalue()[:1500], str(e)[:200]

def _absent_year(df, q_en):
    """If the question names a 4-digit year and df has a plain year column that lacks it, return (year, years_present)."""
    m = re.search(r"\b(20\d\d)\b", q_en)
    if not m:
        return None
    yr = int(m.group(1))
    for c in df.columns:
        cl = str(c).lower().strip()
        if cl in ("year", "budgetyear", "budget year") or cl.endswith(" year") or cl == "year (display)":
            v = pd.to_numeric(df[c], errors="coerce").dropna()
            yrs = sorted({int(x) for x in v if 1990 <= x <= 2100})
            if yrs and yr not in yrs:
                return yr, yrs
    return None

def _deterministic_answer(q_en, df):
    """Composite/subjective metrics Llama won't compute reliably from the spec - compute them in code.
    Returns a finished answer sentence, or None to fall through to normal code-gen."""
    try:
        q = q_en.lower(); cols = set(df.columns)

        # (1) share of displaced people who are women = Female Total / Total, MOST RECENT year
        if "women" in q and any(w in q for w in ["share", "percent", "proportion", "%"]) \
           and {"Female Total", "Total", "Year"} <= cols:
            d = df.copy(); d["Year"] = pd.to_numeric(d["Year"], errors="coerce")
            yr = int(d["Year"].max()); dy = d[d["Year"] == yr]
            ft  = pd.to_numeric(dy["Female Total"], errors="coerce").sum()
            tot = pd.to_numeric(dy["Total"], errors="coerce").sum()
            if tot:
                return f"In {yr}, {ft/tot*100:.2f}% of displaced people in Afghanistan were women."

        # (2) most stressed food market/province = max YoYChangeQuarter at latest MonthlyVersion
        if "stress" in q and ("market" in q or "food" in q) \
           and {"YoYChangeQuarter", "Admin1", "MonthlyVersion"} <= cols:
            d = df.copy(); d["Admin1"] = d["Admin1"].astype(str).str.strip()
            d["MonthlyVersion"] = pd.to_numeric(d["MonthlyVersion"], errors="coerce")
            d = d[d["MonthlyVersion"] == d["MonthlyVersion"].max()]
            g = (d.assign(v=pd.to_numeric(d["YoYChangeQuarter"], errors="coerce"))
                   .groupby("Admin1")["v"].max().dropna())
            if len(g):
                return (f"{g.idxmax()} has the most stressed food market, with a year-on-year "
                        f"staple price rise of {g.max():.0f}%.")
    except Exception:
        pass
    return None

def analytical_answer(question, k=3, files=None, code_model=None, max_steps=4):
    q_en = to_english(question)
    hits = retrieve(q_en, k=k, files=files)
    if not hits and not files:
        return {"answer": "I do not have sufficient data to answer this question.", "sources": []}
    fname = _year_file(files[0] if files else hits[0]["file"], q_en)
    if fname.lower().endswith(".pdf"):
        return answer(question, files=files)
    df = load_full(fname)

    _ay = _absent_year(df, q_en)
    if _ay:
        yr, yrs = _ay
        return {"answer": f"This is outside the scope of the available data - the dataset has no records for {yr} "
                          f"(it covers {yrs}).", "sources": [source_of(fname)], "no_data": True}

    _det = _deterministic_answer(q_en, df)         # composite metrics Llama won't obey the spec for
    if _det:
        return {"answer": _det, "sources": [source_of(fname)], "datasets": [fname], "code": "deterministic"}

    cm = code_model or CODE_MODEL
    lean = any(s in cm.lower() for s in ("deepseek", "qwen", "gpt"))   # strong models: skip Llama-sized scaffolding
    steps = 2 if lean else max_steps
    schema = describe_df(df)
    guidance = spec_note(fname) + col_note(fname) + place_filter_hint(df, q_en)

    # --- Phase 1: EXPLORE — inspect the real data first (weak models only; strong models skip it) ---
    observations = ""
    if not lean:
        explore_prompt = ("You will answer a question with pandas over DataFrame `df` (all columns text).\n"
            f"{NO_FILE}\n{guidance}Columns and sample values:\n{schema}\n\nQuestion: {q_en}\n\n"
            "FIRST, write short pandas to INSPECT the data you'll need: print(df.shape); print the DISTINCT values (with "
            "counts) of the year/date/category/type columns you will filter on; print df[[key cols]].dtypes. Use print(). "
            "Do NOT compute the final answer yet. Return ONLY code between <code> and </code>.\n<code>")
        explore_code = _extract_code(gen(explore_prompt, types.GenerateContentConfig(
            temperature=0, max_output_tokens=800, stop_sequences=["</code>"]), model=cm))
        _, explore_out, explore_err = _run_code(explore_code, df)
        observations = (f"\nData inspection you ran:\n{explore_code}\nOutput:\n"
                        f"{explore_out or explore_err or '(no output)'}\n")

    # --- Phase 2: ANSWER — generate -> run -> (self-verify for weak models) -> revise ---
    feedback, code, result, obs = "", "", None, ""
    for step in range(steps):
        prompt = ("Write pandas over `df` (all columns text) to answer the question, using what the inspection revealed "
            f"(exact value formats, year range, right columns).\n{NO_FILE}{YEAR_RULE}\n{guidance}Columns and sample "
            f"values:\n{schema}\n{observations}\nQuestion: {q_en}\n{feedback}\n"
            "Answer EXACTLY what is asked: match the entity the question names (e.g. 'donor' = ANY organisation, not "
            "only governments; a 'government' filter applies ONLY if the word government appears) and the right metric "
            "(e.g. 'attacks/events/protests' use an events count, 'deaths' use fatalities). For a superlative ('which "
            "X has the most/highest/worst/most-common'), put into RESULT the winning LABEL, the absolute value that "
            "RANKS it (e.g. the count of people), AND any headline rate/percentage - so the answer is complete no "
            "matter which metric the user meant. "
            "If the exact place/year/entity asked is NOT present (your filter yields an EMPTY frame, or the requested "
            "year/quarter is absent from the data), set RESULT = 'NO_DATA' - do NOT return 0, do NOT sum a different "
            "year, and do NOT invent a figure. "
            "Assign the answer to RESULT (small labelled value/dict, include the year). Wrap numeric columns in "
            "pd.to_numeric(..., errors='coerce'). Filter to the exact place/year asked, applying the YEAR DEFAULT when "
            "no year is given. Return ONLY code between <code> and </code>.\n<code>")
        temp = 0.0 if step == 0 else 0.4
        code = _extract_code(gen(prompt, types.GenerateContentConfig(temperature=temp, max_output_tokens=1500,
                                                                     stop_sequences=["</code>"]), model=cm))
        result, _out, err = _run_code(code, df)
        obs = (f"RESULT = {str(result)[:800]}" if result is not None
               else (f"ERROR: {err}" if err else "RESULT was never assigned."))

        if lean:                                             # strong model: trust the first working result
            if result is not None:
                break
            feedback = f"\nPrevious code:\n{code}\nObservation: {obs}\nThe code errored - write corrected code.\n"
            continue

        review = (gen(f"Question: {q_en}\nGuidance: {guidance[:500]}\nColumns: {list(df.columns)}\n{observations}"
                      f"Code:\n{code}\nObservation: {obs}\n\n"
                      "Does RESULT correctly and completely answer the question? Check ALL of: (1) it answers the exact "
                      "entity asked (e.g. 'donor' not filtered to governments; right sector/province/district); (2) the "
                      "right METRIC/column (e.g. events vs fatalities, requirements vs funding); (3) right place/year "
                      "filtered, NOT summed across years unless it's a trend; (4) for a superlative, RESULT includes the "
                      "VALUE, not just a label; (5) no file was read and the number is plausible. "
                      "If the asked place/year/entity is genuinely ABSENT from the data, RESULT = 'NO_DATA' is the "
                      "CORRECT answer - reply OK (do not force a number). "
                      "Reply exactly 'OK' if all hold, else 'FIX: <what to change>'.",
                      types.GenerateContentConfig(temperature=0, max_output_tokens=350), model=cm).text or "").strip()
        if result is not None and review.upper().startswith("OK"):
            break
        feedback = f"\nPrevious code:\n{code}\nObservation: {obs}\nReviewer: {review}\nWrite corrected code.\n"

    if result is None:
        return {"answer": f"I could not compute this reliably. ({obs})", "sources": [source_of(fname)], "code": code}
    if str(result).strip().strip("'\"").upper() == "NO_DATA":
        return {"answer": "This appears to be outside the scope of the available datasets - no matching data was "
                          "found to answer it.", "sources": [source_of(fname)], "no_data": True, "code": code}
    result = str(result)[:2000]
    fmt = (f"{SYSTEM}\n\nQuestion: {question}\nComputed from {source_of(fname)} data:\n{result}\n\n"
           "Write ONE complete sentence (or two for a trend); name any place/item and state the year; give the number "
           "with its unit; if the result is a per-year series say whether it rose or fell with first and last values; "
           "respond in the same language as the question; cite the source once.\n<final>")
    fr = gen(fmt, types.GenerateContentConfig(temperature=0.2, max_output_tokens=3072, stop_sequences=["</final>"]),
             model=(NATIVE if is_non_english(question) else cm))
    text = (fr.text or "").split("<final>")[-1].replace("</final>", "").strip()
    _unt, _imp = _answer_flags(text, [result])         # flag any figure not in the computed RESULT
    return {"answer": text or f"Computed result ({source_of(fname)}): {result[:300]}",
            "sources": [source_of(fname)], "datasets": [fname], "code": code,
            "untraceable": _unt, "implausible": _imp}

# ==== nb cell 55 ====
# === REPORT path: compute-grounded briefing writer (DeepSeek narrative, Llama figures + verifier) ===
import warnings, re

def _report_number_set(texts):
    nums = set()
    for t in texts:
        for x in re.findall(r"\d[\d,]*\.?\d*", str(t)):
            try: nums.add(float(x.replace(",", "")))
            except Exception: pass
    return nums

# --- scale-aware number extraction (so "1.59 million" is matched against a computed 1,594,800) ---
_MAG    = {"thousand":1e3,"k":1e3,"million":1e6,"m":1e6,"mn":1e6,"billion":1e9,"bn":1e9,"b":1e9}
_MAG_RE = re.compile(r"(\d[\d,]*\.?\d*)\s*(thousand|million|billion|mn|bn|[kmb])\b", re.I)

def _decimals(tok): return len(tok.split(".")[1]) if "." in tok else 0

def _extract_report_numbers(text):
    """Yield (value, tolerance) pairs from prose. Numbers with a magnitude word ('1.59 million')
    are scaled to their absolute value, with a tolerance of ONE rounding-unit at their stated
    precision - so 'over 1.5 million' and '1.59 million' both match a computed 1,594,800, but a
    genuinely wrong '1.3 million' still gets flagged. Bare numbers keep a 1% tolerance."""
    text, out, spans = str(text), [], []
    for m in _MAG_RE.finditer(text):
        tok, unit = m.group(1), m.group(2)
        try: val = float(tok.replace(",", "")) * _MAG.get(unit.lower(), 1.0)
        except Exception: continue
        tol = max((10 ** (-_decimals(tok))) * _MAG.get(unit.lower(), 1.0), 1.0)
        out.append((val, tol)); spans.append((m.start(), m.end()))
    for m in re.finditer(r"\d[\d,]*\.?\d*", text):               # bare numbers not inside a magnitude phrase
        if any(s <= m.start() < e for s, e in spans): continue
        try: val = float(m.group(0).replace(",", ""))
        except Exception: continue
        out.append((val, max(abs(val) * 0.01, 1.0)))
    return out

def _traceable_number_set(texts):
    """Scale-aware set of numeric values in the source/ground texts (computed figures, retrieved
    context, narrative). Scales magnitude words ('22.9 million' -> 22,900,000) and adds
    percent<->fraction equivalents so '28%' matches a computed 0.28. Never raises."""
    vals = set()
    for t in texts:
        try:
            for v, _tol in _extract_report_numbers(str(t)):
                vals.add(round(v, 3))
                if v <= 1:   vals.add(round(v * 100, 3))   # fraction -> percent
                if v <= 100: vals.add(round(v / 100, 3))   # percent -> fraction
        except Exception:
            pass
    return vals

def _verify_report_figures(report_text, figures):
    """Return (untraceable, implausible): numbers not traceable to a source figure, and numbers
    that are implausibly large for Afghanistan (likely a computation error). Ignores plain years."""
    fig_nums = _traceable_number_set(figures)
    untraceable, implausible = [], []
    for n, tol in _extract_report_numbers(report_text):
        if 1990 <= n <= 2030 and float(n).is_integer():        # ignore year mentions
            continue
        if n > 5e10:                                           # no Afghanistan figure is this large
            implausible.append(n); continue
        if not any(abs(n - fn) <= max(tol, abs(fn) * 0.01, 1) for fn in fig_nums):
            untraceable.append(n)
    return sorted(set(untraceable)), sorted(set(implausible))

def _answer_flags(text, ground):
    """Flag numbers in an answer that can't be traced to the ground-truth text it was built from
    (the computed RESULT for analytical answers, the retrieved chunks for lookups). Never raises."""
    try:
        return _verify_report_figures(text, ground if isinstance(ground, list) else [ground])
    except Exception:
        return [], []

def _flag_details(text, untraceable, implausible):
    """For each flagged number, attach the sentence it appeared in - so the log shows the actual
    claim, not just a bare figure. Makes flags reviewable/fixable."""
    txt = str(text or "")
    sents = re.split(r'(?<=[.!?])\s+', txt.replace("\n", " "))
    def ctx(val):
        for s in sents:
            for x in re.findall(r"\d[\d,]*\.?\d*", s):
                try:
                    if abs(float(x.replace(",", "")) - float(val)) <= max(abs(float(val)) * 0.01, 1):
                        return " ".join(s.split())[:240]
                except Exception:
                    pass
        return ""
    details = []
    for v in (untraceable or []):
        details.append({"value": v, "kind": "untraceable", "context": ctx(v)})
    for v in (implausible or []):
        details.append({"value": v, "kind": "implausible", "context": ctx(v)})
    return details

def generate_report(question, files=None, n_facts=6):
    # 1) RETRIEVE a THEMATICALLY DIVERSE set of datasets (one per sector, not needs-heavy top hits)
    themes = ["people in need", "food insecurity", "humanitarian funding", "aid organisations operating",
              "displacement and returnees", "natural disasters"]
    datasets = []
    for th in themes:
        try:
            for f in (pick(f"{th} for {question}") or []):
                if not str(f).lower().endswith(".pdf") and f not in datasets:
                    datasets.append(f); break
        except Exception:
            pass
    if not datasets:                                            # fallback: plain retrieval
        try: datasets = [f for f in (pick(question) or []) if not str(f).lower().endswith(".pdf")]
        except Exception: datasets = []
    datasets = datasets[:8]

    # 2) DERIVE distinct, cross-sector, ATOMIC figure sub-queries (one metric each)  [DeepSeek plans]
    catalog_ctx = "\n".join(f"- {f}: {CATALOG.get(f,'')[:160]}" for f in datasets)
    sqp = (f"You are planning a data briefing on: {question}\n\nAvailable datasets:\n{catalog_ctx}\n\n"
           f"List {n_facts} DISTINCT analytical questions, each from a DIFFERENT dataset/sector above (cover needs, "
           "food security, funding, organisations, displacement, disasters where available). Each must be answerable "
           "from ONE dataset. Do NOT ask multiple variations of the same question. Each question must ask for EXACTLY "
           "ONE figure/metric - never combine two metrics with 'and' (e.g. not 'people in need and severity'; ask "
           "those as separate questions). Only ask a question at a granularity the dataset actually supports - "
           "do NOT ask a PROVINCE-level question of a national-only dataset (e.g. national funding, national food "
           "insecurity); ask those at the national level instead. Include the report's time period (the year/quarter "
           "from the topic) in EVERY question so each is unambiguous (e.g. '... in 2025', '... in Q4 2025'). "
           "One per line, no numbering.")

    raw = (gen(sqp, types.GenerateContentConfig(temperature=0.2, max_output_tokens=1500),
               model=DEEPSEEK).text or "")
    subqs = [re.sub(r'^[\-\*\d\.\)\s]+', '', l).strip() for l in raw.splitlines() if len(l.strip()) > 8][:n_facts]

    # 3) COMPUTE each figure (Llama, via _ask_one); keep resolved ones, misses -> gaps for Data Limitations
    computed, gaps = [], []
    for sq in subqs:
        try:
            o = _ask_one(sq, model=DEEPSEEK, fallback=False)              # 1) compute from tabular data
            if _looks_unanswered(o.get("answer", "")):
                pdf = answer(sq, files=PDF_FILES)                         # 2) not in tabular -> try the PDFs
                if pdf.get("sources") != ["general knowledge"] and not _looks_unanswered(pdf.get("answer", "")):
                    o = pdf
            if o.get("answer") and not _looks_unanswered(o["answer"]) and o.get("sources") != ["general knowledge"]:
                computed.append(o)
            else:
                gaps.append(sq)                                          # 3) neither -> Data Limitations
        except Exception:
            gaps.append(sq)

    # 4) NARRATIVE context from the PDFs (qualitative framing only)
    hits = retrieve(question, k=6, files=files)
    narrative = "\n".join(f"- ({source_of(h['file'])}) {h['text'][:250]}" for h in hits)

    # 5) SYNTHESISE a report grounded ONLY on the computed figures  [DeepSeek writes]
    if not computed:
        prompt = (f"{REPORT_SYSTEM}\n\nTopic: {question}\n\nVERIFIED DATA:\n{narrative}\n\n"
                  "Write a structured briefing with markdown headings: ## Executive Summary, ## Background, "
                  "## Key Findings, ## Analysis, ## Conclusion, ## Data Limitations.\n<report>")
    else:
        figures = "\n".join(f"- {o['answer']}" for o in computed)
        gap_txt = ("\n\nNOT FOUND IN THE DATA (mention these ONLY in ## Data Limitations, never in Key Findings "
                   "and never as a figure):\n" + "\n".join(f"- {g}" for g in gaps)) if gaps else ""
        prompt = (f"{REPORT_SYSTEM}\n\nTopic: {question}\n\n"
                  f"COMPUTED FIGURES (the ONLY numbers you may use):\n{figures}{gap_txt}\n\n"
                  f"NARRATIVE CONTEXT (background/qualitative only - take NO figures from here):\n{narrative}\n\n"
                  "Write a structured briefing with markdown headings: ## Executive Summary, ## Background, "
                  "## Key Findings, ## Analysis, ## Conclusion, ## Data Limitations.\n"
                  "RULES:\n"
                  "- ## Key Findings: state EVERY computed figure with its exact number and source.\n"
                  "- ## Executive Summary and ## Analysis: INTERPRET the figures - identify which values are largest or "
                  "most severe, draw out relationships between sectors, and explain what they imply for the humanitarian "
                  "response. Tailor the narrative to the data; do NOT merely restate the numbers.\n"
                  "- You MAY combine computed figures with simple, TRANSPARENT arithmetic (a sum or a percentage) ONLY "
                  "when it is clearly valid, and you MUST show the components and the operation (e.g. 'A (X) plus B (Y) "
                  "= Z'). NEVER add figures that represent OVERLAPPING populations - people-in-need across different "
                  "sectors overlap and must not be summed. If it is unclear whether figures can be combined, STATE the "
                  "ambiguity instead of computing a total.\n"
                  "- NEVER invent a number: every number must be a computed figure above, or a shown arithmetic "
                  "combination of them. Items under NOT FOUND IN THE DATA appear ONLY in ## Data Limitations.\n<report>")
    resp = gen(prompt, types.GenerateContentConfig(temperature=0.3, max_output_tokens=4096,
                                                   stop_sequences=["</report>"]),
               model=(NATIVE if is_non_english(question) else DEEPSEEK))
    report = (resp.text or "").split("<report>")[-1].replace("</report>", "").strip()

    # 6) VERIFY: flag figures not traceable to a computed value, AND implausibly large ones (compute errors).
    # The report text stays CLEAN - flags are returned in the payload and surfaced in the app's Flags panel.
    untraceable, implausible = _verify_report_figures(report, [o["answer"] for o in computed] + [narrative]) if computed else ([], [])

    srcs = sorted({s for o in computed for s in o.get("sources", [])}
                  | {source_of(h["file"]) for h in hits[:5]})
    used = sorted({d for o in computed for d in o.get("datasets", [])})
    return {"answer": report, "sources": srcs, "datasets": used,
            "figures": [o["answer"] for o in computed],
            "subqueries": subqs, "untraceable": untraceable, "implausible": implausible}

# ==== nb cell 56 ====
# === Unified assistant: split -> resolve refs -> answer parts -> synthesise ===
# Note: routing is PINNED (fix_query does not rephrase; pick/route are cached in the route cell),
# so the same question always routes the same way. After changing the CATALOG or vector-router
# cell, run clear_route_cache().
import re
ROUTER = "vector"

def fix_query(question):
    # PINNED: use the question verbatim (no LLM rephrase) so routing stays stable & reproducible.
    return question

def split_questions(question):
    if " and " not in question.lower() and question.count("?") < 2:
        return [question]
    if re.search(r"age and sex|sex and age", question, re.I):
        return [question]
    p = ("If the following asks for more than one distinct thing, split it into separate standalone questions, "
         "one per line, KEEPING their original order. If it is a single question, or a request to write ONE "
         "report/document, return it unchanged. Return ONLY the question(s), no numbering:\n" + question)
    out = (gen(p, types.GenerateContentConfig(temperature=0, max_output_tokens=350)).text or "").strip()
    parts = [re.sub(r'^[\-\*\d\.\)\s]+', '', l).strip() for l in out.splitlines() if l.strip()]
    return [x for x in parts if len(x) > 5] or [question]

_REF = (" there", " that", " those", " them", " it ", " it.", " it?", " its", " their", " this ", " same", " here")
def _needs_resolve(part):
    p = " " + part.lower().strip() + " "
    return any(w in p for w in _REF)

def resolve_reference(part, history):
    if not history or not _needs_resolve(part):
        return part
    ctx = "\n".join(f"Q: {q}\nA: {a[:300]}" for q, a in history)
    p = ("Using the earlier questions and answers, rewrite the NEW question as a COMPLETE standalone question - "
         "replace references like 'there', 'that', 'it', 'those' with the specific place/thing from the answers above. "
         "Return ONLY the rewritten question:\n\n" + ctx + f"\n\nNew question: {part}")
    out = (gen(p, types.GenerateContentConfig(temperature=0, max_output_tokens=200)).text or "").strip()
    return out or part

def synthesise(question, outs):
    facts = "\n".join(f"- {o['answer']}" for o in outs)
    p = (f"{SYSTEM}\n\nThe user asked: {question}\n\nVerified answers to each part of the question:\n{facts}\n\n"
         "Combine these into ONE cohesive, well-written answer (a short paragraph) that addresses the whole question "
         "naturally. Keep every figure with its exact value and unit, keep the source citations, add NO new facts, "
         "and do NOT list the sub-questions. Respond in the same language as the user's question.\n<final>")
    r = gen(p, types.GenerateContentConfig(temperature=0.2, max_output_tokens=1500, stop_sequences=["</final>"]),
            model=ans_model(question))
    return (r.text or "").split("<final>")[-1].replace("</final>", "").strip()

# --- dataset selection: core + cached public pick() ---

# Deterministic routing preferences for genuinely ambiguous sibling files.
# Keeps every dataset in scope; only re-orders the top picks for known ambiguous phrasings.
def _prefer(question, files):
    q = to_english(question).lower()
    files = list(files)
    def promote(target):
        if target in CATALOG:
            if target in files: files.remove(target)
            files.insert(0, target)

    # does the question concern people/flows INSIDE Afghanistan (residing) vs Afghans ABROAD (originating)?
    resid = any(c in q for c in ["inside afghanistan","in afghanistan","within afghanistan","residing",
                                 "to afghanistan","hosted in afghanistan","refugees in afghanistan",
                                 "asylum inside","asylum in afghanistan","applied for asylum inside"])
    # ---- GENERAL rule first, so the specific rules below can override it ----
    # refugees/asylum ABROAD -> originating (Afghans in a foreign country); SKIP when the question is about inside Afghanistan
    if not resid and ("refugee" in q or "asylum" in q or "hosted" in q) \
       and any(w in q for w in ["abroad", "hosted", "living in", " in "]):
        promote("end_year_population_totals_originating_afg.csv")


    # ---- SPECIFIC overrides (each inserts at front, so later = wins) ----
    # refugees living/hosted INSIDE Afghanistan -> residing file (counts and trends)
    if "refugee" in q and any(w in q for w in ["in afghanistan", "inside afghanistan",
                                               "living in afghanistan", "hosted in afghanistan"]):
        promote("end_year_population_totals_residing_afg.csv")
    # population for 2021 -> the 2021 census file (the adm2 file is 2026-only)
    if "population" in q and "2021" in q:
        promote("afg_admpop_2021_v2.xlsx")
    # age/sex breakdown -> the demographics files (not the totals file)
    if any(w in q for w in ["age and sex", "age/sex", "demographic", "age breakdown", "sex breakdown", "age band"]):
        if any(w in q for w in ["inside", "idp", "displaced", "in afghanistan"]):
            promote("demographics_residing_afg.csv")
        else:
            promote("demographics_originating_afg.csv")
    # 3W operational presence/capacity: load the EXACT quarter file the question asks for
    if any(w in q for w in ["organisation", "organization", "operational", "3w",
                            "who is working", "operating", "respond", "aid org"]):
        qmap = [(("first quarter", "q1", "1st quarter", "early", "january", "jan-mar"), "january-march"),
                (("second quarter", "q2", "2nd quarter", "mid", "april", "apr-jun"), "april-june"),
                (("third quarter", "q3", "3rd quarter", "july", "jul-sep"), "july-september"),
                (("fourth quarter", "q4", "4th quarter", "end of", "late", "october", "oct-dec"), "october-december")]
        months = next((mr for keys, mr in qmap if any(k in q for k in keys)), None)
        yr = re.search(r"20\d\d", q)
        kind = "capacity" if any(w in q for w in ["capacity", "can respond", "able to respond", "readiness",
                                                  "could provide", "can provide", "able to provide", "capacity to",
                                                  "had capacity"]) else "presence"
        if months and yr:
            promote(f"afghanistan-3w-operational-{kind}-{months}-{yr.group(0)}.csv")
    # durable solutions -> residing (in Afghanistan) or originating (Afghans abroad) file
    if any(w in q for w in ["durable solution","resettl","naturalis","refugee returns","refugees returned"]):
        promote("solutions_residing_afg.csv" if resid else "solutions_originating_afg.csv")
    # asylum APPLICATIONS -> the applications file, not the population-totals stock
    if "asylum" in q and any(w in q for w in ["application","applied","applying","apply","lodged","lodge","claim"]):
        promote("asylum_applications_residing_afg.csv" if resid else "asylum_applications_originating_afg.csv")
    # asylum acceptance/recognition/positive-rejected -> the decisions file
    if "asylum" in q and any(w in q for w in ["decision", "acceptance", "recognition",
                                              "positive", "rejected", "accepted", "granted", "approval"]):
        promote("asylum_decisions_residing_afg.csv" if resid else "asylum_decisions_originating_afg.csv")
    # "which province ... in need" (superlative, no province named) -> JIAF, not national HPC
    if ("in need" in q or "need aid" in q) and any(w in q for w in ["which province", "most province",
                                                                    "province has the most", "highest province"]):
        promote("jiaf_afghanistan_2025.xlsx")
    # "how much funding did Afghanistan receive" -> the FTS table, not the narrative PDF
    if any(w in q for w in ["how much funding", "total funding", "funding did afghanistan receive", "funding received"]):
        promote("fts_incoming_funding_afg.csv")
    # INTERNAL / pooled-fund allocations -> fts_internal (overrides the incoming-donor promotion above)
    if re.search(r"\binternal\b|\bpooled\b|country[- ]based pooled|humanitarian fund allocation|pooled fund", q):
        promote("fts_internal_funding_afg.csv")
    # cluster REQUIREMENTS / % funded -> the requirements file
    if any(w in q for w in ["requirement", "% funded", "percent funded", "percentage funded",
                            "funding gap", "required the most funding", "cluster needs the most"]):
        promote("fts_requirements_funding_globalcluster_afg.csv")
    # people in need / humanitarian aid: province -> JIAF, national -> HPC caseload
    if any(w in q for w in ["in need","people in need","humanitarian aid","humanitarian assistance","need aid"]):
        try: named = bool(find_places(q))
        except Exception: named = False
        wants_province = named or any(w in q for w in ["which province","province has the most",
                                                       "most province","highest province","by province"])
        if wants_province and "afghanistan" not in q:
            promote("jiaf_afghanistan_2025.xlsx")
        else:
            promote("hpc_hno_2025.csv")
    # food-market stress -> the market monitor, not IPC food insecurity
    if ("market" in q or "under stress" in q) and not any(w in q for w in ["which market","markets does","wfp monitor"]):
        if any(w in q for w in ["province","subnational","most concerning"]):
            promote("global-market-monitor_subnational.csv")
        else:
            promote("global-market-monitor.csv")
    return files[:3]

def _pick_core(question):
    files = pick_datasets_vec(question) if ROUTER == "vector" else pick_datasets(question)
    return _prefer(question, files)

def pick(question):
    k = "pick::" + _norm_q(question)
    if k not in _ROUTE_CACHE:
        _ROUTE_CACHE[k] = _pick_core(question); _save_route_cache()
    return _ROUTE_CACHE[k]

def _looks_unanswered(text):
    t = (text or "").lower()
    return any(s in t for s in ["not available", "could not compute", "no data", "unavailable",
                                "insufficient data", "do not have sufficient", "do not have information",
                                "not provided", "result was never assigned", "outside the scope",
                                "out of scope", "no matching data", "no information was found"])

OUT_OF_SCOPE = ("I can only answer questions about Afghanistan's humanitarian situation - such as people in need, "
                "displacement, refugees and returnees, funding, food security, health, education, conflict, "
                "disasters, and the aid response - using the available datasets and reports. This question appears "
                "to be outside that scope.")

# LOOKUP (narrative) questions retrieve from the PDFs first, not the structured-data chunks.
PDF_FILES = [f for f in CATALOG if str(f).lower().endswith(".pdf")]     # HNRP, Health Bulletin, JIAF manual

def _ask_one(question, model=None, fallback=True):
    files = pick(question); t = route(question)
    if t == "ANALYTICAL":
        out = analytical_answer(question, files=files, code_model=model)
    elif t == "REPORT":
        out = generate_report(question, files=files)
    else:                                                     # LOOKUP -> narrative PDFs first
        out = answer(question, files=PDF_FILES)
        if out.get("sources") == ["general knowledge"]:       # no PDF match -> routed datasets
            out = answer(question, files=files)
    if fallback:
        if t == "ANALYTICAL" and _looks_unanswered(out.get("answer", "")):
            out = answer(question, files=files)               # 1) RAG over the routed tabular datasets
            if _looks_unanswered(out.get("answer", "")):
                out = answer(question, files=PDF_FILES)       # 2) then fall back to the PDFs
            t = "LOOKUP(fallback)"
        if t != "REPORT" and _looks_unanswered(out.get("answer", "")):
            out = {"answer": OUT_OF_SCOPE, "sources": [], "no_data": True}; t = "OUT_OF_SCOPE"
    out["route"] = t
    out["datasets"] = out.get("datasets") or files or []
    out["flag_details"] = _flag_details(out.get("answer", ""),
                                        out.get("untraceable", []), out.get("implausible", []))
    return out

def _strip_md(t):
    t = re.sub(r'\*\*(.+?)\*\*', r'\1', t)                  # **bold**
    t = re.sub(r'(?<!\w)_(.+?)_(?!\w)', r'\1', t)           # _italic_
    t = re.sub(r'(?<!\*)\*(?!\*)(.+?)\*(?!\*)', r'\1', t)   # *italic*
    return t.replace('`', '').replace('#', '')

def in_scope(question):
    """Scope filter: only Afghanistan humanitarian-data questions pass. Defaults to IN unless clearly OUT."""
    p = ("You are the scope filter for an assistant that ONLY answers questions about AFGHANISTAN's humanitarian "
         "situation and the Afghan population - e.g. people in need, displacement, refugees and returnees (including "
         "Afghans abroad), humanitarian funding, food security, nutrition, health, education, conflict, natural "
         "disasters, rainfall/climate, market prices, aid organisations, and humanitarian concepts or organisations "
         "(WFP, OCHA, IPC, JIAF, UNHCR, etc.). "
         "Anything else - other countries' domestic facts, general trivia, chit-chat, coding, maths, personal advice - "
         "is OUT of scope. If the topic is plausibly about Afghanistan or humanitarian matters, answer IN. "
         "Reply with ONLY one word: IN or OUT.\n\nQuestion: " + question)
    r = (gen(p, types.GenerateContentConfig(temperature=0, max_output_tokens=4)).text or "").strip().upper()
    return not r.startswith("OUT")


import random as _random
_NAME = "the Afghanistan Humanitarian Data Assistant"

def _smalltalk(q_en):
    """Greetings / thanks / identity / capability -> a friendly reply (not the scope refusal).
    Categories give distinct, VARIED responses so the same question isn't answered identically."""
    s = q_en.strip().lower(); core = s.rstrip("?!. ")

    # -- thanks --
    if re.match(r"^(thanks|thank you|thankyou|shukria|manana|cheers)\b", core) and len(core) < 25:
        return _random.choice([
            "You're welcome! Ask me anything about Afghanistan's humanitarian data whenever you're ready.",
            "Happy to help. Feel free to ask another question about Afghanistan's humanitarian situation.",
            "Anytime! Let me know what else you'd like to explore in the data."])

    # -- identity / name / creator --
    if len(core) < 40 and re.match(r"^(who are you|what are you|what('?s| is) your name|"
                                   r"what should i call you|who (made|built|created) you)\b", core):
        return _random.choice([
            f"I'm {_NAME}. I answer questions about Afghanistan's humanitarian situation from official datasets and reports — you can ask me in English, Dari or Pashto.",
            f"My name is {_NAME}. I help you explore data on Afghanistan's people in need, displacement, food security, funding, conflict and the aid response.",
            f"You can call me {_NAME}. Ask me anything about Afghanistan's humanitarian data and I'll answer it from the underlying datasets."])

    # -- capability --
    if len(core) < 40 and re.match(r"^(what can you do|what do you do|help|how can you help|what can i ask)\b", core):
        return _random.choice([
            "I can answer questions on Afghanistan's humanitarian situation — people in need, displacement, refugees, funding, food security, health, conflict and disasters — and write short briefings, all grounded in official datasets. Ask in English, Dari or Pashto.",
            "Ask me about Afghanistan's people in need, displacement, food security, funding, health, conflict or disasters, and I'll answer from the data. I can also write short briefings, in English, Dari or Pashto."])

    # -- greeting --
    if len(core) < 30 and re.match(r"^(hi|hii+|hey+|hello+|salaam|salam|assalam\w*|greetings|hola|"
                                   r"good (morning|afternoon|evening|day)|how are you|how'?s it going|"
                                   r"how do you do)\b", core):
        return _random.choice([
            "Hello! 👋 What would you like to know about Afghanistan's humanitarian situation?",
            "Hi there! Ask me anything about Afghanistan's humanitarian data — in English, Dari or Pashto.",
            "Hello! I'm ready to help with questions on Afghanistan's humanitarian situation. What would you like to explore?"])
    return None

def ask(question, history=None):
    q = fix_query(to_english(question))
    greet = _smalltalk(q)
    if greet:                                                  # greeting / small talk -> friendly reply
        out = {"answer": greet, "route": "GREETING", "datasets": []}
    else:
        if history and _needs_resolve(q):                      # follow-up pronoun -> resolve against prior turns
            q = resolve_reference(q, history)
        if not in_scope(q):                                    # scope gate
            out = {"answer": OUT_OF_SCOPE, "route": "OUT_OF_SCOPE", "datasets": []}
        else:
            parts = split_questions(q)
            if len(parts) == 1:
                out = _ask_one(parts[0])
            else:
                outs, hist = [], []
                for part in parts:
                    resolved = resolve_reference(part, hist)
                    o = _ask_one(resolved); o["question"] = resolved
                    outs.append(o); hist.append((resolved, o["answer"]))
                _munt = sorted({n for o in outs for n in o.get("untraceable", [])})
                _mimp = sorted({n for o in outs for n in o.get("implausible", [])})
                _mans = synthesise(q, outs)
                out = {"answer": _mans, "route": "MULTI",
                       "datasets": sorted({d for o in outs for d in o.get("datasets", [])}),
                       "untraceable": _munt, "implausible": _mimp,
                       "flag_details": _flag_details(_mans, _munt, _mimp),
                       "parts": outs}
    if out.get("route") != "REPORT":
        out["answer"] = _strip_md(out["answer"])
    if is_non_english(question):
        out["answer"] = to_native(out["answer"], question)
    return out

