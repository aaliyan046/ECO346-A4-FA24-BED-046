# ECO346 — Assignment 4 (Fall 2026, Section B)

**Student Roll Number:** `FA24-BED-046`  
**Language:** Python 3.13 (`geopandas`, `pandas`, `numpy`, `mapclassify`, `matplotlib`, `requests`)  
**Focus District:** $N = 46 \implies k = ((46 - 1) \bmod 126) + 1 = 46 \implies$ **Jhang (`dist_code = 214`, Punjab)**  
*(46th row of `pslm2019_district_codes.csv` — 261 households in file; 258 non-missing)*

---

## Repository Structure

```text
ECO346-A4-FA24-BED-046/
├── code/
│   └── assignment4.py                    # Reads all data directly from course GitHub repo
├── figures/
│   ├── q2_custom_vs_fisher_jenks.svg     # Q2: Custom (zero-isolated) vs. Fisher–Jenks
│   ├── q3_province_vs_district.svg       # Q3: Province vs. district (common scale)
│   └── q5_redesign_dotplot_ci.svg        # Q5: Redesign — dot plot with 95% Wilson CIs
└── README.md
```

Every dataset is read directly from `https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/` inside [`code/assignment4.py`](code/assignment4.py) with no local data copies stored in this repository.

---

## Question 1: District Shares and the Join

A household receives foreign remittances if `hh_inc_remit_for > 0`. The `19` households with missing `hh_inc_remit_for` (out of `19,556` total rows) are dropped before computing survey-weighted shares (`hhweight`).

- **Map units receiving a value:** **`126 / 133`**  
  *(7 unsurveyed units in gray: Gilgit-Baltistan, Azad Jammu and Kashmir, and 5 Balochistan districts — Panjgur, Jhal Magsi, Chagai, Zhob, and Musakhel.)*
- **Districts with fewer than 50 households:** **`7`** *(all in Balochistan, and all have a 0.0% sample share)*:

| `dist_code` | District | Households (`n`) | Weighted Share |
| :---: | :--- | :---: | :---: |
| 428 | Sherani | 26 | 0.0% |
| 405 | Duki | 37 | 0.0% |
| 427 | Shaheed Sikandar Abad | 37 | 0.0% |
| 416 | Lasbela | 43 | 0.0% |
| 415 | Kohlu | 44 | 0.0% |
| 401 | Awaran | 46 | 0.0% |
| 406 | Gwadar | 49 | 0.0% |

- **Districts with a share of exactly zero:** **`43 / 126`** (`34.1%` of surveyed districts).

---

## Question 2: When Quantiles Break Down

### 2.1 Five-Class Quantile Breaks
- **Quintile edges (`np.quantile` at 0, 20, 40, 60, 80, 100%):** **`[0.00%, 0.00%, 0.77%, 3.62%, 9.57%, 37.68%]`**
- **`mapclassify.Quantiles` upper bins:** **`[0.00%, 0.77%, 3.62%, 9.57%, 37.68%]`**
- **Actual counts per bin:** **`[43, 8, 25, 25, 25]`**

**What goes wrong and why:** Because `43` of `126` districts (`34.1%`) are tied at **exact zero**, the 0th and 20th percentiles are both `0.00%`. Equal-count quintiles collapse because ties cannot be split across bins: the lowest class swells to `43` districts while the second shrinks to just `8` (`0.1%–0.77%`), destroying the intended equal-sized grouping.

### 2.2 Side-by-Side Comparison: Custom Classification vs. Fisher–Jenks
Both maps use the identical 5-color sequential palette (`YlGnBu`), shade unsurveyed units in gray labeled *"Not surveyed"*, and highlight all `7` districts with fewer than `50` households using orange triangles and outlines.

| Class | Custom Breaks (zero isolated) | Count | Fisher–Jenks Breaks (`mapclassify`) | Count |
| :---: | :--- | :---: | :--- | :---: |
| 1 | `0.0%` (exactly zero) | 43 | `0.00% – 2.75%` | 71 |
| 2 | `0.1% – 2.5%` | 27 | `2.75% – 8.39%` | 28 |
| 3 | `2.6% – 7.5%` | 26 | `8.39% – 15.84%` | 16 |
| 4 | `7.6% – 15.0%` | 17 | `15.84% – 25.89%` | 6 |
| 5 | `15.1% – 37.7%` | 13 | `25.89% – 37.68%` | 5 |

![Custom Classification vs. Fisher–Jenks Breaks](figures/q2_custom_vs_fisher_jenks.svg)

### 2.3 Written Answer
Isolating exact zero makes a qualitative distinction visible: districts with zero observed recipients differ substantively from districts with small positive inflows. Fisher–Jenks merges all 43 zero districts with 28 positive districts up to 2.75% into a single 71-district bottom class, hiding real low-level remittances (like Jhang’s 1.86%). My custom breaks use round, memorable cutoffs and keep class sizes balanced (43, 27, 26, 17, 13), making policy interpretation much clearer.

---

## Question 3: Province Against District

### 3.1 Weighted Provincial Shares (`pslm_prov`; Islamabad grouped with Punjab)

| Province | Weighted Share | Sample Households | Districts |
| :--- | :---: | :---: | :---: |
| Khyber Pakhtunkhwa (`1`) | **12.7%** | 3,555 | 32 |
| Punjab (incl. Islamabad) (`2`) | **5.6%** | 9,588 | 37 |
| Balochistan (`4`) | **0.4%** | 1,921 | 28 |
| Sindh (`3`) | **0.3%** | 4,473 | 29 |

### 3.2 Side-by-Side Comparison (Common Scale, 0%–40%)
![Province Average vs. District Reality](figures/q3_province_vs_district.svg)

### 3.3 Written Answer
The province map hides extreme within-province inequality by replacing dozens of diverse districts with one average. Punjab appears modestly shaded at 5.6%, yet **Gujrat** reaches 29.1%—over five times the provincial mean—while **Nankana Sahib** is only 0.5%. Likewise, Khyber Pakhtunkhwa’s 12.7% average masks **Hangu** (37.7%) and **Kurram** (36.1%) alongside **Lakki Marwat** (1.8%), showing that foreign-remittance dependence is highly localized, not uniform across provinces.

---

## Question 4: Your Focus District

### 4.1 Key Statistics
- **Focus district:** **Jhang** (`dist_code = 214`, Punjab)
- **Survey-weighted share receiving foreign remittances:** **`1.86%`** *(exact: `1.8605%`; 6 receiving households)*
- **Households in file:** **`261`** *(258 non-missing used in the weighted share; 3 missing `hh_inc_remit_for`)*
- **Fisher–Jenks class (1 = lowest):** **`1`** *(`0.00% – 2.75%`)*
- **Custom class:** **`2`** *(`0.1% – 2.5%`)*

### 4.2 Written Answer
No. A district sample share of zero only means none of the *sampled* households reported foreign remittances—not that zero households in the entire district receive them. Small samples carry wide uncertainty: in Sherani ($n = 26$), 0% is still statistically compatible with up to 12.9% (95% Wilson CI). For Jhang, 1.86% across 258 valid households (six recipients) confirms genuine inflows, even though Fisher–Jenks groups it with 0% districts in Class 1.

---

## Question 5: Critique and Redesign

### Three Weaknesses of the Q2 Fisher–Jenks Map (Chapter 7 Checklist)
1. **Classification masks true zeros:** Class 1 (`0.00%–2.75%`) lumps 43 zero-share districts together with 28 positive districts (including Jhang at 1.86%), erasing a key economic threshold.
2. **Hidden sample-size uncertainty:** District samples vary more than twenty-sevenfold (`n = 26` in Sherani to `n = 706` in Lahore), yet the choropleth encodes point estimates identically with no confidence intervals.
3. **Area-perception bias:** Large, sparsely populated Balochistan districts dominate visual area, while small, densely populated remittance hotspots (Gujrat, Hangu, Kurram, Sialkot) occupy tiny polygons.

### Redesigned Figure
![Redesign: All 126 Districts Dot Plot With 95% Wilson CIs](figures/q5_redesign_dotplot_ci.svg)

### Written Answer
This province-faceted dot plot replaces area shading with exact positions and approximate 95% Wilson confidence intervals (using Kish effective sample size). It reveals three things the Fisher–Jenks map hides: **sampling uncertainty** (Sherani’s 0% spans 0%–20.7%, far wider than Karachi West’s 0%–1.5%), **exact zeros versus small positives** (gray dots vs. blue dots, with Jhang starred in red at 1.9%), and **true ranking within provinces** relative to dashed provincial means, giving every district equal visual weight regardless of land area. What it **gives up** is geographic context: viewers can no longer see spatial clustering across neighboring districts (such as the contiguous remittance belt in northern Punjab and central KP) or instantly locate the seven unsurveyed territories.
