"""
ECO346 - Assignment 4 (Fall 2026), Section B
Roll Number: FA24-BED-046 (N = 46, k = 46 -> Focus district: Jhang [dist_code = 214])
Title: Mapping Foreign Remittances Across Pakistan's Districts (PSLM 2019-20)

All data files are read directly from the course GitHub repository (no local copies).
Output SVG figures are saved to ../figures/.
"""

import io
import warnings
from pathlib import Path

import geopandas as gpd
import mapclassify
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
BASE_URL = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
ROLL_N = 46
K_FOCUS = ((ROLL_N - 1) % 126) + 1  # 46th row (1-based)

SCRIPT_DIR = Path(__file__).resolve().parent
FIG_DIR = SCRIPT_DIR.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.6,
    "svg.fonttype": "none",
})

PAK_CRS = "EPSG:32642"  # WGS 84 / UTM Zone 42N (centered on Pakistan)
NOT_SURVEYED_COLOR = "#d0d0d0"
BORDER_COLOR = "#4a4a4a"
BORDER_LW = 0.35
SMALL_N_COLOR = "#d95f02"  # colorblind-safe orange marker for n < 50

PROV_LABELS = {
    1: "Khyber Pakhtunkhwa",
    2: "Punjab (incl. Islamabad)",
    3: "Sindh",
    4: "Balochistan",
}

# Discrete 5-color YlGnBu palette (identical for both Q2 maps)
PALETTE_5 = ["#f0f9e8", "#bae4bc", "#7bccc4", "#43a2ca", "#0868ac"]
# Actually distinct light-neutral gray-cream for 0% or YlGnBu discrete: use classic 5-step YlGnBu
PALETTE_5 = ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"]


def fetch_bytes(rel_path: str) -> bytes:
    """Download a file directly from the course repository into memory."""
    url = BASE_URL + rel_path
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()
    return resp.content


def wilson_ci_pct(k: float, n: float, z: float = 1.959964):
    """Wilson score 95% confidence interval (returns lower%, upper%)."""
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n)) / n)) / denom
    return max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half))


def style_map_ax(ax, gdf):
    minx, miny, maxx, maxy = gdf.total_bounds
    dx = (maxx - minx) * 0.03
    dy = (maxy - miny) * 0.03
    ax.set_xlim(minx - dx, maxx + dx)
    ax.set_ylim(miny - dy, maxy + dy)
    ax.set_aspect("equal")
    ax.set_axis_off()


# ---------------------------------------------------------------------------
# Load Data Directly From Course Repository
# ---------------------------------------------------------------------------
print("=" * 72)
print("ECO346 ASSIGNMENT 4 | FA24-BED-046 | PYTHON")
print("=" * 72)

dist_codes = pd.read_csv(io.BytesIO(fetch_bytes("geo/pslm2019_district_codes.csv")))
focus_row = dist_codes.iloc[K_FOCUS - 1]
FOCUS_CODE = int(focus_row["dist_code"])
FOCUS_NAME = focus_row["pslm_name"].title()
print(f"\n[Focus District] N = {ROLL_N}, k = ((46 - 1) mod 126) + 1 = {K_FOCUS}")
print(f"  46th row of pslm2019_district_codes.csv: dist_code = {FOCUS_CODE}, "
      f"name = {FOCUS_NAME}, n_households = {int(focus_row['n_households'])}")

pslm = pd.read_csv(io.BytesIO(fetch_bytes("pslm_hh_subset.csv")))
pak = gpd.read_file(io.BytesIO(fetch_bytes("geo/pak_districts_pslm2019.gpkg")))


# ---------------------------------------------------------------------------
# Question 1: District Shares and the Join
# ---------------------------------------------------------------------------
print("\n" + "-" * 72)
print("QUESTION 1: District shares and the join")
print("-" * 72)

n_hh_total_file = len(pslm)
n_missing_remit = int(pslm["hh_inc_remit_for"].isna().sum())
valid = pslm.dropna(subset=["hh_inc_remit_for"]).copy()
valid["receives_for"] = (valid["hh_inc_remit_for"] > 0).astype(float)

# Count households in the file (total rows per district) and valid households
hh_counts = pslm.groupby("dist_code")["hhid"].count().rename("n_hh_file").reset_index()

dist_stats = valid.groupby("dist_code").apply(
    lambda g: pd.Series({
        "n_hh_valid": len(g),
        "n_recv": int(g["receives_for"].sum()),
        "w_total": g["hhweight"].sum(),
        "share_pct": 100.0 * np.sum(g["receives_for"] * g["hhweight"]) / np.sum(g["hhweight"]),
        # Kish effective sample size for survey-weighted CI display
        "n_eff": (np.sum(g["hhweight"]) ** 2) / np.sum(g["hhweight"] ** 2),
    }),
    include_groups=False,
).reset_index()

dist_stats = dist_stats.merge(hh_counts, on="dist_code", how="left")
dist_stats = dist_stats.merge(dist_codes[["dist_code", "pslm_name"]], on="dist_code", how="left")

# Join to map on dist_code
pak_joined = pak.merge(dist_stats, on="dist_code", how="left")
pak_proj = pak_joined.to_crs(PAK_CRS)

n_map_total = len(pak_joined)
n_map_matched = int(pak_joined["share_pct"].notna().sum())
n_lt50 = int((dist_stats["n_hh_file"] < 50).sum())
n_zero = int((dist_stats["share_pct"] == 0.0).sum())

print(f"Total households in PSLM file: {n_hh_total_file} (missing hh_inc_remit_for dropped: {n_missing_remit})")
print(f"Map units total: {n_map_total} | Map units receiving a value: {n_map_matched}")
print(f"Unsurveyed map units ({n_map_total - n_map_matched}):",
      pak_joined.loc[pak_joined["share_pct"].isna(), "district"].tolist())
print(f"Districts with fewer than 50 households: {n_lt50}")
print(dist_stats.loc[dist_stats["n_hh_file"] < 50,
                     ["dist_code", "pslm_name", "n_hh_file", "n_recv", "share_pct"]]
      .sort_values("n_hh_file").to_string(index=False))
print(f"Districts with share == 0%: {n_zero} / {len(dist_stats)} ({100*n_zero/len(dist_stats):.1f}%)")


# ---------------------------------------------------------------------------
# Question 2: When Quantiles Break Down
# ---------------------------------------------------------------------------
print("\n" + "-" * 72)
print("QUESTION 2: When quantiles break down")
print("-" * 72)

vals = dist_stats["share_pct"].to_numpy()
q_edges = np.quantile(vals, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
q5 = mapclassify.Quantiles(vals, k=5)
print("5-class Quantile edges (np.quantile 0, 20, 40, 60, 80, 100%):", [round(x, 2) for x in q_edges])
print("5-class Quantile upper bins (mapclassify):", [round(x, 2) for x in q5.bins])
print("5-class Quantile counts per class:", q5.counts.tolist())

# Custom 5-class classification: isolate 0% as its own class, meaningful round cutoffs for positives
custom_breaks = [0.0, 2.5, 7.5, 15.0, float(np.ceil(vals.max()))]


def assign_custom_class(v):
    if pd.isna(v):
        return np.nan
    if v == 0.0:
        return 0
    elif v <= 2.5:
        return 1
    elif v <= 7.5:
        return 2
    elif v <= 15.0:
        return 3
    else:
        return 4


pak_proj["custom_cls"] = pak_proj["share_pct"].apply(assign_custom_class)
custom_labels = [
    "0.0% (exactly zero)",
    "0.1% – 2.5%",
    "2.6% – 7.5%",
    "7.6% – 15.0%",
    f"15.1% – {vals.max():.1f}%",
]
custom_counts = [int((pak_proj["custom_cls"] == c).sum()) for c in range(5)]
print("\nCustom 5-class breaks: [0.0 (exact zero), 2.5, 7.5, 15.0, "
      f"{vals.max():.2f}]")
print("Custom class counts:", dict(zip(custom_labels, custom_counts)))

# Fisher-Jenks 5-class classification
fj5 = mapclassify.FisherJenks(vals, k=5)
fj_bins = fj5.bins
fj_map_vals = pak_proj["share_pct"].dropna().to_numpy()
pak_proj["fj_cls"] = np.nan
pak_proj.loc[pak_proj["share_pct"].notna(), "fj_cls"] = fj5.find_bin(fj_map_vals)
fj_labels = [
    f"0.0% – {fj_bins[0]:.2f}%",
    f"{fj_bins[0]:.2f}% – {fj_bins[1]:.2f}%",
    f"{fj_bins[1]:.2f}% – {fj_bins[2]:.2f}%",
    f"{fj_bins[2]:.2f}% – {fj_bins[3]:.2f}%",
    f"{fj_bins[3]:.2f}% – {fj_bins[4]:.2f}%",
]
fj_counts = [int((pak_proj["fj_cls"] == c).sum()) for c in range(5)]
print("\nFisher-Jenks 5-class upper breaks:", [round(x, 2) for x in fj_bins])
print("Fisher-Jenks full intervals:", fj_labels)
print("Fisher-Jenks class counts:", dict(zip(fj_labels, fj_counts)))

# Side-by-side Q2 figure with identical 5-color palette, "not surveyed" gray, and n < 50 markers
small_n = pak_proj.loc[pak_proj["n_hh_file"] < 50].copy()
small_pts = small_n.geometry.representative_point()

fig, axes = plt.subplots(1, 2, figsize=(13.8, 7.4), dpi=150)
fig.patch.set_facecolor("white")

panels = [
    (axes[0], "custom_cls", custom_labels, custom_counts,
     "Custom Classification\n(zero isolated as its own class)"),
    (axes[1], "fj_cls", fj_labels, fj_counts,
     "Fisher–Jenks Optimal Breaks\n(5 classes, minimum within-class variance)"),
]

for ax, col, labels, counts, title in panels:
    # Unsurveyed areas
    pak_proj.loc[pak_proj[col].isna()].plot(
        ax=ax, color=NOT_SURVEYED_COLOR, edgecolor="#666666", linewidth=0.35, zorder=1
    )
    # Discrete classes
    for c_idx in range(5):
        sub = pak_proj.loc[pak_proj[col] == c_idx]
        if len(sub) > 0:
            sub.plot(ax=ax, color=PALETTE_5[c_idx], edgecolor=BORDER_COLOR,
                     linewidth=BORDER_LW, zorder=2)
    # Mark districts with < 50 households (distinct triangle markers + thin highlight outline)
    small_n.boundary.plot(ax=ax, color=SMALL_N_COLOR, linewidth=0.95, zorder=3)
    ax.scatter(small_pts.x, small_pts.y, marker="^", s=46,
               facecolor=SMALL_N_COLOR, edgecolor="white", linewidth=0.55, zorder=4)
    style_map_ax(ax, pak_proj)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8, color="#1a1a1a")

    # Individual class legend underneath each map
    handles = [
        mpatches.Patch(facecolor=PALETTE_5[i], edgecolor="#555555", linewidth=0.45,
                       label=f"{labels[i]}  (n = {counts[i]})")
        for i in range(5)
    ]
    handles.append(
        mpatches.Patch(facecolor=NOT_SURVEYED_COLOR, edgecolor="#666666", linewidth=0.45,
                       label="Not surveyed (n = 7)")
    )
    handles.append(
        Line2D([0], [0], marker="^", color=SMALL_N_COLOR, linestyle="none",
               markerfacecolor=SMALL_N_COLOR, markeredgecolor="white", markersize=7.8,
               label="Fewer than 50 households (n = 7)")
    )
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.25),
              ncol=2, frameon=True, facecolor="#fafafa", edgecolor="#dddddd",
              fontsize=7.7, title="Share of households (%)", title_fontsize=8.1)

fig.suptitle("Households Receiving Foreign Remittances by District, Pakistan (2019–20)",
             fontsize=14, fontweight="bold", y=0.96, color="#1a1a1a")
fig.text(0.5, 0.915,
         "Source: PSLM 2019–20 (survey-weighted; hh_inc_remit_for > 0) | "
         "Projection: UTM Zone 42N (EPSG:32642)",
         ha="center", fontsize=8.9, color="#555555")
fig.text(0.5, 0.015,
         "Orange triangles & outlines mark the 7 Balochistan districts with n < 50 households "
         "(Sherani, Duki, Shaheed Sikandar Abad, Lasbela, Kohlu, Awaran, Gwadar). "
         "All 7 have a 0.0% sample share.",
         ha="center", fontsize=7.6, color="#666666")

fig.subplots_adjust(left=0.03, right=0.97, top=0.835, bottom=0.22, wspace=0.06)
fig.savefig(FIG_DIR / "q2_custom_vs_fisher_jenks.svg", format="svg")
plt.close(fig)
print("Saved: figures/q2_custom_vs_fisher_jenks.svg")


# ---------------------------------------------------------------------------
# Question 3: Province Against District (Common Continuous Color Scale)
# ---------------------------------------------------------------------------
print("\n" + "-" * 72)
print("QUESTION 3: Province against district")
print("-" * 72)

prov_lookup = pak[["dist_code", "pslm_prov"]].dropna(subset=["dist_code"]).drop_duplicates()
valid_p = valid.merge(prov_lookup, on="dist_code", how="left")
prov_stats = valid_p.groupby("pslm_prov").apply(
    lambda g: pd.Series({
        "n_hh": len(g),
        "n_dist": g["dist_code"].nunique(),
        "share_pct": 100.0 * np.sum(g["receives_for"] * g["hhweight"]) / np.sum(g["hhweight"]),
    }),
    include_groups=False,
).reset_index()
prov_stats["prov_label"] = prov_stats["pslm_prov"].astype(int).map(PROV_LABELS)
print("Weighted provincial shares (Islamabad grouped with Punjab via pslm_prov):")
for _, r in prov_stats.sort_values("pslm_prov").iterrows():
    print(f"  {r['prov_label']:25s}: {r['share_pct']:.1f}%  (exact {r['share_pct']:.3f}%, "
          f"n_hh = {int(r['n_hh'])}, n_dist = {int(r['n_dist'])})")

# Dissolve districts into pslm_prov polygons (keep unsurveyed separate in gray)
pak_surveyed_proj = pak_proj.loc[pak_proj["pslm_prov"].notna()].copy()
pak_unsurveyed_proj = pak_proj.loc[pak_proj["pslm_prov"].isna()].copy()
prov_geom = pak_surveyed_proj.dissolve(by="pslm_prov").reset_index()[["pslm_prov", "geometry"]]
prov_geom = prov_geom.merge(prov_stats[["pslm_prov", "prov_label", "share_pct"]], on="pslm_prov", how="left")

# Common continuous color scale for BOTH maps
cmap_cont = plt.get_cmap("YlGnBu")
vmax_p3 = float(np.ceil(vals.max() / 5.0) * 5.0)  # 40%
norm_p3 = mcolors.Normalize(vmin=0.0, vmax=vmax_p3)

fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.8), dpi=150)
fig.patch.set_facecolor("white")

# Province map (left)
ax_p = axes[0]
pak_unsurveyed_proj.plot(ax=ax_p, color=NOT_SURVEYED_COLOR, edgecolor="#666666", linewidth=0.35, zorder=1)
prov_geom.plot(ax=ax_p, column="share_pct", cmap=cmap_cont, norm=norm_p3,
               edgecolor="#333333", linewidth=0.75, zorder=2)
# Direct province labels with exact 1-decimal share
label_offsets = {1: (-0.2e5, 0.3e5), 2: (0.0, -0.1e5), 3: (0.15e5, 0.0), 4: (0.62e5, -0.22e5)}
for _, r in prov_geom.iterrows():
    pt = r.geometry.representative_point()
    pcode = int(r["pslm_prov"])
    ox, oy = label_offsets.get(pcode, (0, 0))
    short = {1: "KP", 2: "Punjab*", 3: "Sindh", 4: "Balochistan"}[pcode]
    rgb = cmap_cont(norm_p3(r["share_pct"]))[:3]
    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    ax_p.text(pt.x + ox, pt.y + oy, f"{short}\n{r['share_pct']:.1f}%",
              ha="center", va="center", fontsize=8.5, fontweight="bold",
              color="white" if lum < 0.5 else "#1a1a1a", zorder=4)
style_map_ax(ax_p, pak_proj)
ax_p.set_title("Province-Level Share (4 PSLM provinces)\n*Punjab includes Islamabad",
               fontsize=11, fontweight="bold", pad=8, color="#1a1a1a")

# District map (right)
ax_d = axes[1]
pak_unsurveyed_proj.plot(ax=ax_d, color=NOT_SURVEYED_COLOR, edgecolor="#666666", linewidth=0.35, zorder=1)
pak_surveyed_proj.plot(ax=ax_d, column="share_pct", cmap=cmap_cont, norm=norm_p3,
                       edgecolor=BORDER_COLOR, linewidth=0.28, zorder=2)
style_map_ax(ax_d, pak_proj)
ax_d.set_title("District-Level Share (126 PSLM districts)\nReveals sharp within-province contrasts",
               fontsize=11, fontweight="bold", pad=8, color="#1a1a1a")

# Shared horizontal colorbar + Not surveyed swatch
cax = fig.add_axes([0.24, 0.11, 0.42, 0.028])
sm = ScalarMappable(norm=norm_p3, cmap=cmap_cont)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
cbar.set_label("Share of households receiving foreign remittances (%)", fontsize=9.5, labelpad=4)
cbar.ax.tick_params(labelsize=8.5)
cbar.outline.set_linewidth(0.5)

ns_patch = mpatches.Patch(facecolor=NOT_SURVEYED_COLOR, edgecolor="#666666", linewidth=0.5, label="Not surveyed")
fig.legend(handles=[ns_patch], loc="lower left", bbox_to_anchor=(0.685, 0.088),
           frameon=False, fontsize=9)

fig.suptitle("Province Average vs. District Reality: Foreign Remittances in Pakistan (2019–20)",
             fontsize=14, fontweight="bold", y=0.955, color="#1a1a1a")
fig.text(0.5, 0.905,
         "Source: PSLM 2019–20 (survey-weighted; hh_inc_remit_for > 0) | "
         "Common continuous scale (0%–40%) | Projection: UTM Zone 42N (EPSG:32642)",
         ha="center", fontsize=8.8, color="#555555")
fig.text(0.5, 0.025,
         "Highlights hidden by province means: Hangu (KP: 37.7% vs. KP 12.7%), Gujrat (Punjab: 29.1% vs. Punjab 5.6%), "
         "and Lakki Marwat (KP: 1.8% vs. KP 12.7%).",
         ha="center", fontsize=7.8, color="#666666")

fig.subplots_adjust(left=0.03, right=0.97, top=0.825, bottom=0.17, wspace=0.05)
fig.savefig(FIG_DIR / "q3_province_vs_district.svg", format="svg")
plt.close(fig)
print("Saved: figures/q3_province_vs_district.svg")


# ---------------------------------------------------------------------------
# Question 4: Focus District (Jhang, dist_code = 214)
# ---------------------------------------------------------------------------
print("\n" + "-" * 72)
print("QUESTION 4: Your focus district")
print("-" * 72)

f_row = pak_proj.loc[pak_proj["dist_code"] == FOCUS_CODE].iloc[0]
f_fj_class_1based = int(f_row["fj_cls"]) + 1  # 1 = lowest
f_lo, f_hi = wilson_ci_pct(f_row["n_recv"], f_row["n_hh_valid"])
print(f"Focus district: {f_row['district']} (dist_code = {FOCUS_CODE}, province = {f_row['province']})")
print(f"  Weighted share receiving foreign remittances: {f_row['share_pct']:.2f}% "
      f"(exact {f_row['share_pct']:.4f}%)")
print(f"  Number of households in file: {int(f_row['n_hh_file'])} "
      f"(valid non-missing: {int(f_row['n_hh_valid'])}, recipients: {int(f_row['n_recv'])})")
print(f"  Fisher-Jenks class (1 = lowest): {f_fj_class_1based} ({fj_labels[f_fj_class_1based - 1]})")
print(f"  Custom class: {int(f_row['custom_cls']) + 1} ({custom_labels[int(f_row['custom_cls'])]})")
print(f"  Unweighted approx 95% Wilson CI: [{f_lo:.2f}%, {f_hi:.2f}%]")
# Rule of three check for Sherani (smallest zero district, n=26) and Karachi West (largest zero, n=261)
for cname in ["sherani", "karachi west"]:
    r = dist_stats.loc[dist_stats["pslm_name"] == cname].iloc[0]
    lo, hi = wilson_ci_pct(0, r["n_hh_valid"])
    print(f"  Zero-share context — {cname.title()} (n={int(r['n_hh_valid'])}): 95% Wilson CI = [0.00%, {hi:.2f}%]")


# ---------------------------------------------------------------------------
# Question 5: Critique & Redesign (All 126 Districts Dot-and-Interval Plot)
# ---------------------------------------------------------------------------
print("\n" + "-" * 72)
print("QUESTION 5: Critique and redesign")
print("-" * 72)

df_plot = pak_proj.loc[pak_proj["share_pct"].notna(), [
    "dist_code", "district", "pslm_prov", "share_pct", "n_hh_file", "n_hh_valid", "n_recv", "n_eff"
]].copy()
df_plot["pslm_prov"] = df_plot["pslm_prov"].astype(int)

# Compute approximate 95% Wilson CI using effective sample size (kish n_eff) and weighted share
ci_lo, ci_hi = [], []
for _, r in df_plot.iterrows():
    # Center Wilson interval on the weighted proportion using Kish effective sample size
    k_eff = (r["share_pct"] / 100.0) * r["n_eff"]
    lo, hi = wilson_ci_pct(k_eff, r["n_eff"])
    ci_lo.append(lo)
    ci_hi.append(hi)
df_plot["ci_lo"] = ci_lo
df_plot["ci_hi"] = ci_hi
df_plot["is_small"] = df_plot["n_hh_file"] < 50
df_plot["is_zero"] = df_plot["share_pct"] == 0.0
df_plot["is_focus"] = df_plot["dist_code"] == FOCUS_CODE

prov_avg_map = dict(zip(prov_stats["pslm_prov"].astype(int), prov_stats["share_pct"]))

fig, axes = plt.subplots(2, 2, figsize=(13.6, 12.2), dpi=150, sharex=True)
fig.patch.set_facecolor("white")

prov_order = [1, 2, 3, 4]
for ax, pcode in zip(axes.flat, prov_order):
    sub = df_plot.loc[df_plot["pslm_prov"] == pcode].sort_values(
        ["share_pct", "n_hh_file"], ascending=[True, False]
    ).reset_index(drop=True)
    y = np.arange(len(sub))
    p_avg = prov_avg_map[pcode]

    # Dashed vertical provincial mean
    ax.axvline(p_avg, color="#555555", linestyle="--", linewidth=0.95, zorder=1)
    ax.axvline(0.0, color="#cccccc", linestyle="-", linewidth=0.7, zorder=0)

    # Intervals + dots by category
    for i, r in sub.iterrows():
        if r["is_focus"]:
            col, mk, sz, lw = "#e31a1c", "*", 130, 1.5
        elif r["is_small"]:
            col, mk, sz, lw = SMALL_N_COLOR, "^", 38, 1.3
        elif r["is_zero"]:
            col, mk, sz, lw = "#808080", "o", 26, 0.9
        else:
            col, mk, sz, lw = "#2c7fb8", "o", 30, 1.0

        ax.plot([r["ci_lo"], r["ci_hi"]], [i, i], color=col, linewidth=lw, alpha=0.78, zorder=2)
        ax.scatter(r["share_pct"], i, marker=mk, s=sz, color=col,
                   edgecolor="white" if not r["is_focus"] else "#7a0000", linewidth=0.4, zorder=3)

    # Compact district labels including sample size (n)
    labels = [
        f"{r['district']} (n={int(r['n_hh_file'])})"
        for _, r in sub.iterrows()
    ]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.4)
    # Bold Jhang and color small-n labels
    for tick, (_, r) in zip(ax.get_yticklabels(), sub.iterrows()):
        if r["is_focus"]:
            tick.set_fontweight("bold")
            tick.set_color("#b30000")
        elif r["is_small"]:
            tick.set_color("#b34700")
            tick.set_fontweight("bold")

    ax.set_ylim(-0.8, len(sub) - 0.2)
    ax.set_xlim(-1.0, 56.0)
    ax.grid(axis="x", color="#ececec", linewidth=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_title(f"{PROV_LABELS[pcode]}  (mean = {p_avg:.1f}%, {len(sub)} districts)",
                 fontsize=10.5, fontweight="bold", loc="left", pad=16, color="#1a1a1a")
    # Clean non-overlapping mean annotation sitting just above the plot area
    ax.text(p_avg, len(sub) - 0.12, f"Avg {p_avg:.1f}%",
            fontsize=6.6, color="#444444", va="bottom", ha="left" if p_avg < 1 else "center",
            clip_on=False)

for ax in axes[1, :]:
    ax.set_xlabel("Share of households receiving foreign remittances (%) — with approx. 95% Wilson CI",
                  fontsize=8.8, labelpad=6)

legend_handles = [
    Line2D([0], [0], marker="o", color="#2c7fb8", markersize=6.2, linewidth=1.1,
           label="Surveyed district (> 0%, n ≥ 50)"),
    Line2D([0], [0], marker="o", color="#808080", markersize=5.8, linewidth=1.0,
           label="Exact 0.0% sample share (n ≥ 50)"),
    Line2D([0], [0], marker="^", color=SMALL_N_COLOR, markersize=6.8, linewidth=1.3,
           label="Small sample (n < 50; all 0.0% sample share)"),
    Line2D([0], [0], marker="*", color="#e31a1c", markersize=10.0, linewidth=1.5,
           markeredgecolor="#7a0000", label="Focus district: Jhang (1.9%, n = 261)"),
    Line2D([0], [0], color="#555555", linestyle="--", linewidth=1.0,
           label="Provincial weighted average"),
]
fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.02),
           ncol=3, frameon=True, facecolor="#fafafa", edgecolor="#dddddd", fontsize=8.0)

fig.suptitle("Redesign: Foreign Remittance Share With Sampling Uncertainty Across All 126 Districts",
             fontsize=13.5, fontweight="bold", y=0.975, color="#1a1a1a")
fig.text(0.5, 0.946,
         "Source: PSLM 2019–20 (survey-weighted; hh_inc_remit_for > 0) | "
         "Wilson 95% CIs computed using Kish effective sample size (n_eff); 7 unsurveyed units excluded",
         ha="center", fontsize=8.6, color="#555555")

fig.subplots_adjust(left=0.145, right=0.975, top=0.90, bottom=0.105, wspace=0.33, hspace=0.20)
fig.savefig(FIG_DIR / "q5_redesign_dotplot_ci.svg", format="svg")
plt.close(fig)
print("Saved: figures/q5_redesign_dotplot_ci.svg")
print("\nALL ASSIGNMENT 4 OUTPUTS COMPLETED SUCCESSFULLY.")
