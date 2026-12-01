"""
Stage 3 and Stage 4 of the Network Quality Prediction project.

Stage 3 (validation and comparison)
    Collects the out-of-fold predictions of every model (IDW, KNN, Random Forest,
    Linear Regression and the provider-mean reference) for the same 18
    provider-location observations, recomputes MAE and RMSE, converts every
    predicted and actual rating into a Good / Medium / Bad quality class and
    measures how often the predicted class matches the actual class.

Stage 4 (final output)
    Builds the Location x Provider x Predicted Rating x Quality table with the
    final IDW configuration chosen by the team (p = 3, all five neighbours),
    predicts quality over the whole campus grid, and draws heatmaps on the
    campus grid map.

Validation
    Every prediction used here is out-of-fold under leave-one-LOCATION-out
    validation: all three providers' rows of one location are hidden together
    and predicted from the other five locations. Hiding a single row instead
    would leave the same (a, b) in training under the other providers and leak
    the answer (see the leakage checks in knn_regression.py and random_forest.py).

Quality classes (fixed before looking at any prediction)
    Each rating is rounded to the nearest point of the 1-5 survey scale:
        Bad    : rating < 2.5          (rounds to 1 or 2)
        Medium : 2.5 <= rating < 3.5   (rounds to 3)
        Good   : rating >= 3.5         (rounds to 4 or 5)
    An alternative cut (Bad < 2.0, Good >= 3.0) is reported as a sensitivity check.

Inputs (produced by the existing scripts, run them first)
    Network_Prediction_Data.xlsx
    rf_results/rf_vs_baselines_predictions.csv   (random_forest.py)
    lr_results/lr_predictions.csv                (linear_regression.py)
    campus_grid_map.jpg                          (gridded campus satellite map)

Run
    python stage3_evaluation.py --data Network_Prediction_Data.xlsx
"""

import argparse
import os

import numpy as np
import pandas as pd

try:
    import knn_regression as base
    from idw_model import idw_predict
except ImportError as exc:
    raise SystemExit("Keep knn_regression.py and idw_model.py in the same folder.") from exc

COORDS, PROVIDER, LOCATION, TARGET = base.COORDS, base.PROVIDER, base.LOCATION, base.TARGET
CLASSES = ["Bad", "Medium", "Good"]
THRESHOLDS = {"primary": (2.5, 3.5), "alternative": (2.0, 3.0)}
FINAL_P = 3                      # team's locked IDW configuration (p = 3, k = 5 = all neighbours)
GRID = range(1, 12)              # campus grid is 11 x 11

# model name in the saved CSV  ->  short label used in the outputs
MODELS = {
    "IDW p=3, k=5": "IDW p=3 (final configuration)",
    "IDW p=2, k=5": "IDW p=2",
    "IDW p=1, k=5": "IDW p=1",
    "IDW, p tuned in nested CV": "IDW (nested CV)",
    "KNN combined, uniform, k tuned in nested CV": "KNN (nested CV)",
    "KNN per provider, uniform, k tuned in nested CV": "KNN per provider (nested CV)",
    "KNN per provider, distance-weighted, k=5": "KNN per provider, distance-weighted k=5",
    "KNN combined, uniform, k=1": "KNN k=1 (tuned on same data)",
    "RF combined, tuned in nested CV": "Random Forest (nested CV)",
    "RF combined, default settings": "Random Forest (default)",
    "RF combined, best grid config (tuned on same 18)": "Random Forest best grid (tuned on same data)",
    "RF per provider, default settings (diagnostic)": "Random Forest per provider (default)",
    "Linear Regression": "Linear Regression",
    "Provider mean (no spatial info)": "Provider mean (no spatial information)",
}
EVIDENCE = {
    "IDW p=3 (final configuration)": "Tuned on same data (exploratory)",
    "IDW p=2": "Fixed in advance", "IDW p=1": "Fixed in advance",
    "IDW (nested CV)": "Nested CV", "KNN (nested CV)": "Nested CV", "KNN per provider (nested CV)": "Nested CV",
    "KNN per provider, distance-weighted k=5": "Fixed in advance", "KNN k=1 (tuned on same data)": "Tuned on same data (exploratory)",
    "Random Forest (nested CV)": "Nested CV", "Random Forest (default)": "Fixed in advance",
    "Random Forest best grid (tuned on same data)": "Tuned on same data (exploratory)",
    "Random Forest per provider (default)": "Fixed in advance", "Linear Regression": "No hyperparameters",
    "Provider mean (no spatial information)": "Fixed in advance",
}
HEADLINE = ["IDW (nested CV)", "Random Forest (nested CV)", "KNN (nested CV)", "Linear Regression"]


def quality(r, cuts=THRESHOLDS["primary"]):
    """Rating -> quality class. Works on scalars and arrays."""
    bad_below, good_from = cuts
    return np.where(np.asarray(r) < bad_below, "Bad", np.where(np.asarray(r) < good_from, "Medium", "Good"))


def load_predictions(df, rf_path, lr_path):
    """Out-of-fold predictions of every model, aligned to df and checked against it."""
    for path, script in ((rf_path, "random_forest.py"), (lr_path, "linear_regression.py")):
        if not os.path.exists(path):
            raise SystemExit(f"{path} not found. Run {script} first.")
    key = [PROVIDER, LOCATION]
    rf = pd.read_csv(rf_path).set_index(key).reindex(pd.MultiIndex.from_frame(df[key]))
    lr = pd.read_csv(lr_path).set_index(key).reindex(pd.MultiIndex.from_frame(df[key]))
    if rf.isna().any().any() or lr["predicted"].isna().any():
        raise SystemExit("Saved predictions do not cover the same 18 observations as the dataset.")
    if not (np.allclose(rf["avg_rating"], df[TARGET]) and np.allclose(lr["actual"], df[TARGET])):
        raise SystemExit("Saved targets differ from the dataset; rerun the model scripts.")
    pred = pd.DataFrame(index=df.index)
    for name, label in MODELS.items():
        src = lr["predicted"] if name == "Linear Regression" else rf[name]
        pred[label] = src.to_numpy()
    # cross-check: IDW p=3 recomputed here must equal the saved column
    check = base.idw_fixed(df, FINAL_P)
    if not np.allclose(check, pred["IDW p=3 (final configuration)"]):
        raise SystemExit("IDW p=3 predictions differ from the saved file.")
    return pred


def evaluate(df, pred):
    y = df[TARGET].to_numpy()
    rows = []
    for label in pred.columns:
        p = pred[label].to_numpy()
        row = {"Model": label, "Evidence": EVIDENCE[label], **base.metrics(y, p)}
        for tag, cuts in THRESHOLDS.items():
            a, q = quality(y, cuts), quality(p, cuts)
            row[f"Accuracy ({tag})"] = float(np.mean(a == q))
            row[f"Correct ({tag})"] = int(np.sum(a == q))
        a, q = quality(y), quality(p)
        row["Bad<->Good swaps"] = int(np.sum(((a == "Bad") & (q == "Good")) | ((a == "Good") & (q == "Bad"))))
        rows.append(row)
    out = pd.DataFrame(rows)
    # majority-class reference: always predict the most common actual class
    for tag, cuts in THRESHOLDS.items():
        counts = pd.Series(quality(y, cuts)).value_counts()
        out.attrs[f"majority_{tag}"] = (counts.index[0], counts.iloc[0] / len(y))
    return out


def confusion(df, pred, label):
    a = pd.Categorical(quality(df[TARGET]), CLASSES)
    q = pd.Categorical(quality(pred[label]), CLASSES)
    return pd.crosstab(pd.Series(a, name="Actual"), pd.Series(q, name="Predicted"), dropna=False)


def final_table(df, pred):
    out = df[[LOCATION, PROVIDER] + COORDS].copy()
    out["Responses"] = df["responses"] if "responses" in df else np.nan
    out["Actual avg rating"] = df[TARGET].round(4)
    out["Actual quality"] = quality(df[TARGET])
    out["Predicted rating (IDW p=3, held out)"] = pred["IDW p=3 (final configuration)"].round(4)
    out["Predicted quality"] = quality(pred["IDW p=3 (final configuration)"])
    out["Match"] = np.where(out["Actual quality"] == out["Predicted quality"], "Yes", "No")
    out["Absolute error"] = (out["Predicted rating (IDW p=3, held out)"] - out["Actual avg rating"]).abs().round(4)
    return out.sort_values([LOCATION, PROVIDER]).reset_index(drop=True)


def campus_grid(df):
    """IDW p=3 prediction at every integer grid point, using all six known points of each provider.
    At a surveyed point the prediction equals the survey mean (IDW is an exact interpolator)."""
    rows = []
    for prov, g in df.groupby(PROVIDER):
        known = list(g[COORDS + [TARGET]].itertuples(index=False, name=None))
        surveyed = {(int(a), int(b)): loc for a, b, loc in g[COORDS + [LOCATION]].itertuples(index=False, name=None)}
        for b in GRID:
            for a in GRID:
                r = idw_predict((a, b), known, p=FINAL_P)
                rows.append({PROVIDER: prov, "a": a, "b": b, "Predicted rating": round(r, 4),
                             "Quality": str(quality(r)), "Surveyed location": surveyed.get((a, b), "")})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots

def plots(df, pred, ev, grid, map_path, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "font.size": 11, "savefig.dpi": 220})
    BLUE, ORANGE, GREY = "#257de0", "#e76624", "#efefef"
    div = LinearSegmentedColormap.from_list("q", [(0, "#c4441b"), (0.25, ORANGE), (0.5, GREY), (0.75, "#5b9be6"), (1, "#1a5fae")])
    cls_cmap = ListedColormap([ORANGE, "#bdbdbd", BLUE])
    cls_norm = BoundaryNorm([0, 1, 2, 3], 3)
    saved = []

    # pixel position of grid lines on campus_grid_map.jpg (read off the yellow lines; column/row number -> pixel)
    col_px = {1: 2, 2: 116, 3: 236, 4: 354, 5: 472, 6: 595, 7: 705, 8: 828, 9: 943, 10: 1054, 11: 1170}
    row_px = {1: 808, 2: 736, 3: 659, 4: 576, 5: 498, 6: 412, 7: 339, 8: 262, 9: 181, 10: 114, 11: 32}
    ax_x = lambda a: np.interp(a, list(col_px), list(col_px.values()))
    ax_y = lambda b: np.interp(b, list(row_px), list(row_px.values()))
    img = plt.imread(map_path) if os.path.exists(map_path) else None

    fine = np.linspace(1, 11, 121)
    for prov, g in df.groupby(PROVIDER):
        known = list(g[COORDS + [TARGET]].itertuples(index=False, name=None))
        Z = np.array([[idw_predict((a, b), known, p=FINAL_P) for a in fine] for b in fine])
        for kind in ("rating", "quality"):
            fig, ax = plt.subplots(figsize=(9.0, 6.6))
            extent = (ax_x(1), ax_x(11), ax_y(1), ax_y(11))  # left, right, bottom(px), top(px)
            if img is not None:
                ax.imshow(img, extent=(0, img.shape[1], img.shape[0], 0))
            if kind == "rating":
                im = ax.imshow(Z, origin="lower", extent=extent, cmap=div, vmin=1, vmax=5, alpha=0.45, interpolation="bilinear")
                cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
                cb.set_label("IDW predicted rating (1 = very poor, 5 = excellent)")
            else:
                Q = np.vectorize({"Bad": 0.5, "Medium": 1.5, "Good": 2.5}.get)(quality(Z))
                ax.imshow(Q, origin="lower", extent=extent, cmap=cls_cmap, norm=cls_norm, alpha=0.5, interpolation="nearest")
                ax.legend(handles=[Patch(color=c, label=l, alpha=0.7) for c, l in zip([ORANGE, "#bdbdbd", BLUE], CLASSES)],
                          loc="lower right", frameon=True, fontsize=10, title="Predicted quality")
            for a, b, z, loc in g[COORDS + [TARGET, LOCATION]].itertuples(index=False, name=None):
                ax.scatter(ax_x(a), ax_y(b), s=70, c="black", edgecolor="white", linewidth=1.5, zorder=4)
                dx, dy, ha = {"Campus Gate/Badminton Court": (-8, 8, "right"), "Labs": (-8, 8, "right"),
                              "Classrooms": (0, -34, "center")}.get(loc, (8, 8, "left"))
                ax.annotate(f"{loc.split('/')[0]}\nsurvey mean {z:.2f} ({quality(z)})", (ax_x(a), ax_y(b)), xytext=(dx, dy),
                            textcoords="offset points", fontsize=8.5, color="black", zorder=5, ha=ha,
                            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
            ax.set_xlim(0, img.shape[1] if img is not None else ax_x(11)); ax.set_ylim(img.shape[0] if img is not None else ax_y(1), 0)
            ax.set_xticks([ax_x(i) for i in GRID]); ax.set_xticklabels(list(GRID))
            ax.set_yticks([ax_y(i) for i in GRID]); ax.set_yticklabels(list(GRID))
            ax.set_xlabel("Grid column a"); ax.set_ylabel("Grid row b")
            ax.set_title(f"{prov}: IDW (p = {FINAL_P}) predicted {'rating' if kind == 'rating' else 'quality class'} over the campus grid")
            path = os.path.join(out_dir, f"campus_{kind}_map_{prov}.png")
            fig.savefig(path, bbox_inches="tight"); plt.close(fig); saved.append(path)

    # combined final heatmap: one column per provider, rating (top) and quality class (bottom)
    provs = sorted(df[PROVIDER].unique())
    fig, axs = plt.subplots(2, len(provs), figsize=(18, 9.6))
    extent = (ax_x(1), ax_x(11), ax_y(1), ax_y(11))
    for j, prov in enumerate(provs):
        g = df[df[PROVIDER] == prov]
        known = list(g[COORDS + [TARGET]].itertuples(index=False, name=None))
        Z = np.array([[idw_predict((a, b), known, p=FINAL_P) for a in fine] for b in fine])
        for i in range(2):
            ax = axs[i, j]
            if img is not None:
                ax.imshow(img, extent=(0, img.shape[1], img.shape[0], 0))
            if i == 0:
                im = ax.imshow(Z, origin="lower", extent=extent, cmap=div, vmin=1, vmax=5, alpha=0.45, interpolation="bilinear")
            else:
                Q = np.vectorize({"Bad": 0.5, "Medium": 1.5, "Good": 2.5}.get)(quality(Z))
                ax.imshow(Q, origin="lower", extent=extent, cmap=cls_cmap, norm=cls_norm, alpha=0.5, interpolation="nearest")
            for a, b, z, loc in g[COORDS + [TARGET, LOCATION]].itertuples(index=False, name=None):
                ax.scatter(ax_x(a), ax_y(b), s=45, c="black", edgecolor="white", linewidth=1.2, zorder=4)
                ax.annotate(f"{z:.2f}", (ax_x(a), ax_y(b)), xytext=(5, 5), textcoords="offset points", fontsize=8.5, zorder=5,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
            ax.set_xlim(0, img.shape[1] if img is not None else ax_x(11)); ax.set_ylim(img.shape[0] if img is not None else ax_y(1), 0)
            ax.set_xticks([ax_x(k) for k in GRID]); ax.set_xticklabels(list(GRID), fontsize=8)
            ax.set_yticks([ax_y(k) for k in GRID]); ax.set_yticklabels(list(GRID), fontsize=8)
            ax.set_title(f"{prov}: {'predicted rating' if i == 0 else 'predicted quality class'}", fontsize=12)
    cb = fig.colorbar(im, ax=axs[0, :].tolist(), fraction=0.015, pad=0.01)
    cb.set_label("IDW predicted rating (1 to 5)")
    axs[1, -1].legend(handles=[Patch(color=c, label=l, alpha=0.7) for c, l in zip([ORANGE, "#bdbdbd", BLUE], CLASSES)],
                      loc="lower right", fontsize=9, title="Quality class")
    fig.suptitle(f"Campus network quality predicted by IDW (p = {FINAL_P}); dots = surveyed locations with survey mean rating", fontsize=14)
    path = os.path.join(out_dir, "campus_heatmap_all_providers.png")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig); saved.append(path)

    # accuracy and MAE comparison of the headline models + final IDW
    show = ["IDW p=3 (final configuration)", "IDW p=2"] + HEADLINE
    sub = ev.set_index("Model").loc[show]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    cols = ["#257de0", "#5b9be6", "#257de0", "#f47230", "#00b894", "#f2a600"]
    axs[0].barh(range(len(show)), sub["MAE"], color=cols)
    axs[1].barh(range(len(show)), sub["Accuracy (primary)"] * 100, color=cols)
    for ax, col, fmt in ((axs[0], "MAE", "{:.3f}"), (axs[1], "Accuracy (primary)", "{:.1f}%")):
        ax.set_yticks(range(len(show))); ax.set_yticklabels(show, fontsize=9); ax.invert_yaxis()
        for i, v in enumerate(sub[col]):
            ax.text((v * 100 if "Acc" in col else v) + 0.01 * (100 if "Acc" in col else 1), i, fmt.format(v * 100 if "Acc" in col else v), va="center", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_xlabel("MAE (rating points, lower is better)")
    maj = ev.attrs["majority_primary"][1] * 100
    axs[1].axvline(maj, color="#666", ls="--", lw=1); axs[1].text(maj, len(show) - 0.4, f" always '{ev.attrs['majority_primary'][0]}' = {maj:.0f}%", fontsize=8.5, color="#444")
    axs[1].set_xlabel("Quality-class accuracy (%, higher is better)"); axs[1].set_yticklabels([])
    axs[1].set_xlim(0, 100)
    fig.tight_layout(); path = os.path.join(out_dir, "model_comparison_mae_accuracy.png"); fig.savefig(path, bbox_inches="tight"); plt.close(fig); saved.append(path)

    # confusion matrices
    show = ["IDW p=3 (final configuration)"] + HEADLINE
    fig, axs = plt.subplots(1, len(show), figsize=(14, 3.2))
    for ax, label in zip(axs, show):
        cm = confusion(df, pred, label)
        ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=9)
        for i in range(3):
            for j in range(3):
                v = cm.values[i, j]; ax.text(j, i, v, ha="center", va="center", color="white" if v > 5 else "black", fontsize=11)
        ax.set_xticks(range(3)); ax.set_xticklabels(CLASSES, fontsize=9); ax.set_yticks(range(3)); ax.set_yticklabels(CLASSES, fontsize=9)
        acc = np.trace(cm.values) / cm.values.sum()
        ax.set_title(f"{label}\naccuracy {acc * 100:.1f}%", fontsize=9.5); ax.set_xlabel("Predicted", fontsize=9)
    axs[0].set_ylabel("Actual", fontsize=9)
    fig.tight_layout(); path = os.path.join(out_dir, "confusion_matrices.png"); fig.savefig(path, bbox_inches="tight"); plt.close(fig); saved.append(path)
    return saved


# ---------------------------------------------------------------- Excel workbook

def workbook(df, pred, ev, final, grid, path):
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.formatting.rule import CellIsRule, ColorScaleRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter as L

    F = "Arial"
    head_fill = PatternFill("solid", fgColor="DCE6F2")
    thin = Side(style="thin", color="A6A6A6"); box = Border(left=thin, right=thin, top=thin, bottom=thin)
    fills = {"Bad": PatternFill("solid", fgColor="F8CBAD"), "Medium": PatternFill("solid", fgColor="E7E6E6"), "Good": PatternFill("solid", fgColor="BDD7EE")}

    def header(ws, row, values, col=1):
        for j, v in enumerate(values):
            c = ws.cell(row=row, column=col + j, value=v)
            c.font = Font(name=F, bold=True); c.fill = head_fill; c.border = box
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def class_rules(ws, rng):
        for k, f in fills.items():
            ws.conditional_formatting.add(rng, CellIsRule(operator="equal", formula=[f'"{k}"'], fill=f))

    wb = Workbook()
    # ---------------- README
    ws = wb.active; ws.title = "README"
    lines = [
        ("Network Quality Prediction: Stage 3 validation results and Stage 4 final output", True),
        ("", False),
        ("Data: 18 provider-location mean ratings (3 providers x 6 campus locations) from Network_Prediction_Data.xlsx, sheet Provider_Summary.", False),
        ("Validation: every prediction is out-of-fold under leave-one-location-out CV (all providers of a location hidden together, predicted from the other 5 locations).", False),
        ("Hiding one row at a time is NOT used: the same (a, b) would stay in training under the other providers and leak the answer.", False),
        ("Quality classes: Bad < 2.5 <= Medium < 3.5 <= Good (rating rounded to the nearest scale point). Thresholds are editable on the Thresholds sheet.", False),
        ("Final model: IDW with p = 3 and all 5 neighbours (the configuration fixed by the team in Stage 2).", False),
        ("Note: p = 3 was chosen on the same 18 points, so its scores are optimistic; nested-CV rows are the fair comparison between model families.", False),
        ("", False),
        ("Sheets", True),
        ("Thresholds: class boundaries (blue cells are inputs; every class and accuracy formula in the workbook uses them).", False),
        ("Final_Output: Location x Provider x Predicted Rating x Quality table (IDW p = 3, held-out predictions).", False),
        ("Predictions: held-out prediction of every model for all 18 observations.", False),
        ("Classes: quality class of every prediction (formulas).", False),
        ("Model_Comparison: MAE, RMSE and class accuracy of every model (formulas over Predictions and Classes).", False),
        ("Confusion: actual vs predicted class counts for the final and headline models (formulas).", False),
        ("Sensitivity: accuracy with the alternative thresholds Bad < 2.0, Good >= 3.0 (static values from stage3_evaluation.py).", False),
        ("Campus_Grid: IDW p = 3 prediction at every grid point (1-11 x 1-11), using all six surveyed points of each provider.", False),
        ("", False),
        ("Generated by stage3_evaluation.py. Model predictions come from random_forest.py and linear_regression.py outputs.", False),
    ]
    for i, (t, b) in enumerate(lines, start=1):
        ws.cell(row=i, column=1, value=t).font = Font(name=F, bold=b, size=13 if i == 1 else 10)
    ws.column_dimensions["A"].width = 150

    # ---------------- Thresholds
    th = wb.create_sheet("Thresholds")
    header(th, 1, ["Parameter", "Value", "Meaning"])
    rows = [("Bad below", 2.5, "Rating below this value is Bad (rounds to 1 or 2)"),
            ("Good from", 3.5, "Rating at or above this value is Good (rounds to 4 or 5); between the two is Medium"),
            ("Observations", 18, "Number of held-out provider-location observations")]
    for i, (a, b, c) in enumerate(rows, start=2):
        th.cell(row=i, column=1, value=a).font = Font(name=F)
        x = th.cell(row=i, column=2, value=b); x.font = Font(name=F, color="0000FF"); x.number_format = "0.00"
        th.cell(row=i, column=3, value=c).font = Font(name=F)
        for j in range(1, 4): th.cell(row=i, column=j).border = box
    th["B2"].comment = Comment("Input fixed before modelling: 2.5 = midpoint between scale points 2 and 3.", "stage3")
    th["B3"].comment = Comment("Input fixed before modelling: 3.5 = midpoint between scale points 3 and 4.", "stage3")
    th.column_dimensions["A"].width = 16; th.column_dimensions["B"].width = 10; th.column_dimensions["C"].width = 80
    BAD, GOOD, N = "Thresholds!$B$2", "Thresholds!$B$3", "Thresholds!$B$4"
    cls = lambda ref: f'=IF({ref}<{BAD},"Bad",IF({ref}<{GOOD},"Medium","Good"))'

    # ---------------- Predictions (values)
    order = final[[LOCATION, PROVIDER]]
    key = df.set_index([LOCATION, PROVIDER])
    P = pred.copy(); P[LOCATION] = df[LOCATION]; P[PROVIDER] = df[PROVIDER]; P = P.set_index([LOCATION, PROVIDER])
    models = list(pred.columns)
    ps = wb.create_sheet("Predictions")
    header(ps, 1, ["Location", "Provider", "a", "b", "Actual avg rating"] + models)
    for i, (loc, prov) in enumerate(order.itertuples(index=False, name=None), start=2):
        vals = [loc, prov, int(key.at[(loc, prov), "a"]), int(key.at[(loc, prov), "b"]), round(float(key.at[(loc, prov), TARGET]), 4)]
        vals += [round(float(P.at[(loc, prov), m]), 4) for m in models]
        for j, v in enumerate(vals, start=1):
            c = ps.cell(row=i, column=j, value=v); c.font = Font(name=F); c.border = box
            if j >= 5: c.number_format = "0.000"
    last = 1 + len(order)
    ps.column_dimensions["A"].width = 28
    for j in range(5, 6 + len(models)): ps.column_dimensions[L(j)].width = 15
    ps.row_dimensions[1].height = 60; ps.freeze_panes = "C2"

    # ---------------- Classes (formulas)
    cs = wb.create_sheet("Classes")
    header(cs, 1, ["Location", "Provider", "Actual quality"] + models)
    for i in range(2, last + 1):
        cs.cell(row=i, column=1, value=f"=Predictions!A{i}")
        cs.cell(row=i, column=2, value=f"=Predictions!B{i}")
        cs.cell(row=i, column=3, value=cls(f"Predictions!E{i}"))
        for k in range(len(models)):
            cs.cell(row=i, column=4 + k, value=cls(f"Predictions!{L(6 + k)}{i}"))
        for j in range(1, 4 + len(models)):
            c = cs.cell(row=i, column=j); c.font = Font(name=F); c.border = box
    class_rules(cs, f"C2:{L(3 + len(models))}{last}")
    cs.column_dimensions["A"].width = 28
    for j in range(3, 4 + len(models)): cs.column_dimensions[L(j)].width = 15
    cs.row_dimensions[1].height = 60; cs.freeze_panes = "C2"

    # ---------------- Model_Comparison (formulas)
    mc = wb.create_sheet("Model_Comparison")
    header(mc, 1, ["Model", "Evidence", "MAE", "RMSE", "Correct classes", "Class accuracy", "Rank by MAE"])
    for k, m in enumerate(models):
        r = 2 + k; pc = L(6 + k); cc = L(4 + k)
        mc.cell(row=r, column=1, value=m); mc.cell(row=r, column=2, value=EVIDENCE[m])
        mc.cell(row=r, column=3, value=f"=SUMPRODUCT(ABS(Predictions!{pc}2:{pc}{last}-Predictions!$E$2:$E${last}))/{N}").number_format = "0.0000"
        mc.cell(row=r, column=4, value=f"=SQRT(SUMPRODUCT((Predictions!{pc}2:{pc}{last}-Predictions!$E$2:$E${last})^2)/{N})").number_format = "0.0000"
        mc.cell(row=r, column=5, value=f"=SUMPRODUCT(--(Classes!{cc}2:{cc}{last}=Classes!$C$2:$C${last}))")
        mc.cell(row=r, column=6, value=f"=E{r}/{N}").number_format = "0.0%"
        mc.cell(row=r, column=7, value=f"=RANK(C{r},$C$2:$C${1 + len(models)},1)")
        for j in range(1, 8):
            c = mc.cell(row=r, column=j); c.font = Font(name=F, bold=m in HEADLINE); c.border = box
    rr = 3 + len(models)
    mc.cell(row=rr, column=1, value="Majority-class reference (always predict the most common actual class)").font = Font(name=F, italic=True)
    mc.cell(row=rr, column=5, value=f'=MAX(COUNTIF(Classes!$C$2:$C${last},"Bad"),COUNTIF(Classes!$C$2:$C${last},"Medium"),COUNTIF(Classes!$C$2:$C${last},"Good"))').font = Font(name=F)
    mc.cell(row=rr, column=6, value=f"=E{rr}/{N}").number_format = "0.0%"
    mc.cell(row=rr + 2, column=1, value="Bold rows: headline comparison (nested CV for IDW, KNN and Random Forest; Linear Regression has no hyperparameters). "
            "Rows marked 'Tuned on same data' are optimistic.").font = Font(name=F, italic=True, size=9)
    mc.column_dimensions["A"].width = 46; mc.column_dimensions["B"].width = 32
    for c in "CDEFG": mc.column_dimensions[c].width = 14
    mc.conditional_formatting.add(f"C2:C{1 + len(models)}", ColorScaleRule(start_type="min", start_color="BDD7EE", end_type="max", end_color="FFFFFF"))
    mc.freeze_panes = "A2"

    # ---------------- Confusion (formulas)
    cf = wb.create_sheet("Confusion")
    show = ["IDW p=3 (final configuration)"] + HEADLINE
    r = 1
    for m in show:
        cc = L(4 + models.index(m))
        cf.cell(row=r, column=1, value=m).font = Font(name=F, bold=True)
        header(cf, r + 1, ["Actual \\ Predicted"] + CLASSES + ["Total"])
        for i, a in enumerate(CLASSES):
            cf.cell(row=r + 2 + i, column=1, value=a).font = Font(name=F, bold=True)
            for j, q in enumerate(CLASSES):
                cf.cell(row=r + 2 + i, column=2 + j, value=f'=COUNTIFS(Classes!$C$2:$C${last},"{a}",Classes!{cc}2:{cc}{last},"{q}")')
            cf.cell(row=r + 2 + i, column=5, value=f"=SUM(B{r + 2 + i}:D{r + 2 + i})")
            for j in range(1, 6):
                cf.cell(row=r + 2 + i, column=j).border = box
                if j > 1: cf.cell(row=r + 2 + i, column=j).font = Font(name=F)
        cf.cell(row=r + 5, column=1, value="Accuracy").font = Font(name=F, italic=True)
        a = cf.cell(row=r + 5, column=2, value=f"=(B{r + 2}+C{r + 3}+D{r + 4})/SUM(E{r + 2}:E{r + 4})"); a.number_format = "0.0%"; a.font = Font(name=F)
        r += 8
    cf.column_dimensions["A"].width = 32
    for c in "BCDE": cf.column_dimensions[c].width = 12

    # ---------------- Final_Output (formulas for classes)
    fo = wb.create_sheet("Final_Output", 1)
    fo["A1"] = "Final output: Location x Provider x Predicted Rating x Quality (IDW, p = 3, held-out predictions)"
    fo["A1"].font = Font(name=F, bold=True, size=12)
    cols = ["Location", "Provider", "a", "b", "Survey responses", "Actual avg rating", "Actual quality",
            "Predicted rating (IDW p=3)", "Predicted quality", "Match", "Absolute error"]
    header(fo, 3, cols)
    pcol = L(6 + models.index("IDW p=3 (final configuration)"))
    for i, row in enumerate(final.itertuples(index=False), start=4):
        src = i - 2  # same row order as Predictions
        vals = [f"=Predictions!A{src}", f"=Predictions!B{src}", f"=Predictions!C{src}", f"=Predictions!D{src}", int(row.Responses),
                f"=Predictions!E{src}", cls(f"F{i}"), f"=Predictions!{pcol}{src}", cls(f"H{i}"),
                f'=IF(G{i}=I{i},"Yes","No")', f"=ABS(H{i}-F{i})"]
        for j, v in enumerate(vals, start=1):
            c = fo.cell(row=i, column=j, value=v); c.font = Font(name=F); c.border = box
            if j in (6, 8, 11): c.number_format = "0.00"
            if j in (3, 4, 5, 7, 9, 10): c.alignment = Alignment(horizontal="center")
    end = 3 + len(final)
    class_rules(fo, f"G4:G{end}"); class_rules(fo, f"I4:I{end}")
    fo.conditional_formatting.add(f"J4:J{end}", CellIsRule(operator="equal", formula=['"No"'], font=Font(name=F, color="C00000", bold=True)))
    fo.cell(row=end + 2, column=1, value="Class accuracy").font = Font(name=F, bold=True)
    c = fo.cell(row=end + 2, column=2, value=f'=COUNTIF(J4:J{end},"Yes")/COUNTA(J4:J{end})'); c.number_format = "0.0%"; c.font = Font(name=F, bold=True)
    fo.cell(row=end + 3, column=1, value="MAE").font = Font(name=F, bold=True)
    c = fo.cell(row=end + 3, column=2, value=f"=AVERAGE(K4:K{end})"); c.number_format = "0.0000"; c.font = Font(name=F, bold=True)
    fo.cell(row=end + 5, column=1, value="Predicted rating is the held-out (leave-one-location-out) IDW estimate for that location from the other five locations of the same provider. "
            "Using all six points would simply return the survey mean, because IDW reproduces known points exactly.").font = Font(name=F, italic=True, size=9)
    widths = [28, 10, 6, 6, 10, 12, 11, 14, 12, 8, 10]
    for j, w in enumerate(widths, start=1): fo.column_dimensions[L(j)].width = w
    fo.row_dimensions[3].height = 45; fo.freeze_panes = "C4"

    # ---------------- Sensitivity (static)
    se = wb.create_sheet("Sensitivity")
    header(se, 1, ["Model", "Accuracy, primary (2.5 / 3.5)", "Accuracy, alternative (2.0 / 3.0)"])
    for i, (_, row) in enumerate(ev.iterrows(), start=2):
        vals = [row["Model"], row["Accuracy (primary)"], row["Accuracy (alternative)"]]
        for j, v in enumerate(vals, start=1):
            c = se.cell(row=i, column=j, value=v); c.font = Font(name=F); c.border = box
            if j > 1: c.number_format = "0.0%"
    se.cell(row=len(ev) + 3, column=1, value="Static values computed in Python by stage3_evaluation.py (not linked to the Thresholds sheet).").font = Font(name=F, italic=True, size=9)
    se.column_dimensions["A"].width = 46; se.column_dimensions["B"].width = 26; se.column_dimensions["C"].width = 28

    # ---------------- Campus_Grid (values) as matrices
    cg = wb.create_sheet("Campus_Grid")
    cg["A1"] = f"IDW (p = {FINAL_P}) predicted rating at every grid point, using all six surveyed points of each provider. Rows = b (11 at top), columns = a. Bold = surveyed location."
    cg["A1"].font = Font(name=F, bold=True)
    r = 3
    for prov, g in grid.groupby(PROVIDER):
        cg.cell(row=r, column=1, value=prov).font = Font(name=F, bold=True, size=12)
        header(cg, r + 1, ["b \\ a"] + list(GRID))
        for i, b in enumerate(sorted(GRID, reverse=True)):
            cg.cell(row=r + 2 + i, column=1, value=b).font = Font(name=F, bold=True)
            cg.cell(row=r + 2 + i, column=1).border = box
            for j, a in enumerate(GRID):
                rec = g[(g.a == a) & (g.b == b)].iloc[0]
                c = cg.cell(row=r + 2 + i, column=2 + j, value=float(rec["Predicted rating"]))
                c.number_format = "0.00"; c.border = box; c.font = Font(name=F, bold=bool(rec["Surveyed location"]))
                if rec["Surveyed location"]:
                    c.comment = Comment(f"{rec['Surveyed location']} (surveyed)", "stage3")
        rng = f"B{r + 2}:{L(1 + len(GRID))}{r + 1 + len(GRID)}"
        cg.conditional_formatting.add(rng, ColorScaleRule(start_type="num", start_value=1, start_color="F4B183",
                                                          mid_type="num", mid_value=3, mid_color="F2F2F2", end_type="num", end_value=5, end_color="5B9BD5"))
        r += len(GRID) + 4
    cg.column_dimensions["A"].width = 10
    for j in range(2, 2 + len(GRID)): cg.column_dimensions[L(j)].width = 7

    wb.save(path)


def main():
    ap = argparse.ArgumentParser(description="Stage 3 validation and Stage 4 final output")
    ap.add_argument("--data", help="Path to the project workbook (.xlsx)")
    ap.add_argument("--rf-predictions", default=os.path.join("rf_results", "rf_vs_baselines_predictions.csv"))
    ap.add_argument("--lr-predictions", default=os.path.join("lr_results", "lr_predictions.csv"))
    ap.add_argument("--map", default="campus_grid_map.jpg")
    ap.add_argument("--out", default="stage3_results")
    args = ap.parse_args()

    path = base.find_data_file(args.data)
    df = base.load_summary(path)
    df["responses"] = pd.read_excel(path, sheet_name=base.SHEET).set_index([PROVIDER, LOCATION]).loc[
        list(zip(df[PROVIDER], df[LOCATION])), "responses"].to_numpy()
    pred = load_predictions(df, args.rf_predictions, args.lr_predictions)
    ev = evaluate(df, pred)
    final = final_table(df, pred)
    grid = campus_grid(df)
    os.makedirs(args.out, exist_ok=True)

    pd.set_option("display.width", 200)
    y = df[TARGET]
    print("Actual quality classes (primary thresholds):", pd.Series(quality(y)).value_counts().to_dict())
    maj = ev.attrs["majority_primary"]
    print(f"Majority-class reference: always '{maj[0]}' -> accuracy {maj[1]:.1%}\n")
    cols = ["Model", "Evidence", "MAE", "RMSE", "Correct (primary)", "Accuracy (primary)", "Accuracy (alternative)", "Bad<->Good swaps"]
    print(ev.sort_values("MAE")[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nFinal output table (IDW p=3, held-out):")
    print(final.to_string(index=False))
    for m in ["IDW p=3 (final configuration)"] + HEADLINE:
        print(f"\nConfusion matrix: {m}\n{confusion(df, pred, m)}")

    ev.sort_values("MAE").to_csv(os.path.join(args.out, "model_comparison.csv"), index=False)
    final.to_csv(os.path.join(args.out, "final_output_table.csv"), index=False)
    grid.to_csv(os.path.join(args.out, "campus_grid_predictions.csv"), index=False)
    allp = df[[LOCATION, PROVIDER] + COORDS + [TARGET]].join(pred)
    allp.to_csv(os.path.join(args.out, "all_model_predictions.csv"), index=False)
    workbook(df, pred, ev, final, grid, os.path.join(args.out, "Network_Quality_Results.xlsx"))
    figs = plots(df, pred, ev, grid, args.map, args.out)
    print(f"\nSaved tables, workbook and {len(figs)} figures to ./{args.out}/")


if __name__ == "__main__":
    main()
