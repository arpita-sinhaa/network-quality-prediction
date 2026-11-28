"""
Linear Regression baseline for the Network Quality Prediction project.

Task
    Predict the average perceived network rating (1-5) of a (provider, campus
    location) pair from the location's grid coordinates (a, b) and the provider.

Data
    "Provider_Summary" sheet of the project workbook: one row per (provider,
    location), i.e. 18 rows (3 providers x 6 locations). Same table and same 18
    targets as the IDW, KNN and Random Forest evaluations.

Model
    scikit-learn LinearRegression with an intercept:
        rating = b0 + b1*a + b2*b + b3*[Jio] + b4*[Vi]        (Airtel = reference)
    A global linear surface over the campus grid plus a constant offset per provider.

Preprocessing
    Provider is one-hot encoded (no arbitrary 0/1/2 codes). One category is dropped
    (drop="first", Airtel): with an intercept, three full dummies are perfectly
    collinear, so their coefficients would not be identifiable. Predictions do not
    change, only the interpretability of the coefficients (verified below).
    a and b are not scaled: with an intercept, ordinary least squares predictions
    are unchanged by rescaling the features (verified below), and unscaled
    coefficients stay readable ("rating change per grid unit"). The encoder lives
    inside the pipeline, so it is fitted on the training rows of each fold only.

Validation
    Leave-one-location-out, identical to knn_regression.py and random_forest.py: all
    three providers' rows of one location are hidden together, the model is fitted
    on the other five locations (15 rows) and predicts the hidden location. Six folds
    give one out-of-fold prediction for each of the 18 observations.

No tuning
    Ordinary least squares has no hyperparameters, so nothing is selected on the
    held-out data. Its leave-one-location-out score is therefore directly comparable
    to the nested-CV scores of the other models (which also contain no selection
    optimism), and to the fixed-setting scores. It is NOT comparable to scores that
    were tuned on the same 18 points (labelled exploratory in the comparison).

Comparison
    IDW, KNN and Random Forest numbers are not copied. Their per-observation
    predictions, saved by random_forest.py, are loaded, checked to be the same 18
    observations with the same targets, and their MAE/RMSE are recomputed from those
    predictions and cross-checked against the saved summary.

Run
    python linear_regression.py --data Network_Prediction_Data.xlsx
    (keep knn_regression.py in the same folder; its data loading and metrics are
    reused. The comparison step reads rf_results/ produced by random_forest.py.)
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    import knn_regression as base
except ImportError as exc:
    raise SystemExit("linear_regression.py reuses the data loading and metrics from "
                     "knn_regression.py. Keep both files in the same folder.") from exc

COORDS, PROVIDER, LOCATION, TARGET = base.COORDS, base.PROVIDER, base.LOCATION, base.TARGET
metrics = base.metrics

MODEL = "Linear Regression (a, b, provider)"
MODEL_CLIPPED = "Linear Regression, predictions clipped to [1, 5] (diagnostic)"
RATING_MIN, RATING_MAX = 1.0, 5.0
NESTED_REFERENCES = {
    "IDW nested": "IDW, p tuned in nested CV",
    "KNN nested": "KNN combined, uniform, k tuned in nested CV",
    "RF nested": "RF combined, tuned in nested CV",
}
HEADLINE = {MODEL, *NESTED_REFERENCES.values()}
HYPERPARAMETERS = {
    "untuned": "fixed in advance, not tuned",
    "tuned on same data": "selected on the same 18 points (optimistic)",
    "nested CV": "selected by nested CV (inner leave-one-location-out on training locations only)",
    "no hyperparameters": "none (ordinary least squares)",
}


# ---------------------------------------------------------------- model

def make_lr(use_coords=True, use_provider=True, drop_first=True, scale=False):
    """The arguments other than the defaults exist only for the verification checks."""
    parts = []
    if use_coords:
        parts.append(("coords", StandardScaler() if scale else "passthrough", COORDS))
    if use_provider:
        parts.append(("provider", OneHotEncoder(drop="first" if drop_first else None, sparse_output=False),
                      [PROVIDER]))
    return Pipeline([("prep", ColumnTransformer(parts)), ("lr", LinearRegression(fit_intercept=True))])


def coefficients(model):
    names = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
    return {"intercept": float(model.named_steps["lr"].intercept_),
            **dict(zip(names, map(float, model.named_steps["lr"].coef_)))}


def lolo(df, **cfg):
    """Leave-one-location-out. Returns out-of-fold predictions, the fold number of each
    row, and the coefficients of every fold's model."""
    pred = pd.Series(index=df.index, dtype=float)
    fold = pd.Series(0, index=df.index, dtype=int)
    fits = []
    for number, (tr, te) in enumerate(LeaveOneGroupOut().split(df, groups=df[LOCATION]), start=1):
        train, test = df.iloc[tr], df.iloc[te]
        model = make_lr(**cfg).fit(train, train[TARGET])
        pred.iloc[te] = model.predict(test)
        fold.iloc[te] = number
        fits.append({"fold": number, "held_out_location": test[LOCATION].iloc[0], **coefficients(model)})
    return pred, fold, pd.DataFrame(fits)


def outside_training_range(df):
    """True where the held-out location lies outside the bounding box of the training
    coordinates in the same fold, i.e. the model has to extrapolate. Depends only on
    the coordinates and the split, never on predictions or errors."""
    flag = pd.Series(False, index=df.index)
    for tr, te in LeaveOneGroupOut().split(df, groups=df[LOCATION]):
        low, high = df.iloc[tr][COORDS].min(), df.iloc[tr][COORDS].max()
        flag.iloc[te] = ((df.iloc[te][COORDS] < low) | (df.iloc[te][COORDS] > high)).any(axis=1).to_numpy()
    return flag


def prediction_table(df, pred, fold, outside):
    out = df[[PROVIDER, LOCATION] + COORDS + [TARGET]].rename(columns={TARGET: "actual"}).copy()
    out.insert(0, "fold", fold)
    out["predicted"] = pred
    out["error"] = pred - df[TARGET]
    out["abs_error"] = out["error"].abs()
    out["outside_1_5"] = (pred < RATING_MIN) | (pred > RATING_MAX)
    out["outside_training_range"] = outside
    return out.sort_values(["fold", PROVIDER]).reset_index(drop=True)


def breakdown(df, pred, variant, outside):
    rows = [{"Variant": variant, "Scope": "Overall", "Group": "all", "n": len(df),
             **metrics(df[TARGET], pred), "n_predictions_outside_1_5": int(((pred < RATING_MIN) | (pred > RATING_MAX)).sum())}]
    for scope, column in (("Provider", PROVIDER), ("Location", LOCATION)):
        for group, index in df.groupby(column).groups.items():
            rows.append({"Variant": variant, "Scope": scope, "Group": group, "n": len(index),
                         **metrics(df.loc[index, TARGET], pred.loc[index])})
    for group, index in (("inside training coordinate range", df.index[~outside]),
                         ("outside training coordinate range", df.index[outside])):
        rows.append({"Variant": variant, "Scope": "Geometry", "Group": group, "n": len(index),
                     **metrics(df.loc[index, TARGET], pred.loc[index])})
    return rows


def mae_by_provider(df, pred):
    return {f"MAE_{p}": float(np.mean(np.abs(pred[df[PROVIDER] == p] - df.loc[df[PROVIDER] == p, TARGET])))
            for p in sorted(df[PROVIDER].unique())}


# ---------------------------------------------------------------- verification

def design(frame, providers, with_all_dummies=False):
    """Hand-built design matrix: intercept, a, b and provider dummies (first provider is the reference)."""
    columns = [np.ones(len(frame)), frame["a"].to_numpy(float), frame["b"].to_numpy(float)]
    for p in (providers if with_all_dummies else providers[1:]):
        columns.append((frame[PROVIDER] == p).to_numpy(float))
    return np.column_stack(columns)


def verify(df):
    """Protocol, leakage and encoding checks on the real data. Exits non-zero on any failure."""
    failures = []

    def check(name, ok, detail):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        if not ok:
            failures.append(name)

    providers = sorted(df[PROVIDER].unique())
    locations = sorted(df[LOCATION].unique())
    splits = list(LeaveOneGroupOut().split(df, groups=df[LOCATION]))

    held = [df.iloc[te][LOCATION].unique().tolist() for _, te in splits]
    once = sorted(i for _, te in splits for i in te) == list(range(len(df)))
    check("six folds, one whole location each",
          len(splits) == 6 and all(len(h) == 1 for h in held) and sorted(h[0] for h in held) == locations
          and all(len(te) == 3 and set(df.iloc[te][PROVIDER]) == set(providers) for _, te in splits),
          f"{len(splits)} folds; held out {[h[0] for h in held]}; 3 rows (all providers) each")
    check("every observation held out exactly once", once, f"{sum(len(te) for _, te in splits)} predictions for {len(df)} rows")
    check("held-out location and coordinates never in training",
          all(set(df.iloc[tr][LOCATION]).isdisjoint(df.iloc[te][LOCATION])
              and set(zip(df.iloc[tr].a, df.iloc[tr].b)).isdisjoint(set(zip(df.iloc[te].a, df.iloc[te].b)))
              and len(tr) == 15 for tr, te in splits), "15 training rows from 5 locations in every fold")

    pred, _, _ = lolo(df)
    worst = 0.0
    for tr, te in splits:
        train, test = df.iloc[tr], df.iloc[te]
        beta, *_ = np.linalg.lstsq(design(train, providers), train[TARGET].to_numpy(), rcond=None)
        worst = max(worst, float(np.max(np.abs(design(test, providers) @ beta - pred.iloc[te].to_numpy()))))
    check("independent numpy least squares on training rows only reproduces every fold's predictions",
          worst < 1e-9, f"max difference {worst:.1e} (fit used the training rows only; dummy encoding is correct)")

    no_vi = df[(df[LOCATION] != locations[0]) & (df[PROVIDER] != "Vi")]
    try:
        make_lr().fit(no_vi, no_vi[TARGET]).predict(df[df[PROVIDER] == "Vi"])
        raised = False
    except ValueError:
        raised = True
    check("encoder knows only the categories of its training rows", raised,
          "predicting a provider absent from the training rows raises instead of being silently encoded")

    full = design(df, providers, with_all_dummies=True)
    dropped = design(df, providers)
    full_pred, _, _ = lolo(df, drop_first=False)
    check("dummy variable trap avoided by dropping one provider",
          np.linalg.matrix_rank(full) < full.shape[1] and np.linalg.matrix_rank(dropped) == dropped.shape[1]
          and float(np.max(np.abs(full_pred - pred))) < 1e-8,
          f"intercept + 3 dummies: rank {np.linalg.matrix_rank(full)} of {full.shape[1]} columns (collinear); "
          f"drop one: rank {np.linalg.matrix_rank(dropped)} of {dropped.shape[1]}; predictions identical "
          f"(max diff {float(np.max(np.abs(full_pred - pred))):.1e})")

    scaled_pred, _, _ = lolo(df, scale=True)
    check("scaling the coordinates changes nothing", float(np.max(np.abs(scaled_pred - pred))) < 1e-8,
          f"max prediction difference {float(np.max(np.abs(scaled_pred - pred))):.1e}")

    provider_only, _, _ = lolo(df, use_coords=False)
    gap = float(np.max(np.abs(provider_only - base.mean_baseline(df))))
    check("pipeline agrees with the existing code (provider-only regression = provider-mean baseline)",
          gap < 1e-9, f"max difference {gap:.1e}, MAE {metrics(df[TARGET], provider_only)['MAE']:.4f}")

    if failures:
        raise SystemExit(f"Verification failed: {failures}")
    print("All verification checks passed.")


# ---------------------------------------------------------------- comparison with existing models

def load_reference(df, pred_path, summary_path):
    """Per-observation predictions of the existing models, aligned to df, with integrity checks."""
    ref = pd.read_csv(pred_path)
    key = [PROVIDER, LOCATION]
    if ref.duplicated(key).any():
        raise SystemExit(f"{pred_path}: duplicate (provider, location) rows")
    ref = ref.set_index(key)
    aligned = ref.reindex(pd.MultiIndex.from_frame(df[key]))
    if aligned.isna().any().any():
        raise SystemExit(f"{pred_path} does not cover the same 18 observations as the dataset")
    if not (np.allclose(aligned["avg_rating"].to_numpy(), df[TARGET].to_numpy(), atol=1e-9)
            and np.allclose(aligned["a"].to_numpy(), df["a"].to_numpy())
            and np.allclose(aligned["b"].to_numpy(), df["b"].to_numpy())):
        raise SystemExit(f"{pred_path}: targets or coordinates differ from the dataset")
    aligned.index = df.index
    models = [c for c in aligned.columns if c not in COORDS + [TARGET]]

    saved = pd.read_csv(summary_path).set_index("Model")
    rows, worst = [], 0.0
    for name in models:
        m = metrics(df[TARGET], aligned[name])
        worst = max(worst, abs(m["MAE"] - saved.at[name, "MAE"]), abs(m["RMSE"] - saved.at[name, "RMSE"]))
        rows.append({"Model": name, "Evidence": saved.at[name, "Evidence"], **m, **mae_by_provider(df, aligned[name])})
    print(f"Reference predictions: {len(models)} models, same 18 observations and targets as the dataset.")
    print(f"MAE/RMSE recomputed from the saved predictions vs {os.path.basename(summary_path)}: "
          f"max difference {worst:.1e} ({'consistent' if worst < 1e-9 else 'MISMATCH'})")
    if worst >= 1e-9:
        raise SystemExit("Saved predictions and saved summary disagree; do not compare until resolved.")
    return aligned[models], pd.DataFrame(rows), os.path.basename(pred_path)


def describe(name, evidence):
    family = ("IDW" if name.startswith("IDW") else "KNN" if name.startswith("KNN")
              else "Random Forest" if name.startswith("RF") else "Linear Regression" if name.startswith("Linear")
              else "Reference baseline")
    same_provider_only = name.startswith("IDW") or "per provider" in name or name.startswith("Provider mean")
    return {
        "Family": family,
        "Model": name,
        "Training rows per fold": ("5 (same provider, 5 other locations)" if same_provider_only
                                   else "15 (3 providers x 5 other locations)"),
        "Validation": ("leave-one-location-out, 6 folds, applied within each provider" if same_provider_only
                       else "leave-one-location-out, 6 folds, whole location held out"),
        "Hyperparameters": HYPERPARAMETERS[evidence],
        "Comparability": ("Exploratory (optimistic: tuned on the same 18 points)" if evidence == "tuned on same data"
                          else "Comparable (nothing selected on the held-out data)"),
        "Headline four-model row": "Yes" if name in HEADLINE else "",
    }


# ---------------------------------------------------------------- reporting

def show(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def table(frame):
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main():
    ap = argparse.ArgumentParser(description="Linear Regression baseline")
    ap.add_argument("--data", help="Path to the project workbook (.xlsx)")
    ap.add_argument("--out", default="lr_results", help="Folder for the saved result tables")
    ap.add_argument("--reference-predictions", default=os.path.join("rf_results", "rf_vs_baselines_predictions.csv"),
                    help="Per-observation IDW/KNN/RF predictions saved by random_forest.py")
    ap.add_argument("--reference-summary", default=os.path.join("rf_results", "rf_vs_baselines_summary.csv"),
                    help="Matching summary used to cross-check the recomputed metrics")
    args = ap.parse_args()

    df = base.load_summary(base.find_data_file(args.data))
    y = df[TARGET]

    show("DATA AND SETUP")
    fitted = make_lr().fit(df, y)
    encoder = fitted.named_steps["prep"].named_transformers_["provider"]
    print(f"{len(df)} rows = {df[PROVIDER].nunique()} providers x {df[LOCATION].nunique()} locations "
          f"(one average rating per pair)")
    print(f"Target: {TARGET} | model inputs after preprocessing: "
          f"{fitted.named_steps['prep'].get_feature_names_out().tolist()} + intercept")
    print(f"Reference provider (dropped dummy): {encoder.categories_[0][encoder.drop_idx_[0]]} | "
          f"scaling: none (OLS predictions are scale invariant) | hyperparameters: none")

    show("1. VERIFICATION (protocol, leakage and encoding checks on the real data)")
    verify(df)

    show("2. LINEAR REGRESSION, LEAVE-ONE-LOCATION-OUT: every held-out observation")
    pred, fold, fold_coefs = lolo(df)
    outside = outside_training_range(df)
    predictions = prediction_table(df, pred, fold, outside)
    table(predictions)
    clipped = pred.clip(RATING_MIN, RATING_MAX)
    overall, overall_clipped = metrics(y, pred), metrics(y, clipped)
    print(f"\nOverall: MAE {overall['MAE']:.4f}  RMSE {overall['RMSE']:.4f}")
    print(f"Predictions outside the valid 1-5 range: {int(predictions['outside_1_5'].sum())} of {len(df)} "
          f"(min {pred.min():.2f}, max {pred.max():.2f})")
    print(f"Diagnostic, clipped to [1, 5]: MAE {overall_clipped['MAE']:.4f}  RMSE {overall_clipped['RMSE']:.4f}")
    print("MAE by provider:", {k.replace("MAE_", ""): round(v, 4) for k, v in mae_by_provider(df, pred).items()})
    print("MAE by held-out location:",
          {k: round(float(v), 3) for k, v in (pred - y).abs().groupby(df[LOCATION]).mean().items()})
    print(f"Held-out locations outside the training coordinate range (extrapolation): "
          f"{sorted(df.loc[outside, LOCATION].unique())}")
    print(f"MAE where the held-out location is inside the training range: {(pred - y).abs()[~outside].mean():.4f} "
          f"({int((~outside).sum())} observations) | outside: {(pred - y).abs()[outside].mean():.4f} "
          f"({int(outside.sum())} observations)")

    show("3. COEFFICIENTS (what the linear surface looks like)")
    full_fit = {"fold": 0, "held_out_location": "none (all 18 rows, descriptive only)", **coefficients(fitted)}
    all_coefs = pd.concat([fold_coefs, pd.DataFrame([full_fit])], ignore_index=True)
    table(all_coefs)
    print("Fold rows: model fitted without that location. Provider terms are relative to the reference provider.")

    summary = pd.DataFrame(breakdown(df, pred, MODEL, outside) + breakdown(df, clipped, MODEL_CLIPPED, outside))
    summary["n_predictions_outside_1_5"] = summary["n_predictions_outside_1_5"].astype("Int64")

    os.makedirs(args.out, exist_ok=True)
    predictions.to_csv(os.path.join(args.out, "lr_predictions.csv"), index=False)
    summary.to_csv(os.path.join(args.out, "lr_performance_summary.csv"), index=False)
    all_coefs.to_csv(os.path.join(args.out, "lr_fold_coefficients.csv"), index=False)

    show("4. FOUR-MODEL COMPARISON ON THE SAME 18 HELD-OUT OBSERVATIONS")
    if not (os.path.exists(args.reference_predictions) and os.path.exists(args.reference_summary)):
        print(f"Reference files not found ({args.reference_predictions}, {args.reference_summary}); "
              "comparison skipped. Run random_forest.py first or pass --reference-predictions/--reference-summary.")
        print(f"\nSaved result tables to ./{args.out}/")
        return
    reference, ref_metrics, source = load_reference(df, args.reference_predictions, args.reference_summary)

    rows = []
    for _, r in ref_metrics.iterrows():
        rows.append({**describe(r["Model"], r["Evidence"]), "MAE": r["MAE"], "RMSE": r["RMSE"],
                     **{c: r[c] for c in r.index if c.startswith("MAE_")},
                     "Source": f"recomputed from {source}; cross-checked against the saved summary"})
    for name, p in ((MODEL, pred), (MODEL_CLIPPED, clipped)):
        rows.append({**describe(name, "no hyperparameters"), **metrics(y, p), **mae_by_provider(df, p),
                     "Source": "computed in this run (linear_regression.py)"})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(os.path.join(args.out, "four_model_comparison.csv"), index=False)

    cols = ["Family", "Model", "MAE", "RMSE"]
    comparable = comparison["Comparability"].str.startswith("Comparable")
    print("Headline: the nested-CV model of each family plus Linear Regression (no hyperparameters).")
    print("KNN, RF and LR share the same combined (a, b, provider) features; IDW is fitted within each provider.")
    table(comparison[comparison["Headline four-model row"] == "Yes"].sort_values("MAE")[cols])
    print("\nAll comparable rows: nothing selected on the held-out data (nested CV, fixed settings, or no hyperparameters)")
    table(comparison[comparable].sort_values("MAE")[cols])
    print("\nExploratory: tuned on the same 18 points, so optimistic and not comparable with the rows above")
    table(comparison[~comparable].sort_values("MAE")[cols])

    models = {MODEL: pred, **{label: reference[name] for label, name in NESTED_REFERENCES.items() if name in reference}}
    print("\nMAE by held-out location (Linear Regression and the nested-CV models):")
    print(pd.DataFrame({k: (v - y).abs().groupby(df[LOCATION]).mean() for k, v in models.items()})
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nMAE by geometry of the held-out location (inside vs outside the training coordinate range):")
    print(pd.DataFrame({k: {"inside": (v - y).abs()[~outside].mean(), "outside": (v - y).abs()[outside].mean()}
                        for k, v in models.items()}).T.to_string(float_format=lambda v: f"{v:.3f}"))
    lr_err = (pred - y).abs()
    for label, name in NESTED_REFERENCES.items():
        if name in reference:
            other = (reference[name] - y).abs()
            wins, losses = int((lr_err < other - 1e-9).sum()), int((lr_err > other + 1e-9).sum())
            print(f"Linear Regression vs {label}: LR better on {wins}, {label.split()[0]} better on {losses}, "
                  f"tied on {len(df) - wins - losses} of {len(df)} observations")
    print(f"\nSaved result tables to ./{args.out}/")


if __name__ == "__main__":
    sys.exit(main())
