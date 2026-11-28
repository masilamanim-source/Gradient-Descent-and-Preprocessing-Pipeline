"""Weekend Challenge 2: Gradient Descent and Preprocessing Pipeline.

Part A: linear regression trained by gradient descent (NumPy only), MSE loss,
        gradient computed in code, learning-rate comparison, check vs sklearn
        and the normal equation.
Part B: preprocessing + feature-engineering pipeline (imputation, scaling,
        encoding) on a tabular dataset, before/after comparison with a
        train/test split and no data leakage.

Run:  python gd_pipeline.py
Outputs: loss_curves.png, results.txt (also printed to the console).
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
OUT = []


def log(*args):
    line = " ".join(str(a) for a in args)
    print(line)
    OUT.append(line)


# --------------------------------------------------------------------------
# Dataset (synthetic, generated here with a fixed seed -> fully reproducible)
# --------------------------------------------------------------------------
def make_dataset(n=2000, seed=SEED):
    """Synthetic house-price table with missing values and categorical columns.

    Generated in code (no download needed) so the script runs anywhere.
    The target has mild non-linearities (log distance, age^2, area per bedroom)
    so that feature engineering has something real to capture.
    """
    rng = np.random.default_rng(seed)
    area = rng.normal(120, 35, n).clip(35, 300)
    bedrooms = np.clip(np.round(area / 40 + rng.normal(0, 0.8, n)), 1, 6)
    age = rng.gamma(2.0, 12.0, n).clip(0, 100)
    dist = rng.gamma(2.5, 4.0, n).clip(0.5, 40)
    neigh = rng.choice(["Downtown", "Suburb", "Riverside", "Industrial"], n, p=[0.2, 0.4, 0.25, 0.15])
    heating = rng.choice(["gas", "electric", "heat_pump"], n, p=[0.5, 0.3, 0.2])

    neigh_eff = pd.Series(neigh).map(
        {"Downtown": 60, "Suburb": 20, "Riverside": 45, "Industrial": -25}
    ).to_numpy()
    heat_eff = pd.Series(heating).map({"gas": 0, "electric": -8, "heat_pump": 12}).to_numpy()

    price = (
        50
        + 1.8 * area
        + 25 * (area / bedrooms)
        - 0.015 * age**2
        - 40 * np.log(dist)
        + neigh_eff
        + heat_eff
        + rng.normal(0, 12, n)
    )  # price in thousands

    df = pd.DataFrame(
        {
            "area_m2": area.round(1),
            "bedrooms": bedrooms,
            "age_years": age.round(1),
            "dist_centre_km": dist.round(2),
            "neighbourhood": neigh,
            "heating": heating,
            "price_k": price.round(1),
        }
    )
    # inject missing values (~8% in several columns)
    for col, frac in [("area_m2", 0.08), ("age_years", 0.10), ("dist_centre_km", 0.06),
                      ("neighbourhood", 0.07), ("heating", 0.05)]:
        idx = rng.choice(n, int(frac * n), replace=False)
        df.loc[idx, col] = np.nan
    return df


# --------------------------------------------------------------------------
# Part A: linear regression with gradient descent (NumPy only)
# --------------------------------------------------------------------------
def mse_loss(X, y, w, b):
    """Mean squared error: (1/n) * sum((Xw + b - y)^2)."""
    err = X @ w + b - y
    return float(np.mean(err**2))


def gradients(X, y, w, b):
    """Gradient of the MSE loss.
    L = (1/n) * sum(e^2), e = Xw + b - y
    dL/dw = (2/n) * X^T e ,  dL/db = (2/n) * sum(e)
    """
    n = X.shape[0]
    err = X @ w + b - y
    return (2.0 / n) * (X.T @ err), (2.0 / n) * float(np.sum(err))


def gradient_descent(X, y, lr=0.1, n_iter=500):
    w = np.zeros(X.shape[1])
    b = 0.0
    history = []
    for _ in range(n_iter):
        history.append(mse_loss(X, y, w, b))
        dw, db = gradients(X, y, w, b)
        w -= lr * dw
        b -= lr * db
    history.append(mse_loss(X, y, w, b))
    return w, b, np.array(history)


def part_a():
    log("=" * 60)
    log("PART A: Gradient descent linear regression (NumPy only)")
    log("=" * 60)
    df = make_dataset().dropna(subset=["area_m2", "bedrooms", "age_years", "dist_centre_km"])
    feats = ["area_m2", "bedrooms", "age_years", "dist_centre_km"]
    X = df[feats].to_numpy(dtype=float)
    y = df["price_k"].to_numpy(dtype=float)
    # standardise features so GD converges (fit on all data is fine here: Part A
    # only studies optimisation, no generalisation claim is made)
    Xs = (X - X.mean(axis=0)) / X.std(axis=0)

    # numerical check of the analytic gradient
    w0, b0 = np.random.default_rng(0).normal(size=Xs.shape[1]), 0.3
    dw, db = gradients(Xs, y, w0, b0)
    eps = 1e-5
    num = np.array([(mse_loss(Xs, y, w0 + eps * np.eye(len(w0))[i], b0)
                     - mse_loss(Xs, y, w0 - eps * np.eye(len(w0))[i], b0)) / (2 * eps)
                    for i in range(len(w0))])
    log(f"Gradient check (max |analytic - numeric|): {np.max(np.abs(dw - num)):.2e}")

    lrs = [0.001, 0.01, 0.1, 0.5]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    results = {}
    for lr in lrs:
        w, b, hist = gradient_descent(Xs, y, lr=lr, n_iter=500)
        results[lr] = (w, b, hist)
        ax[0].plot(hist, label=f"lr={lr}")
        ax[1].plot(hist, label=f"lr={lr}")
        log(f"lr={lr:<6} final MSE={hist[-1]:.4f}  (start {hist[0]:.1f})")
    ax[0].set(title="Loss vs iterations", xlabel="iteration", ylabel="MSE")
    ax[1].set(title="Loss vs iterations (log y)", xlabel="iteration", ylabel="MSE", yscale="log")
    ax[0].legend()
    plt.tight_layout()
    plt.savefig("loss_curves.png", dpi=130)
    log("Saved loss_curves.png")
    best = min(h[-1] for _, _, h in results.values())
    for lr, (_, _, h) in results.items():
        hit = np.where(h <= best * 1.01)[0]
        log(f"lr={lr:<6} iterations to get within 1% of best loss: {hit[0] if len(hit) else 'not reached in 500'}")
    log("Comment: lr=0.001 is too small (far from the minimum after 500 steps); lr=0.01")
    log("is steady but still not converged; lr=0.1 and 0.5 reach the minimum quickly, 0.5")
    log("fastest. A rate that is too large would overshoot and diverge, so the best rate")
    log("is the largest one that still decreases the loss smoothly.")

    # verify against sklearn and the normal equation (best lr, more iterations)
    w, b, _ = gradient_descent(Xs, y, lr=0.1, n_iter=2000)
    sk = LinearRegression().fit(Xs, y)
    Xb = np.c_[np.ones(len(Xs)), Xs]
    theta = np.linalg.solve(Xb.T @ Xb, Xb.T @ y)  # normal equation
    log("\nVerification (standardised features):")
    log("  GD weights        :", np.round(w, 5), " bias:", round(b, 5))
    log("  sklearn weights   :", np.round(sk.coef_, 5), " bias:", round(float(sk.intercept_), 5))
    log("  normal-eq weights :", np.round(theta[1:], 5), " bias:", round(float(theta[0]), 5))
    log(f"  max |GD - sklearn| weight diff : {np.max(np.abs(w - sk.coef_)):.2e}")
    log(f"  |GD - sklearn| bias diff       : {abs(b - sk.intercept_):.2e}")
    log(f"  MSE GD={mse_loss(Xs, y, w, b):.5f}  sklearn={mse_loss(Xs, y, sk.coef_, sk.intercept_):.5f}")


# --------------------------------------------------------------------------
# Part B: preprocessing + feature engineering pipeline
# --------------------------------------------------------------------------
def add_features(df):
    """Engineered features. NaN-safe: missing inputs give NaN, imputed later."""
    df = df.copy()
    df["area_per_bedroom"] = df["area_m2"] / df["bedrooms"]
    df["age_squared"] = df["age_years"] ** 2
    df["log_dist"] = np.log(df["dist_centre_km"])
    return df


def part_b():
    log("\n" + "=" * 60)
    log("PART B: Preprocessing + feature engineering pipeline")
    log("=" * 60)
    df = make_dataset()
    log("Missing values per column:")
    log(df.isna().sum().to_string())

    X = df.drop(columns="price_k")
    y = df["price_k"]
    # split FIRST; every fit below happens on the training part only (no leakage)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=SEED)

    base_num = ["area_m2", "bedrooms", "age_years", "dist_centre_km"]
    cat = ["neighbourhood", "heating"]
    eng_num = base_num + ["area_per_bedroom", "age_squared", "log_dist"]

    # BASELINE: numeric columns only, mean imputation, no scaling, no encoding
    baseline = Pipeline([
        ("prep", ColumnTransformer([("num", SimpleImputer(strategy="mean"), base_num)])),
        ("model", LinearRegression()),
    ])

    # IMPROVED: engineered features + median imputation + scaling +
    #           most-frequent imputation + one-hot encoding of categoricals
    improved = Pipeline([
        ("features", FunctionTransformer(add_features)),
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), eng_num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ])),
        ("model", LinearRegression()),
    ])

    # Ablation: scaling/imputation/encoding only (no engineered features)
    no_eng = Pipeline([
        ("prep", ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), base_num),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ])),
        ("model", LinearRegression()),
    ])

    log(f"\nTrain rows: {len(X_tr)}, test rows: {len(X_te)}")
    log(f"{'model':<44}{'R2 test':>9}{'RMSE test':>11}")
    scores = {}
    for name, pipe in [("Baseline (numeric only, mean impute)", baseline),
                       ("+ scaling, imputation, one-hot (no new feats)", no_eng),
                       ("+ engineered features (full pipeline)", improved)]:
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        r2 = r2_score(y_te, pred)
        rmse = mean_squared_error(y_te, pred) ** 0.5
        scores[name] = (r2, rmse)
        log(f"{name:<44}{r2:>9.4f}{rmse:>11.3f}")

    log("\nEngineered features: area_per_bedroom, age_squared, log_dist.")
    log("Interpretation: scaling/imputation/one-hot alone gives only a small gain over the")
    log("baseline (a linear model on raw columns already captures the main linear trends),")
    log("while the engineered features (area per bedroom, age squared, log distance) give a")
    log("large gain because the true relationships are curved and a linear model cannot")
    log("learn that from raw columns. No leakage: the split happens before any fitting, and")
    log("imputers, scaler and encoder live inside the Pipeline so they are fit on training")
    log("data only.")


if __name__ == "__main__":
    part_a()
    part_b()
    with open("results.txt", "w") as f:
        f.write("\n".join(OUT))
