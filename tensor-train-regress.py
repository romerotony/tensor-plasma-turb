"""Fit and validate a bounded PySR compression equation on decaying turbulence."""

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.special import expit

if TYPE_CHECKING:
  from pysr import PySRRegressor

FEATURES = ("epsilon", "mach_number", "density_contrast")
LOG_FEATURES = tuple(f"log_{name}" for name in FEATURES)
PLOT_EPSILONS = (0.01, 0.003162, 0.001)  # Match the analysis plots' color order.
STEADY_THRESHOLD = 0.1


def regression_metrics(data: pd.DataFrame) -> dict[str, float | int | None]:
  actual = data["compression_ratio"].to_numpy()
  residual = data["predicted_compression_ratio"].to_numpy() - actual
  relative_error = residual / actual
  variance = np.sum((actual - actual.mean()) ** 2)
  return {
    "n_records": len(data),
    "mae": float(np.mean(abs(residual))),
    "rmse": float(np.sqrt(np.mean(residual**2))),
    "relative_rmse_percent": float(100 * np.sqrt(np.mean(relative_error**2))),
    "median_relative_error": float(np.median(abs(relative_error))),
    "r2": float(1 - np.sum(residual**2) / variance) if variance else None,
  }


def plot_predictions(data: pd.DataFrame, output_dir: Path) -> None:
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  with plt.rc_context():
    sns.set_theme(style="darkgrid")
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    for split, group in data.groupby("split", sort=False):
      ax.scatter(
        group["compression_ratio"], group["predicted_compression_ratio"],
        s=12, alpha=0.35, label=split.capitalize(),
      )
    values = data[["compression_ratio", "predicted_compression_ratio"]].to_numpy()
    limits = [values.min(), values.max()]
    ax.plot(limits, limits, "--", color="0.4")
    ax.set(
      xscale="log", yscale="log", xlabel="Measured compression ratio",
      ylabel="Predicted compression ratio", title="Decay-phase compression fit and validation",
    )
    ax.legend()
    fig.savefig(output_dir / "predicted-vs-measured.png", dpi=180)
    plt.close(fig)


def stationary_averages(data: pd.DataFrame) -> pd.DataFrame:
  """Average from the first small Mach change until driving shuts off."""
  steady = []
  for _, run in data.groupby("simulation_path", sort=False):
    snapshots = run.sort_values(["time", "snapshot"]).drop_duplicates("time")
    driven = snapshots[snapshots["driving_off"].cummax().eq(0)]
    mach = driven["mach_number"]
    change = mach.diff().abs() / mach.abs().clip(lower=1e-300)
    stationary = driven[change.lt(STEADY_THRESHOLD).cummax()]
    rows = run[run["snapshot"].isin(stationary["snapshot"]) & run["epsilon"].isin(PLOT_EPSILONS)]
    steady.append(rows.drop_duplicates(["snapshot", "epsilon"]))
  return (
    pd.concat(steady or [data.iloc[:0]])
    .groupby(["simulation_path", "epsilon"], as_index=False)[["mach_number", "compression_ratio"]]
    .mean()
  )


def plot_stationary_compression(data: pd.DataFrame, output_dir: Path) -> None:
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  averages = stationary_averages(data)
  averages["ε"] = averages["epsilon"].map(lambda value: f"{value:g}")
  palette = dict(zip(map("{:g}".format, PLOT_EPSILONS), sns.color_palette("deep")[1:]))
  with plt.rc_context():
    sns.set_theme(
      style="darkgrid",
      context="notebook",
      rc={
        "axes.titleweight": "bold",
        "grid.alpha": 0.65,
        "grid.color": "0.65",
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
      },
    )
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    sns.lineplot(
      data=averages, x="mach_number", y="compression_ratio", hue="ε",
      hue_order=list(palette), palette=palette, estimator=None, errorbar=None,
      marker="o", ax=ax,
    )
    ax.set(
      yscale="log", xlabel="Average mean sonic Mach number",
      ylabel="Average measured compression ratio", title="Stationary-state compression (training)",
    )
    sns.despine(fig=fig)
    fig.savefig(output_dir / "stationary-mach-vs-compression.png", dpi=180)
    plt.close(fig)


def build_regressor(output: Path, lower: float, span: float) -> "PySRRegressor":
  from pysr import PySRRegressor

  return PySRRegressor(
    niterations=500,
    populations=15,
    maxsize=15,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["sqrt", "log"],
    nested_constraints={"sqrt": {"sqrt": 0}, "log": {"log": 0}},
    elementwise_loss=(
      f"loss(z, target) = begin r = expm1({lower} + {span} * (1 + tanh(z/2))/2 - target); "
      "2*r^2/(sqrt(1+r^2)+1) end"
    ),
    model_selection="best",
    precision=64,
    parallelism="serial",
    deterministic=True,
    random_state=42,
    output_directory=str(output / "pysr"),
  )


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--input-file", type=Path, default=Path("results/tt-analysis-training.pkl"),
    help="Training pickle (default: %(default)s).",
  )
  parser.add_argument(
    "--validation-file", type=Path, default=Path("results/tt-analysis-validation.pkl"),
    help="Pickle for scoring the selected equation without refitting (default: %(default)s).",
  )
  parser.add_argument("--output-dir", type=Path, default=Path("results/regression"))
  args = parser.parse_args(argv)
  from sympy import Symbol, log

  datasets = {
    "training": pd.DataFrame(pd.read_pickle(args.input_file.expanduser())),
    "validation": pd.DataFrame(pd.read_pickle(args.validation_file.expanduser())),
  }
  for split, data in datasets.items():
    data["split"] = split
    data["simulation_path"] = data["snapshot"].map(lambda path: str(Path(path).parent))

  stationary_training = datasets["training"]
  datasets = {split: data.loc[data["driving_off"].eq(1)].copy() for split, data in datasets.items()}
  train = datasets["training"]
  resolutions = pd.concat([data["resolution"] for data in datasets.values()])
  n = int(resolutions.unique().item())
  for data in datasets.values():
    data["density_contrast"] = data["density_std"] / data["density_mean"]

  output = args.output_dir.expanduser()
  output.mkdir(parents=True, exist_ok=True)
  lower = float(np.log(n / (n + 2)))
  span = float(np.log(n**2 / 3) - lower)
  inputs = {
    split: np.log(data[list(FEATURES)].to_numpy(dtype=float))
    for split, data in datasets.items()
  }
  model = build_regressor(output, lower, span)
  model.fit(
    inputs["training"], np.log(train["compression_ratio"].to_numpy()),
    variable_names=list(LOG_FEATURES),
  )
  index = int(model.get_best().name)
  latent = model.sympy(index=index).subs({
    Symbol(label): log(Symbol(name)) for label, name in zip(LOG_FEATURES, FEATURES)
  })
  equation = f"exp({lower} + {span}/(1 + exp(-({latent}))))"
  for split, data in datasets.items():
    prediction = model.predict(inputs[split], index=index)
    data["predicted_compression_ratio"] = np.exp(lower + span * expit(prediction))
  data = pd.concat(datasets.values(), ignore_index=True)
  per_run = pd.DataFrame([
    {"simulation_path": path, "split": split, **regression_metrics(group)}
    for (split, path), group in data.groupby(["split", "simulation_path"])
  ])
  metrics = {
    split: {
      **regression_metrics(group),
      "mean_run_relative_rmse_percent": float(
        per_run.loc[per_run["split"] == split, "relative_rmse_percent"].mean()
      ),
    }
    for split, group in datasets.items()
  }
  summary = {
    "features": FEATURES, "model_features": LOG_FEATURES, "resolution": n, "candidate_index": index,
    "equation_latent": str(latent), "equation_compression": equation,
    "loss": "pseudo-Huber on fractional compression error (scale 1)",
    "phase": "decay",
    "training_runs": sorted(train["simulation_path"].unique()),
    "validation_runs": sorted(datasets["validation"]["simulation_path"].unique()),
    "n_snapshots": int(data["snapshot"].nunique()),
    **metrics,
  }
  (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
  candidates = model.equations_[["complexity", "loss", "score", "equation"]]
  candidates.assign(selected=candidates.index == index).to_csv(
    output / "equations.csv", index_label="candidate"
  )
  per_run.to_csv(output / "per_simulation.csv", index=False)
  data.to_csv(output / "predictions.csv", index=False)
  plot_predictions(data, output)
  plot_stationary_compression(stationary_training, output)
  error_table = [f"{'Error metric':<30} {'Training':>10} {'Validation':>12}"]
  for label, key, scale in (
    ("Mean per-run relative RMSE", "mean_run_relative_rmse_percent", 1),
    ("Pooled relative RMSE", "relative_rmse_percent", 1),
    ("Median relative error", "median_relative_error", 100),
  ):
    training = scale * metrics["training"][key]
    validation = scale * metrics["validation"][key]
    error_table.append(f"{label:<30} {training:9.2f}% {validation:11.2f}%")
  print(
    "\n=== PySR regression results (decay only) ===\n"
    f"Training   : {len(summary['training_runs'])} simulations | {len(train):,} records\n"
    f"Validation : {len(summary['validation_runs'])} simulations | "
    f"{len(datasets['validation']):,} records\n"
    "\nSelected equation (rounded; log = natural log):\n"
    f"  z = {latent.evalf(6)}\n"
    f"  compression_ratio = exp({lower:.6g} + {span:.6g} / (1 + exp(-z)))\n"
    f"\n{'\n'.join(error_table)}\n"
    f"\nFull-precision equation and metrics: {output / 'summary.json'}",
    flush=True,
  )


if __name__ == "__main__":
  main()
