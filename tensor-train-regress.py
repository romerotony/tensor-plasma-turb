"""Fit and validate a PySR log-compression equation on decaying turbulence."""

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

from common.plots import plot_validation_rmse

if TYPE_CHECKING:
  from pysr import PySRRegressor

FEATURES = ("mach_number", "max_mach_number_so_far", "epsilon")
PLOT_EPSILONS = (0.01, 0.003162, 0.001)  # Match the analysis plots' color order.
STEADY_THRESHOLD = 0.1

FRACTIONAL_ERROR_LOSS = """
function loss(log_prediction, log_target)
    relative_error = abs(expm1(log_prediction - log_target))
    if !isfinite(relative_error)
        return relative_error
    end
    scale = hypot(one(relative_error), relative_error) + 1
    return 2 * (relative_error / scale) * relative_error
end
"""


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
        group["compression_ratio"],
        group["predicted_compression_ratio"],
        s=12,
        alpha=0.35,
        label=split.capitalize(),
      )
    values = data[["compression_ratio", "predicted_compression_ratio"]].to_numpy()
    limits = [values.min(), values.max()]
    ax.plot(limits, limits, "--", color="0.4")
    ax.set(
      xscale="log",
      yscale="log",
      xlabel="Measured compression ratio",
      ylabel="Predicted compression ratio",
      title="Decay-phase compression fit and validation",
    )
    ax.legend()
    fig.savefig(output_dir / "predicted-vs-measured.png", dpi=180)
    plt.close(fig)


def stationary_averages(data: pd.DataFrame) -> pd.DataFrame:
  """Average from the first small Mach change until driving shuts off."""
  stationary_records = []
  for _, run in data.groupby("simulation_path", sort=False):
    snapshots = run.sort_values(["time", "snapshot"]).drop_duplicates("time")
    driven = snapshots[snapshots["driving_off"].cummax().eq(0)]
    mach = driven["mach_number"]
    change = mach.diff().abs() / mach.abs().clip(lower=1e-300)
    stationary = driven[change.lt(STEADY_THRESHOLD).cummax()]
    stationary_mask = run["snapshot"].isin(stationary["snapshot"])
    plot_mask = run["epsilon"].isin(PLOT_EPSILONS)
    rows = run.loc[stationary_mask & plot_mask]
    stationary_records.append(rows.drop_duplicates(["snapshot", "epsilon"]))
  stationary = pd.concat(stationary_records or [data.iloc[:0]])
  groups = stationary.groupby(["simulation_path", "epsilon"], as_index=False)
  return groups[["mach_number", "compression_ratio"]].mean()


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
      data=averages,
      x="mach_number",
      y="compression_ratio",
      hue="ε",
      hue_order=list(palette),
      palette=palette,
      estimator=None,
      errorbar=None,
      marker="o",
      ax=ax,
    )
    ax.set(
      yscale="log",
      xlabel="Average Mean Sonic Mach Number",
      ylabel="Average Compression Ratio",
      title="Stationary State Compression",
    )
    sns.despine(fig=fig)
    fig.savefig(output_dir / "stationary-mach-vs-compression.png", dpi=180)
    plt.close(fig)


def build_regressor(output: Path) -> "PySRRegressor":
  from pysr import PySRRegressor
  from sympy import tanh

  return PySRRegressor(
    niterations=500,
    populations=15,
    maxsize=15,
    binary_operators=["+", "-", "*", "/"],
    unary_operators=["sqrt", "log", "sigmoid(x) = (1 + tanh(x / 2)) / 2"],
    extra_sympy_mappings={"sigmoid": lambda x: (1 + tanh(x / 2)) / 2},
    nested_constraints={"sqrt": {"sqrt": 0}, "log": {"log": 0}, "sigmoid": {"sigmoid": 0}},
    elementwise_loss=FRACTIONAL_ERROR_LOSS,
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
    "--input-file",
    type=Path,
    default=Path("results/tt-analysis-training.pkl"),
    help="Training pickle (default: %(default)s).",
  )
  parser.add_argument(
    "--validation-file",
    type=Path,
    default=Path("results/tt-analysis-validation.pkl"),
    help="Pickle for scoring the selected equation without refitting (default: %(default)s).",
  )
  parser.add_argument("--output-dir", type=Path, default=Path("results/regression"))
  args = parser.parse_args(argv)

  # Load both splits and keep the full training records for the stationary plot.
  datasets = {
    "training": pd.DataFrame(pd.read_pickle(args.input_file.expanduser())),
    "validation": pd.DataFrame(pd.read_pickle(args.validation_file.expanduser())),
  }
  for split, data in datasets.items():
    data["split"] = split
    data["simulation_path"] = data["snapshot"].map(lambda path: str(Path(path).parent))

  training_records = datasets["training"]
  decay_data = {
    split: data.loc[data["driving_off"].eq(1)].copy() for split, data in datasets.items()
  }
  training = decay_data["training"]
  validation = decay_data["validation"]
  resolutions = pd.concat([training["resolution"], validation["resolution"]])
  resolution = int(resolutions.unique().item())
  output = args.output_dir.expanduser()
  output.mkdir(parents=True, exist_ok=True)

  # Fit and select the equation using training decay records only.
  model = build_regressor(output)
  training_inputs = training[list(FEATURES)].to_numpy(dtype=float)
  log_target = np.log(training["compression_ratio"].to_numpy())
  model.fit(
    training_inputs,
    log_target,
    variable_names=list(FEATURES),
  )
  candidate_index = int(model.get_best().name)
  log_compression = model.sympy(index=candidate_index)

  # Score the same equation on both decay splits.
  for data in decay_data.values():
    inputs = data[list(FEATURES)].to_numpy(dtype=float)
    log_prediction = model.predict(inputs, index=candidate_index)
    data["predicted_compression_ratio"] = np.exp(log_prediction)

  predictions = pd.concat(decay_data.values(), ignore_index=True)
  per_run = pd.DataFrame(
    [
      {"simulation_path": path, "split": split, **regression_metrics(group)}
      for (split, path), group in predictions.groupby(["split", "simulation_path"])
    ]
  )
  mean_run_rmse = per_run.groupby("split")["relative_rmse_percent"].mean()
  metrics = {}
  for split, data in decay_data.items():
    metrics[split] = regression_metrics(data)
    metrics[split]["mean_run_relative_rmse_percent"] = float(mean_run_rmse[split])

  # Save the equation, predictions, and error metrics.
  summary = {
    "features": FEATURES,
    "model_features": FEATURES,
    "resolution": resolution,
    "candidate_index": candidate_index,
    "equation_latent": str(log_compression),
    "equation_compression": f"exp({log_compression})",
    "output_mapping": "direct_log_compression",
    "loss": "pseudo-Huber on fractional compression error (scale 1)",
    "phase": "decay",
    "training_runs": sorted(training["simulation_path"].unique()),
    "validation_runs": sorted(validation["simulation_path"].unique()),
    "n_snapshots": int(predictions["snapshot"].nunique()),
    **metrics,
  }
  (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
  candidates = model.equations_[["complexity", "loss", "score", "equation"]]
  candidates.assign(selected=candidates.index == candidate_index).to_csv(
    output / "equations.csv", index_label="candidate"
  )
  per_run.to_csv(output / "per_simulation.csv", index=False)
  predictions.to_csv(output / "predictions.csv", index=False)

  # Plot decay errors and training compression before shutoff.
  plot_predictions(predictions, output)
  plot_validation_rmse(per_run, validation, output, "PySR")
  plot_stationary_compression(training_records, output)

  error_table = [f"{'Error metric':<30} {'Training':>10} {'Validation':>12}"]
  for label, key, scale in (
    ("Mean per-run relative RMSE", "mean_run_relative_rmse_percent", 1),
    ("Pooled relative RMSE", "relative_rmse_percent", 1),
    ("Median relative error", "median_relative_error", 100),
  ):
    training_error = scale * metrics["training"][key]
    validation_error = scale * metrics["validation"][key]
    error_table.append(f"{label:<30} {training_error:9.2f}% {validation_error:11.2f}%")
  print(
    "\n=== PySR regression results (decay only) ===\n"
    f"Training   : {len(summary['training_runs'])} simulations | {len(training):,} records\n"
    f"Validation : {len(summary['validation_runs'])} simulations | "
    f"{len(validation):,} records\n"
    "\nSelected equation (rounded; log = natural log):\n"
    f"  log_compression_ratio = {log_compression.evalf(6)}\n"
    "  compression_ratio = exp(log_compression_ratio)\n"
    f"\n{'\n'.join(error_table)}\n"
    f"\nFull-precision equation and metrics: {output / 'summary.json'}",
    flush=True,
  )


if __name__ == "__main__":
  main()
