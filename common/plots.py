from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns


def plot_validation_rmse(
  per_run: pd.DataFrame, validation_data: pd.DataFrame, output: Path, model_name: str
) -> None:
  """Show decay-phase relative RMSE across all epsilons for each validation run."""
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  peak_mach = validation_data.groupby("simulation_path")["max_mach_number_so_far"].max()
  validation = (
    per_run.loc[per_run["split"].eq("validation")]
    .join(peak_mach.rename("peak_mach"), on="simulation_path", validate="one_to_one")
    .sort_values("peak_mach")
  )
  labels = validation["peak_mach"].map("{:.3g}".format)
  errors = validation["relative_rmse_percent"]
  mean_error = errors.mean()
  with plt.rc_context():
    sns.set_theme(style="darkgrid", context="notebook")
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    positions = np.arange(len(errors))
    bars = ax.bar(positions, errors, color=sns.color_palette("deep", len(errors)))
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.axhline(
      mean_error,
      color="#404040",
      linestyle="--",
      label=f"Mean = {mean_error:.2f}%",
    )
    ax.set_xticks(positions, labels)
    ax.set(
      xlabel="Maximum Mean Sonic Mach Number",
      ylabel="Relative RMSE (%)",
      title=f"{model_name} Validation",
      ylim=(0, max(1, errors.max() * 1.1)),
    )
    ax.legend(loc="upper right")
    fig.savefig(output / "validation-relative-rmse.png", dpi=300)
    plt.close(fig)
