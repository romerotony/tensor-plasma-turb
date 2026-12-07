"""Tune an MLP that predicts log compression during turbulence decay."""

import argparse
from pathlib import Path

import cmasher as cmr
import matplotlib
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from common import models
from common.plots import plot_validation_rmse

FEATURES = ("mach_number", "max_mach_number_so_far", "epsilon")
OUTPUT_MAPPING = "direct_log_compression"


def prep_data(path: Path, split: str) -> pd.DataFrame:
  data = pd.DataFrame(pd.read_pickle(path))
  data = data.loc[data["driving_off"].eq(1)].copy()
  data["simulation_path"] = data["snapshot"].map(lambda path: str(Path(path).parent))
  return data.assign(split=split)


def make_dataset(data: pd.DataFrame, scaler: models.StandardScaler) -> TensorDataset:
  inputs = torch.tensor(data[list(FEATURES)].to_numpy(), dtype=torch.float32)
  target = torch.tensor(data["compression_ratio"].to_numpy(), dtype=torch.float32)
  return TensorDataset(scaler.transform(inputs), target.log().unsqueeze(-1))


def evaluate_model(
  model: models.MLP, dataset: TensorDataset, data: pd.DataFrame
) -> tuple[pd.DataFrame, float]:
  predicted = models.predict(model, dataset.tensors[0]).squeeze(-1).double().exp().numpy()
  relative_error = predicted / data["compression_ratio"] - 1
  mean_squared_error = relative_error.pow(2).groupby(data["simulation_path"]).mean()
  per_run = (100 * np.sqrt(mean_squared_error)).rename("relative_rmse_percent").reset_index()
  mean_run_rmse = float(per_run["relative_rmse_percent"].mean())
  return per_run.assign(split=data["split"].iloc[0]), mean_run_rmse


def train_model(
  config: dict,
  params: dict,
  seed: int,
  datasets: dict[str, TensorDataset],
  tuning_data: pd.DataFrame,
  verbosity: int = 0,
) -> tuple[models.MLP, dict]:
  models.set_seed(seed)
  model_config = config["model"]
  model = models.MLP(
    len(FEATURES),
    model_config["hidden_dims"][params["hidden_dims"]],
    1,
    params["activation_func"],
    params["dropout"],
  )
  optimizer = torch.optim.Adam(
    model.parameters(),
    lr=params["learning_rate"],
    weight_decay=params["weight_decay"],
  )
  criterion = torch.nn.SmoothL1Loss(beta=0.5)

  def validation_metric(current_model: models.MLP) -> float:
    _, mean_run_rmse = evaluate_model(current_model, datasets["val"], tuning_data)
    return mean_run_rmse

  loaders = {
    split: DataLoader(dataset, batch_size=model_config["batch_size"], shuffle=split == "train")
    for split, dataset in datasets.items()
  }
  training_results = models.train(
    model,
    model_config["max_epochs"],
    model_config["patience"],
    model_config["min_delta"],
    criterion,
    optimizer,
    loaders,
    verbosity=verbosity,
    validation_metric=validation_metric,
  )
  return model, training_results


def objective(
  trial: optuna.Trial,
  config: dict,
  datasets: dict[str, TensorDataset],
  tuning_data: pd.DataFrame,
) -> float:
  model_config = config["model"]
  seed = config["general"]["seed"] + trial.number
  trial.set_user_attr("output_mapping", OUTPUT_MAPPING)
  params = {
    "hidden_dims": trial.suggest_categorical("hidden_dims", list(model_config["hidden_dims"])),
    "activation_func": trial.suggest_categorical(
      "activation_func", model_config["activation_funcs"]
    ),
    "dropout": trial.suggest_categorical("dropout", model_config["dropout"]),
    "learning_rate": trial.suggest_float("learning_rate", *model_config["learning_rate"], log=True),
    "weight_decay": trial.suggest_float("weight_decay", *model_config["weight_decay"], log=True),
  }
  _, results = train_model(config, params, seed, datasets, tuning_data)
  trial.set_user_attr("seed", seed)
  trial.set_user_attr("best_epoch", results["best_epoch"])
  return results["best_score"]


def plot_parameter_sweep(
  model: models.MLP,
  scaler: models.StandardScaler,
  validation: pd.DataFrame,
  output: Path,
) -> None:
  """Sweep current Mach and epsilon at representative validation peak Mach values."""
  matplotlib.use("Agg")
  import matplotlib.pyplot as plt
  from matplotlib.colors import LogNorm
  from matplotlib.ticker import FixedLocator, LogLocator, PercentFormatter

  runs = (
    validation.groupby("simulation_path")
    .agg(
      peak_mach=("max_mach_number_so_far", "max"),
      mach_min=("mach_number", "min"),
      mach_max=("mach_number", "max"),
    )
    .sort_values("peak_mach", kind="stable")
  )
  selected_runs = runs.iloc[np.linspace(0, len(runs) - 1, min(3, len(runs)), dtype=int)]
  epsilon_edges = np.linspace(validation["epsilon"].min(), validation["epsilon"].max(), 201)
  epsilon = (epsilon_edges[:-1] + epsilon_edges[1:]) / 2
  cmap = cmr.get_sub_cmap(cmr.cosmic, 0.18, 0.85)
  with plt.rc_context():
    sns.set_theme(style="white", context="notebook")
    for _, run in selected_runs.iterrows():
      mach_edges = np.linspace(run["mach_min"], run["mach_max"], 201)
      mach = (mach_edges[:-1] + mach_edges[1:]) / 2
      mach_grid, epsilon_grid = np.meshgrid(mach, epsilon)
      inputs = torch.tensor(
        np.column_stack(
          (
            mach_grid.ravel(),
            np.full(mach_grid.size, run["peak_mach"]),
            epsilon_grid.ravel(),
          )
        ),
        dtype=torch.float32,
      )
      log_ratio = models.predict(model, scaler.transform(inputs))
      compression = log_ratio.double().exp().numpy().reshape(mach_grid.shape)

      fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
      heatmap = ax.pcolormesh(mach_edges, epsilon_edges, compression, cmap=cmap, norm=LogNorm())
      ax.set(
        title=f"Parameter Sweep - Peak Mach {run['peak_mach']:.3g}",
        xlabel="Mean Sonic Mach number",
        ylabel=r"Error Tolerance $\epsilon$",
      )
      ax.tick_params(axis="both", which="both", bottom=True, left=True, direction="out")
      ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
      low, high = heatmap.get_clim()
      if high / low >= 100:
        ticks = LogLocator(subs=(1,))
      elif low <= 1 and 3 <= high < 5:
        ticks = FixedLocator([1, 1.5, 2, 3])
      else:
        ticks = LogLocator(subs=(1, 2, 5))
      colorbar = fig.colorbar(
        heatmap,
        ax=ax,
        pad=0.015,
        label="Compression Ratio",
        ticks=ticks,
        format=lambda value, _: f"{value:,.1f}".removesuffix(".0") + "×",
      )
      colorbar.minorticks_off()
      fig.savefig(output / f"param-sweep-{run['peak_mach']:.3g}-epsilon.png", dpi=300)
      plt.close(fig)


def main(argv: list[str] | None = None) -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("-c", "--config", type=Path, default=Path("configs/tensor_train_mlp.yaml"))
  parser.add_argument(
    "--skip-tuning", action="store_true", help="Reuse the best saved direct-log-compression trial."
  )
  args = parser.parse_args(argv)
  config = yaml.safe_load(args.config.expanduser().read_text())
  config["model"]["hidden_dims"] = {
    "-".join(map(str, dims)): dims for dims in config["model"]["hidden_dims"]
  }
  models.set_seed(config["general"]["seed"])
  torch.set_num_threads(1)

  # Hold out whole training simulations for tuning. Fit the scaler on the rest.
  train_path = Path(config["data"]["training_data"]).expanduser()
  train = prep_data(train_path, "training")
  validation = prep_data(Path(config["data"]["validation_data"]).expanduser(), "validation")
  run_mach = train.groupby("simulation_path")["max_mach_number_so_far"].max()
  runs = run_mach.sort_values(kind="stable").index
  tuning_mask = train["simulation_path"].isin(runs[1::5])
  tuning = train.loc[tuning_mask].assign(split="tuning")
  train = train.loc[~tuning_mask]
  scaler = models.StandardScaler().fit(
    torch.tensor(train[list(FEATURES)].to_numpy(), dtype=torch.float32)
  )
  datasets = {"train": make_dataset(train, scaler), "val": make_dataset(tuning, scaler)}

  # Resume the configured study.
  tuning_config = config["tuning"]
  study_name = tuning_config["study_name"]
  database = Path(f"{tuning_config['database_name']}.db").expanduser()
  study = optuna.create_study(
    study_name=study_name,
    storage=f"sqlite:///{database}",
    load_if_exists=True,
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=config["general"]["seed"]),
    pruner=optuna.pruners.NopPruner(),
  )
  if not args.skip_tuning:
    study.optimize(
      lambda trial: objective(trial, config, datasets, tuning),
      n_trials=tuning_config["num_trials"],
    )

  # Keep the bounded trials in the study as history, but select a direct-log fit.
  completed = [
    trial
    for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    if trial.user_attrs.get("output_mapping") == OUTPUT_MAPPING
  ]
  if not completed:
    parser.error(
      "No completed direct-log-compression trials in this study. Run without --skip-tuning."
    )
  best = min(completed, key=lambda trial: trial.value)
  print(f"\n=== Best trial: {best.value:.2f}% tuning relative RMSE ===")
  print(f"Parameters: {best.params}")
  model, _ = train_model(
    config, best.params, best.user_attrs["seed"], datasets, tuning, verbosity=1
  )

  # Score the refitted model on the separate validation simulations.
  validation_dataset = make_dataset(validation, scaler)
  per_run, mean_run_rmse = evaluate_model(model, validation_dataset, validation)
  plot_dir = Path(config["analysis"]["plot_base_dir"]).expanduser() / study_name
  plot_dir.mkdir(parents=True, exist_ok=True)
  plot_validation_rmse(per_run, validation, plot_dir, "MLP")
  plot_parameter_sweep(model, scaler, validation, plot_dir)
  print("\n=== MLP validation results (decay only) ===")
  print(f"Mean per-run relative RMSE : {mean_run_rmse:.2f}%")
  print(f"Saved plots: {plot_dir}")


if __name__ == "__main__":
  main()
