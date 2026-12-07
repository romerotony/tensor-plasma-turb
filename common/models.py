import numpy as np
import torch

ACTIVATION_FUNC_DICT = {
  "GELU": torch.nn.GELU,
  "ReLU": torch.nn.ReLU,
  "Sigmoid": torch.nn.Sigmoid,
  "SiLU": torch.nn.SiLU,
  "Tanh": torch.nn.Tanh,
}


class MLP(torch.nn.Module):
  def __init__(
    self,
    input_dim: int,
    hidden_dims: list[int],
    output_dim: int,
    activation_func: str,
    dropout: float = 0.0,
  ) -> None:
    super().__init__()
    self.model_config = {
      "input_dim": input_dim,
      "hidden_dims": list(hidden_dims),
      "output_dim": output_dim,
      "activation_func": activation_func,
      "dropout": dropout,
    }
    layers = []
    prev_dim = input_dim
    for dim_size in hidden_dims:
      layers.append(torch.nn.Linear(prev_dim, dim_size))
      layers.append(ACTIVATION_FUNC_DICT[activation_func]())
      if dropout > 0:
        layers.append(torch.nn.Dropout(dropout))
      prev_dim = dim_size
    layers.append(torch.nn.Linear(prev_dim, output_dim))
    self.net = torch.nn.Sequential(*layers)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(x)

  def save(
    self,
    path: str,
    scaler_dict: dict | None = None,
    metadata: dict | None = None,
  ) -> None:
    torch.save(
      {
        "model_type": "MLP",
        "model_config": self.model_config,
        "model_state_dict": self.state_dict(),
        "scaler_dict": scaler_dict,
        "metadata": metadata,
      },
      path,
    )


def load_mlp(
  path: str,
  device: torch.device | str | None = None,
) -> tuple[MLP, dict]:
  model_bundle = torch.load(path, map_location=device or "cpu")

  if model_bundle.get("model_type") != "MLP":
    raise ValueError(f"Expected MLP model bundle, got {model_bundle.get('model_type')}.")

  model = MLP(**model_bundle["model_config"])
  model.load_state_dict(model_bundle["model_state_dict"])

  if device is not None:
    model = model.to(device)

  model.eval()
  return model, model_bundle


class StandardScaler:
  def __init__(self, min_std: float | None = 1e-12) -> None:
    self.mean = None
    self.std = None
    self.min_std = min_std

  def fit(self, x: torch.Tensor) -> "StandardScaler":
    self.mean = x.mean(dim=0, keepdim=True).detach()
    self.std = x.std(dim=0, unbiased=False, keepdim=True).detach()
    if self.min_std is None:
      self.std = torch.where(self.std == 0, torch.ones_like(self.std), self.std)
    else:
      self.std = self.std.clamp_min(self.min_std)
    return self

  def transform(self, x: torch.Tensor) -> torch.Tensor:
    if self.mean is None or self.std is None:
      raise RuntimeError("Scaler must be fit before transform.")
    mean = self.mean.to(x.device)
    std = self.std.to(x.device)
    return (x - mean) / std

  def fit_transform(self, x: torch.Tensor) -> torch.Tensor:
    return self.fit(x).transform(x)

  def inverse_transform(self, x: torch.Tensor) -> torch.Tensor:
    if self.mean is None or self.std is None:
      raise RuntimeError("Scaler must be fit before inverse transform.")
    mean = self.mean.to(x.device)
    std = self.std.to(x.device)
    return x * std + mean


class EarlyStopping:
  def __init__(self, patience: int, min_delta: float) -> None:
    self.patience = patience
    self.min_delta = min_delta
    self.best_metric = float("inf")
    self.num_bad_epochs = 0

  def check(self, curr_metric: float) -> bool:
    if curr_metric < self.best_metric - self.min_delta:
      self.best_metric = curr_metric
      self.num_bad_epochs = 0
      return False
    self.num_bad_epochs += 1
    return self.num_bad_epochs >= self.patience


def set_seed(seed: int) -> None:
  np.random.seed(seed)
  torch.manual_seed(seed)


def train(
  model: torch.nn.Module,
  max_epochs: int,
  patience: int,
  min_delta: float,
  criterion: torch.nn.Module,
  optimizer: torch.optim.Optimizer,
  loader_dict: dict,
  verbosity: int = 0,
  epoch_callback=None,
  validation_metric=None,
  selection_callback=None,
):
  """Train using loss gradients and an optional lower-is-better selection metric.

  validation_metric(model) must evaluate the entire validation set. The legacy
  epoch_callback receives losses; selection_callback(epoch, score) receives the
  metric used for checkpointing. Early stopping always monitors validation loss.
  """
  if verbosity > 0:
    print("\n=== Training Model ===")
  device = next(model.parameters()).device
  num_max_epoch_digits = len(str(max_epochs))
  early_stopper = EarlyStopping(patience, min_delta)
  best_score = None
  best_epoch = None
  stopping_epoch = 0
  best_state_dict = None

  for epoch in range(1, max_epochs + 1):
    model.train()
    total_train_loss = 0.0
    num_train_samples = 0

    for batch in loader_dict["train"]:
      if len(batch) == 2:
        batch_X, batch_y = batch
        batch_mask = None
      elif len(batch) == 3:
        batch_X, batch_y, batch_mask = batch
      else:
        raise ValueError(f"Expected batch with 2 or 3 tensors, got {len(batch)}")

      batch_X = batch_X.to(device)
      batch_y = batch_y.to(device)
      if batch_mask is not None:
        batch_mask = batch_mask.to(device)

      outputs = model(batch_X)
      if batch_mask is None:
        loss = criterion(outputs, batch_y)
      else:
        loss = criterion(outputs, batch_y, batch_mask)

      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      optimizer.step()

      batch_size = batch_X.shape[0]
      total_train_loss += loss.item() * batch_size
      num_train_samples += batch_size

    model.eval()
    total_val_loss = 0.0
    num_val_samples = 0
    with torch.inference_mode():
      for batch in loader_dict["val"]:
        if len(batch) == 2:
          batch_X, batch_y = batch
          batch_mask = None
        elif len(batch) == 3:
          batch_X, batch_y, batch_mask = batch
        else:
          raise ValueError(f"Expected batch with 2 or 3 tensors, got {len(batch)}")

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        if batch_mask is not None:
          batch_mask = batch_mask.to(device)

        prediction = model(batch_X)
        if batch_mask is None:
          loss = criterion(prediction, batch_y)
        else:
          loss = criterion(prediction, batch_y, batch_mask)
        batch_size = batch_X.shape[0]
        total_val_loss += loss.item() * batch_size
        num_val_samples += batch_size

    # Compute average training and validation loss
    avg_train_loss = total_train_loss / num_train_samples
    avg_val_loss = total_val_loss / num_val_samples

    with torch.inference_mode():
      selection_score = (
        avg_val_loss if validation_metric is None else float(validation_metric(model))
      )
    if not np.isfinite(selection_score):
      raise ValueError("Validation selection score must be finite.")
    stopping_epoch = epoch

    # Save the checkpoint with the lowest selection score.
    if best_score is None or selection_score < best_score:
      best_score = selection_score
      best_epoch = epoch
      best_state_dict = {key: value.detach().clone() for key, value in model.state_dict().items()}

    # If given, run the input epoch callback function
    if epoch_callback is not None:
      epoch_callback(epoch, avg_train_loss, avg_val_loss)
    if selection_callback is not None:
      selection_callback(epoch, selection_score)

    # Check if training loop should stop early
    early_stop = early_stopper.check(avg_val_loss)

    # Print out training step information if desired
    if verbosity > 0 and (epoch % 100 == 0 or early_stop):
      print(
        f"Epoch: {epoch:>{num_max_epoch_digits}} - Training Loss: {avg_train_loss:e} "
        f"- Validation Loss: {avg_val_loss:e} - Selection Score: {selection_score:e}"
      )

    # Break if early stopping is needed
    if early_stop:
      break

  # Load the model back to the best state found
  if best_state_dict is not None:
    model.load_state_dict(best_state_dict)
  return {
    "best_score": best_score,
    "best_epoch": best_epoch,
    "stopping_epoch": stopping_epoch,
  }


def predict(
  model: torch.nn.Module,
  input_data: torch.Tensor,
  to_cpu: bool = True,
  device: torch.device | str | None = None,
) -> torch.Tensor:
  # If device is not given, use the device the model is on
  if device is None:
    device = next(model.parameters()).device
  # Set model to evaluation mode
  model.eval()
  # Enable inference mode
  with torch.inference_mode():
    # Get prediction
    prediction = model(input_data.to(device))
  # If enabled, ensure that output is on CPU
  if to_cpu:
    return prediction.cpu()
  return prediction
