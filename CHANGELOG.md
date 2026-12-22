# Changelog

## 0.1.4

Faster forecasts with the same results, no license sign-in, and a new preset.

- No license sign-in. Downloading the weights means agreeing to their license, as on Hugging Face: the first download
  names the license once, with no account, browser or token. `accept_license=True`, `YHATMODELS_ACCEPT_LICENSE=1` or
  `yhatmodels.accept_license("ChakraTS-OS-10M")` hide that notice. `license_token=` is still accepted and ignored;
  `yhatmodels.account` is removed.
- Faster, same forecasts: 1.2 to 1.5x on CPU, 1.5 to 2x on NVIDIA L4, up to 5x on T4. A faster attention kernel, a series
  and its mirror image in one pass, and less work in the last layer.
- NVIDIA GPUs without native bfloat16 (T4, V100) run in float32, so their forecasts now equal the CPU's.
- `preset="pro_lite"`: "pro" with the finer patch sizes reading only the latest 1,024 tokens of history. As accurate as
  "pro" on our checks and 25 to 60% faster on long histories. Opt-in; "pro" stays the default.
- Fixed: in the DataFrame API, a missing known-covariate value in a future row raised an error; it is now missing data,
  as in the array API. Only a future step with no row at all raises (#9).
- The README and the PyPI page link the documentation.

## 0.1.3

- Fixed: forecasts and `quantiles()` failed when torch's default dtype is float64, as when a training library (Darts,
  PyTorch Lightning) works with float64 data.
- `model.to(device)` moves a loaded model to another device.

## 0.1.2

For forecasting libraries that wrap ChakraTS (sktime, Darts, skforecast, AutoGluon, TabTune), and fixes found on the way.

- `ChakraTS.from_config()`: an untrained model with random weights for tests: no download, no license step; `save()` writes
  a folder `from_pretrained()` loads.
- `from_pretrained(accept_license=True)`: the user's acceptance of the license through a library's own setting, with no
  account step. `license_token=` passes a license token (`token=` stays the Hugging Face token);
  `local_files_only=True` (or offline mode) loads from the cache only and says what is missing.
- `YHATMODELS_NONINTERACTIVE=1`: never opens a browser or waits for input (docs builds, executed notebooks, test suites).
- `model.quantiles(target, h, past, future)`: one differentiable pass on tensors, for training loops; `model.quantile_levels`.
- `forecast(max_context=8192)`: a shorter window, several times faster on CPU for long histories with the "pro" preset (#5).
- Fixed: leading missing values (padding series to one length) changed "pro" and `cross_series` forecasts; they no longer
  change anything. Covariates observed before the target still count as history.
- Fixed: on Macs with an older torch, forecasts failed on the Apple GPU; the CPU is used there now.
- Fixed: downloads failed with brotli older than 1.2 (now a dependency, #4).
- Fixed: `license_url("ChakraTS-OS-10M")` built a broken link.
- The network is in eval mode after loading and on the model's device from the start; a pickled model stores its weights on
  CPU and unpickles on a machine without the GPU it ran on; a network converted to float64 forecasts.
- `tune(seed=...)` and `from_config(seed=...)` leave the caller's random state as it was.
- CI: Python 3.10 to 3.14, macOS, Windows, and the lowest dependency versions.

## 0.1.1

- README: every link and picture is a full URL, so the PyPI page works like the GitHub one (a test checks it). The quick
  start loads the model and forecasts in two steps.
- The first download no longer reads the terminal while the browser has the license page: code pasted along with it
  (the quick start pasted whole into a Python prompt) runs after the download instead of being taken for a token.
- While it waits for the browser, the first download says so, and prints a second link for a browser on another computer
  (a remote notebook or a dev container): that page shows the token to set as `YHAT_MODELS_TOKEN`.
- The Hub's "set a HF_TOKEN" warning no longer shows during downloads: released models need no Hugging Face account.
- License acceptance no longer stalls after the page says All set: with Chrome, the terminal (or notebook) sat a minute or
  more before "License accepted". The local server that receives the token now serves each connection on its own thread,
  so the idle spare connection Chrome opens next to it holds nothing up.

## 0.1.0 (2026-11-20)

- First release: `ChakraTS` for time-series forecasting with ChakraTS-OS-10M.
- `forecast(data, h, ...)` with the YHat Labs SDK's arguments: arrays in, arrays out (univariate, multivariate, past and
  known covariates, categorical covariates), or a long-format pandas DataFrame in, a DataFrame out (`id_col`,
  `time_col`, `target_col`, `known` + `future`, `past`, `freq`; columns `median`, `q10`, ...). One series can be a numpy
  array, a torch tensor, a pandas Series or a plain list of numbers; `(N, V, T)` arrays are several multivariate series.
- `quantiles` (default 0.1, 0.5, 0.9; any levels in (0, 1), or "all") or `level` (central intervals in percent).
- Presets `fast` (the model's own patch size) and `pro` (every patch size the model reads, averaged); cross-series
  grouping with `cross_series`.
- Runs on NVIDIA GPUs (bf16), Apple GPUs and CPU, picked in that order; a pass that runs out of GPU memory is retried
  in halves, and passes are sized by rows and history length.
- Clear errors for bad horizons, quantile levels, empty series and covariates of the wrong length; a series with no
  observed value is forecast uninformed, with a warning.
- Plots (with `yhatmodels[plot]`), as the SDK draws them: `plot_forecast()` for arrays or a forecast DataFrame (one
  panel per series, after its history), `EvaluationResult.plot()` (each window's forecast against the actuals) and
  `EvaluationResult.plot_calibration()`.
- Models: `yhatmodels.list_models()`; architectures registered per task; strict model settings (a model made for a newer
  yhatmodels asks for an upgrade); sha256-checked and sharded weights.
- Model licenses: YHat Labs' models under a non-open license (ChakraTS-OS-10M) are accepted once per person with a
  yhatlabs.com account before the first download (the browser opens and hands a token back; pasted over SSH;
  `YHAT_MODELS_TOKEN` or an API key in CI); weights already downloaded are never checked. Other repositories under a
  non-open license are accepted once on the machine with `yhatmodels.accept_license()`.
- `evaluate()`: rolling-origin backtests with the SDK's windows, metrics (mase, sql, wql, mae, rmse, coverage@w),
  baselines (seasonal_naive, naive), skill scores, calibration and `compare=` for your own forecasts.
- `tune()`: fine-tuning on your own series (LoRA on every linear layer, holdout-checked against the pretrained model,
  merged into a copy of the weights), `report`, and `save()` to a loadable folder with the license files.
- The `yhatmodels` command line: `forecast`, `evaluate`, `tune`, `models`, `accept-license`.
- pandas is a dependency (DataFrames, backtests and the command line work on a plain install); `[plot]` adds matplotlib.
- A list of series gives each forecast in its series' own shape: `(h, Q)` for `(T,)`, `(V, h, Q)` for `(V, T)`.
- DataFrames: missing timestamps filled as missing values, duplicates refused, rows after the last observed target used
  as the future; a dated pandas Series keeps its dates.
- Levels off the model's grid keep the non-negative / integer guarantees; numbers with gaps are numeric covariates.
- Loading for every task: an architecture may serve several tasks (forecasting, tabular, anomaly); config.json may list
  extra files; `model.info` for model lists; presets and the default preset per model in config.json.
