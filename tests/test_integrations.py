"""What libraries that wrap yhatmodels rely on (sktime, Darts, skforecast, AutoGluon, TabTune): an untrained model for
their tests, explicit license acceptance, cache-only loading, pickling, padded inputs and a differentiable pass."""

import pickle

import numpy as np
import pytest
import torch

import yhatmodels
from yhatmodels import ChakraTS, LicenseNotAcceptedError, ModelLoadError, account, hub, licensing
from yhatmodels.ts.predictor import Series, trim_leading_missing


def _series(n=100, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return (10 + np.sin(t / 5) + 0.1 * rng.normal(size=n)).astype(np.float32)


def test_from_config_needs_no_download_and_leaves_the_global_seed(monkeypatch):
    monkeypatch.setattr(hub, "resolve", lambda *a, **k: pytest.fail("from_config must not resolve or download"))
    state = torch.random.get_rng_state()
    a, b = ChakraTS.from_config(seed=1), ChakraTS.from_config(seed=1)
    assert torch.equal(state, torch.random.get_rng_state())
    assert not a.net.training
    y = _series()
    assert np.array_equal(a.forecast(y, 6), b.forecast(y, 6))
    assert not np.array_equal(a.forecast(y, 6), ChakraTS.from_config(seed=2).forecast(y, 6))
    assert a.info["license"] == "apache-2.0" and a.quantile_levels == a.info["native_quantile_levels"]


def test_from_config_saves_and_reloads(tmp_path):
    m = ChakraTS.from_config(seed=3)
    folder = m.save(tmp_path / "tiny")
    again = ChakraTS.from_pretrained(folder)
    y = _series()
    assert np.array_equal(m.forecast(y, 5, preset="pro"), again.forecast(y, 5, preset="pro"))
    assert not again.net.training


@pytest.mark.parametrize("preset", ["fast", "pro"])
def test_leading_missing_values_are_not_history(preset):
    m = ChakraTS.from_config()
    y = _series(100)
    padded = np.concatenate([np.full(300, np.nan, np.float32), y])  # longer than the finer patch sizes' window
    assert np.array_equal(m.forecast(y, 8, preset=preset), m.forecast(padded, 8, preset=preset))


def test_pickle_round_trip_and_a_device_this_machine_lacks():
    m = ChakraTS.from_config()
    y = _series()
    again = pickle.loads(pickle.dumps(m))
    assert np.array_equal(m.forecast(y, 4), again.forecast(y, 4))
    state = m.__getstate__() | {"device": "cuda:7"}
    moved = ChakraTS.__new__(ChakraTS)
    if torch.cuda.device_count() > 7:
        pytest.skip("this machine has that GPU")
    moved.__setstate__(state)
    assert moved.device != "cuda:7"


def test_quantiles_match_one_pass_of_forecast_and_train():
    m = ChakraTS.from_config(seed=4, device="cpu")  # one device for both paths
    rng = np.random.default_rng(1)
    y = np.stack([_series(64, 0), _series(64, 1)])
    past = rng.normal(size=(2, 1, 64)).astype(np.float32)
    future = rng.normal(size=(2, 2, 64 + 8)).astype(np.float32)
    raw = m.predictor("fast", flip=False, clip=False, snap=False)
    want = raw.predict([Series(y[i : i + 1], past[i], future[i]) for i in range(2)], 8, levels=m.quantile_levels)
    got = m.quantiles(torch.tensor(y[:, None]), 8, torch.tensor(past), torch.tensor(future))
    assert got.shape == (2, 1, 8, len(m.quantile_levels))
    np.testing.assert_allclose(got.detach().numpy(), np.stack(want), rtol=1e-4, atol=1e-4)
    m.net.train()
    loss = m.quantiles(torch.tensor(y[:, None]), 8).abs().mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.net.parameters())


def test_float64_network_still_forecasts():
    m = ChakraTS.from_config(device="cpu")  # Apple GPUs have no float64
    y = _series()
    before = m.forecast(y, 4)
    m.net.double()  # what a training loop does with float64 data
    np.testing.assert_allclose(m.forecast(y, 4), before, rtol=1e-4, atol=1e-4)
    out = m.quantiles(torch.tensor(y, dtype=torch.float64)[None, None], 4)
    assert out.dtype == torch.float64


def test_explicit_acceptance_skips_the_account_step(monkeypatch):
    monkeypatch.delenv("YHATMODELS_ACCEPT_LICENSE", raising=False)
    monkeypatch.setattr(account, "ensure_license", lambda *a, **k: pytest.fail("no account step after explicit acceptance"))
    licensing.ensure_accepted("yhatlabs/ChakraTS-OS-10M", "chakra-nc-1.0", accept=True)
    monkeypatch.setenv("YHATMODELS_ACCEPT_LICENSE", "1")
    licensing.ensure_accepted("yhatlabs/ChakraTS-OS-10M", "chakra-nc-1.0")


def test_license_token_by_argument(monkeypatch):
    monkeypatch.delenv("YHATMODELS_ACCEPT_LICENSE", raising=False)
    seen = []
    monkeypatch.setattr(account, "check", lambda token, lic: seen.append(token) or "accepted")
    monkeypatch.setattr(account, "_accepted", set())
    licensing.ensure_accepted("yhatlabs/ChakraTS-OS-10M", "chakra-nc-1.0", token="yhm_from_argument")
    assert seen == ["yhm_from_argument"]


def test_noninteractive_never_waits(monkeypatch):
    monkeypatch.setenv("YHATMODELS_NONINTERACTIVE", "1")
    monkeypatch.setattr(account, "_in_notebook", lambda: True)
    assert account.obtain_token("chakra-nc-1.0", "ChakraTS-OS-10M", "intro") is None


def test_cache_only_says_so_before_any_license_step(monkeypatch):
    monkeypatch.setattr(hub, "_cached", lambda repo, revision: None)
    monkeypatch.setattr(hub, "ensure_accepted", lambda *a, **k: pytest.fail("no license step when downloads are off"))
    with pytest.raises(ModelLoadError, match="not in the local Hugging Face cache"):
        ChakraTS.from_pretrained("ChakraTS-OS-10M", local_files_only=True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(ModelLoadError, match="HF_HUB_OFFLINE"):
        ChakraTS.from_pretrained("ChakraTS-OS-10M")


def test_license_url_and_public_names():
    assert yhatmodels.license_url("ChakraTS-OS-10M") == "https://huggingface.co/yhatlabs/ChakraTS-OS-10M/blob/main/LICENSE.md"
    assert issubclass(LicenseNotAcceptedError, yhatmodels.YHatModelsError)


def test_max_context_option_reads_a_shorter_window():
    m = ChakraTS.from_config(device="cpu")  # its window: 512 steps
    y = _series(400)
    assert np.array_equal(m.forecast(y, 6, preset="pro"), m.forecast(y, 6, preset="pro", max_context=512))
    assert not np.array_equal(m.forecast(y, 6, preset="pro"), m.forecast(y, 6, preset="pro", max_context=64))
    frame = m.forecast(__import__("pandas").DataFrame({"ds": range(400), "y": y}), 6, max_context=64, freq=None)
    assert len(frame) == 6
    with pytest.raises(ValueError, match="max_context"):
        m.forecast(y, 6, max_context=0)


def test_padding_changes_nothing_with_cross_series_either():
    m = ChakraTS.from_config(device="cpu")
    lengths = (120, 60, 90, 40)
    ragged = [_series(n, seed=i) for i, n in enumerate(lengths)]
    padded = np.stack([np.concatenate([np.full(max(lengths) - len(y), np.nan, np.float32), y]) for y in ragged])
    want = np.stack(m.forecast(ragged, 6, cross_series=2))
    np.testing.assert_array_equal(m.forecast(padded, 6, cross_series=2), want)


def test_covariates_observed_before_the_target_are_history():
    t = np.full((1, 30), np.nan, np.float32)
    t[0, 10:] = 1.0
    past = np.zeros((1, 30), np.float32)
    kept = trim_leading_missing(Series(t, past))
    assert kept.target.shape[1] == 30  # the covariate is observed from step 0
    assert trim_leading_missing(Series(t)).target.shape[1] == 20


def test_max_context_only_shortens_the_window():
    m = ChakraTS.from_config(device="cpu")
    y = _series(1500)
    np.testing.assert_array_equal(m.forecast(y, 6, max_context=10**6), m.forecast(y, 6))


def test_deepcopy_stays_on_its_device_and_a_missing_gpu_index_is_refused(monkeypatch):
    import copy

    from yhatmodels.ts import forecaster as fc

    m = ChakraTS.from_config(device="cpu")
    twin = copy.deepcopy(m)
    assert twin.device == m.device and next(twin.net.parameters()).device.type == "cpu"
    assert twin.net is not m.net
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="1 NVIDIA GPU"):
        fc._check_device("cuda:7")


def test_quantiles_checks_and_low_precision():
    m = ChakraTS.from_config(device="cpu")
    y = torch.tensor(_series(64))[None, None]
    with pytest.raises(ValueError, match="patch must be one of"):
        m.quantiles(y, 4, patch=3)
    ints = m.quantiles(torch.arange(64)[None, None], 4)  # integer history
    assert torch.isfinite(ints).all()
    m.net.to(torch.bfloat16)
    assert torch.isfinite(m.quantiles(y, 4).float()).all()


def test_from_config_uses_the_released_presets():
    m = ChakraTS.from_config()
    assert m.default_preset == "pro"
    assert m.presets["pro"].get("step_patches") == 48 and m.presets["pro"].get("multi_scale_max_h") == 400


def test_padding_with_missing_text_covariates_changes_nothing():
    m = ChakraTS.from_config(device="cpu")
    y = _series(200)
    day = np.where(np.arange(206) // 24 % 7 >= 5, "we", "wd")
    want = m.forecast(y, 6, known={"day": day})
    padded = np.concatenate([np.full(50, np.nan, np.float32), y])
    day_padded = np.concatenate([np.full(50, None, object), day.astype(object)])
    np.testing.assert_array_equal(m.forecast(padded, 6, known={"day": day_padded}), want)


@pytest.fixture
def float64_default():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)  # what Lightning does for float64 data
    yield
    torch.set_default_dtype(before)


def test_works_when_torchs_default_dtype_is_float64(float64_default):
    m = ChakraTS.from_config(device="cpu")
    y = _series(120)
    assert np.isfinite(m.forecast(y, 6, preset="pro")).all()
    assert torch.isfinite(m.quantiles(torch.tensor(y)[None, None], 6)).all()
    m.net.double()
    assert m.quantiles(torch.tensor(y, dtype=torch.float64)[None, None], 6).dtype == torch.float64
    assert np.isfinite(m.forecast(y, 6)).all()


def test_to_moves_the_model():
    m = ChakraTS.from_config(device="cpu")
    assert m.to("cpu") is m and m.device == "cpu" and next(m.net.parameters()).device.type == "cpu"
    with pytest.raises(ValueError):
        m.to("cuda:99")
