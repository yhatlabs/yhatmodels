#  Copyright (c) 2026 Forum Software, Inc. (YHat Labs). Licensed under the Apache License, Version 2.0.
"""Model licenses.

The `yhatmodels` code is Apache-2.0. Model weights are released under their own license (named in each model's
`config.json` and model card). Weights under an open license (Apache-2.0, MIT, BSD) download as they are. For weights
under another license (ChakraTS-OS-10M: the Chakra Non-Commercial Model License), the first download in a process names
the license and where to read it: downloading or using the weights means you agree to it, as on Hugging Face. There is
no account and no prompt. `accept_license=True` on from_pretrained, YHATMODELS_ACCEPT_LICENSE=1, or
`yhatmodels.accept_license("<model>")` once on a machine (the user has read and accepts the license, e.g. through a
library's own license setting) skip the notice.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from yhatmodels.catalog import lookup

ENV = "YHATMODELS_ACCEPT_LICENSE"
OPEN_LICENSES = {"apache-2.0", "mit", "bsd-2-clause", "bsd-3-clause"}  # SPDX ids that need no notice
logger = logging.getLogger("yhatmodels")
_noticed: set[str] = set()
LICENSE_NAMES = {"chakra-nc-1.0": "the Chakra Non-Commercial Model License"}


def needs_acceptance(license_id: str | None) -> bool:
    """Whether weights under this license come with terms to agree to (a missing or unknown license does)."""
    return (license_id or "").strip().lower() not in OPEN_LICENSES


def _store() -> Path:
    return Path(os.environ.get("YHATMODELS_CACHE", Path.home() / ".cache" / "yhatmodels")) / "licenses"


def _key(model_id: str) -> str:
    entry = lookup(model_id)  # a released model's short name stands for its repository
    return (entry["repo"] if entry else model_id).replace("/", "--")


def license_url(model_id: str) -> str:
    """The license of a released model (short name or repository id), without a network call."""
    entry = lookup(model_id)
    return f"https://huggingface.co/{entry['repo'] if entry else model_id}/blob/main/LICENSE.md"


def _env_accepts() -> bool:
    return os.environ.get(ENV, "").strip().lower() in ("1", "true", "yes", "on")


def accept_license(model_id: str) -> Path:
    """Record on this machine that you have read and accept the license of `model_id` (a short name or a repository id),
    so its download notice no longer shows. Returns the file the acceptance is stored in. Not needed to download."""
    entry = lookup(model_id)
    repo = entry["repo"] if entry else model_id
    path = _store() / f"{_key(repo)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": repo, "license": license_url(repo), "accepted_at": time.time()}) + "\n")
    return path


def is_accepted(model_id: str) -> bool:
    return _env_accepts() or (_store() / f"{_key(model_id)}.json").exists()


def ensure_accepted(model_id: str, license_id: str | None = None, *, accept: bool = False, token: str | None = None) -> None:
    """Before a download: nothing for an open license; otherwise the license is named once per model and process, unless
    the user has accepted it (`accept=True`, YHATMODELS_ACCEPT_LICENSE=1 or yhatmodels.accept_license). `token` is
    ignored (yhatmodels 0.1.3 and earlier checked a yhatlabs.com license token here)."""
    if not needs_acceptance(license_id) or accept or model_id in _noticed or is_accepted(model_id):
        return
    _noticed.add(model_id)
    entry = lookup(model_id)
    if entry:
        logger.warning(
            f"{entry['name']}'s weights are released under {LICENSE_NAMES.get(entry['license'], entry['license'])} ({license_url(model_id)}): "
            "free for research, personal use, internal evaluation and competitions; commercial use needs a license from "
            "YHat Labs (licensing@yhatlabs.com). By downloading or using the weights you agree to it."
        )
    else:
        logger.warning(
            f"{model_id}'s weights are released under their own license ({license_id or 'see the model card'}): by "
            "downloading or using them you agree to it."
        )
