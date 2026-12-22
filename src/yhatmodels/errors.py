#  Copyright (c) 2026 Forum Software, Inc. (YHat Labs). Licensed under the Apache License, Version 2.0.


class YHatModelsError(Exception):
    """Base class for yhatmodels errors."""


class LicenseNotAcceptedError(YHatModelsError):
    """Kept for code that catches it; since 0.1.4 no license step blocks a download, so yhatmodels no longer raises it."""


class ModelLoadError(YHatModelsError):
    """A model folder or repository is missing a file, or its config names an architecture yhatmodels does not have."""
