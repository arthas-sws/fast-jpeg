"""
No-bitstream-modification decoder entry.

This wrapper pairs with encoder.encode_nostream:
- deterministic hvn_det prediction
- no dependency on keep/fallback side-info
"""

from __future__ import annotations

import os
from contextlib import contextmanager

from util.encoding_stages import STAGE_JPEG

from .decode import decode as _decode


@contextmanager
def _temporary_env(overrides: dict[str, str]):
    old = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            os.environ[k] = v
        yield
    finally:
        for k, old_v in old.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v


def decode_nostream(encoding_result, last_encoding_stage: str = STAGE_JPEG):
    """Decode with deterministic hvn_det path and unchanged JPEG bitstream format."""
    forced = {
        "FASTJPEG_PREDICT_MODE": "on",
        "FASTJPEG_PRED_VARIANT": "hvn_det",
    }
    with _temporary_env(forced):
        return _decode(encoding_result=encoding_result, last_encoding_stage=last_encoding_stage)
