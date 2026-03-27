"""
No-bitstream-modification encoder entry.

This wrapper keeps JPEG bitstream structure unchanged:
- deterministic hvn_det prediction (decoder can reproduce without side-info)
- no keep/fallback gating switch
- no APP15 mode-map payload
"""

from __future__ import annotations

import os
from contextlib import contextmanager

from util.encoding_stages import STAGE_JPEG

from .encode import encode as _encode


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


def encode_nostream(
    y_channel,
    cb_channel,
    cr_channel,
    img_width: int,
    img_height: int,
    last_encoding_stage: str = STAGE_JPEG,
    verbose: bool = False,
):
    """Encode using deterministic prediction without any bitstream side-info."""
    forced = {
        "FASTJPEG_TRANSFORM_MODE": "dct",
        "FASTJPEG_PREDICT_MODE": "on",
        "FASTJPEG_PRED_VARIANT": "hvn_det",
        "FASTJPEG_PRED_WRITE_MODEMAP": "0",
    }
    with _temporary_env(forced):
        return _encode(
            y_channel=y_channel,
            cb_channel=cb_channel,
            cr_channel=cr_channel,
            img_width=img_width,
            img_height=img_height,
            last_encoding_stage=last_encoding_stage,
            verbose=verbose,
        )
