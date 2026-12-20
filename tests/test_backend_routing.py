from concurrent.futures import ThreadPoolExecutor

import pytest

from malax.mlx_runtime import ActiveModel
from malax.server import generation_runner
from malax.lm_runner import stream_lm_generate
from malax.vlm_runner import stream_mlx_generate


@pytest.mark.parametrize(
    "images, expected",
    [([], stream_lm_generate), ([object()], stream_mlx_generate)],
)
def test_generation_runner_selects_backend_from_images(images, expected):
    assert generation_runner(images) is expected


@pytest.mark.asyncio
async def test_active_model_reloads_same_repo_for_different_backends():
    executor = ThreadPoolExecutor(max_workers=1)
    active_model = ActiveModel(executor)
    try:
        lm_model = await active_model.load("same/repo", object, backend="lm")
        vlm_model = await active_model.load("same/repo", object, backend="vlm")

        assert vlm_model is not lm_model
        assert active_model.name == "same/repo"
        assert active_model.backend == "vlm"
    finally:
        await active_model.unload()
        executor.shutdown(wait=True)
