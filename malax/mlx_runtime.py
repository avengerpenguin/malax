"""The single model worker shared by the MLX and GGUF runners."""

import asyncio
import gc
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from anyio import CancelScope


def clear_mlx_cache_sync():
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()


def load_sync(loader: Callable[[], Any]) -> Any:
    # Free anything left behind (e.g. a model from a request that was cancelled) before allocating.
    gc.collect()
    mx.clear_cache()
    model = loader()
    # Free intermediates from loading (e.g. LoRA baking) before generation needs the memory.
    gc.collect()
    mx.clear_cache()
    return model


def memory_stats() -> str:
    gb = 1024**3
    return (
        f"active={mx.get_active_memory() / gb:.1f}GB "
        f"cache={mx.get_cache_memory() / gb:.1f}GB "
        f"peak={mx.get_peak_memory() / gb:.1f}GB"
    )


@dataclass
class PromptCacheSlot:
    key: str
    backend: str
    tokens: tuple[int, ...]
    state: Any | None = None


class ActiveModel:
    """Holds at most one model in memory at a time."""

    def __init__(self, executor: ThreadPoolExecutor):
        # MLX work must stay on this one thread; the lock below serialises use of it.
        self.executor = executor
        self.name: str | None = None
        self.backend: str | None = None
        self.model: Any | None = None
        self.cleanup: Callable[[Any], None] | None = None
        self.prompt_cache: PromptCacheSlot | None = None
        self.lock = asyncio.Lock()
        self.waiting_requests: int = 0

    async def run(self, func, *args, **kwargs):
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(self.executor, lambda: func(*args, **kwargs))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # The worker can't be interrupted. Don't let the caller release the lock
            # (and let another model load) until this job has really finished.
            with CancelScope(shield=True):
                while not future.done():
                    try:
                        await asyncio.shield(future)
                    except asyncio.CancelledError:
                        continue
                    except Exception:  # noqa: BLE001 - preserve cancellation while draining work.
                        break
                if not future.cancelled():
                    future.exception()
            raise

    @asynccontextmanager
    async def session(self):
        self.waiting_requests += 1
        try:
            await self.lock.acquire()
        finally:
            self.waiting_requests -= 1

        try:
            yield
        finally:
            self.lock.release()

    async def load(
        self,
        name: str,
        loader: Callable[[], Any],
        *,
        backend: str = "default",
        cleanup: Callable[[Any], None] | None = None,
    ) -> Any:
        if self.name == name and self.backend == backend:
            return self.model

        await self.unload()

        print(f"Loading model: {name} ({backend})")

        def load_and_store():
            # Store on the worker so a cancelled caller can't drop the result,
            # leaving the model in memory with nothing pointing to it to unload.
            self.model = load_sync(loader)
            self.name, self.backend, self.cleanup = name, backend, cleanup

        await self.run(load_and_store)
        print(f"Loaded model: {name} ({memory_stats()})")

        return self.model

    async def unload(self):
        if self.model is None:
            if self.prompt_cache is not None:
                await self.run(setattr, self, "prompt_cache", None)
            return

        print(f"Unloading model: {self.name} ({memory_stats()})")

        if (cleanup := self.cleanup) is not None:

            def close_and_clear():
                self.prompt_cache = None
                cleanup(self.model)
                self.model = self.name = self.backend = self.cleanup = None

            await self.run(close_and_clear)
            print(f"Unloaded ({memory_stats()})")
            return

        # Chat models are a (model, processor, config) tuple; track the model itself.
        target = self.model[0] if isinstance(self.model, tuple) else self.model
        try:
            ref = weakref.ref(target)
        except TypeError:
            ref = None
        del target

        self.model = None
        self.name = None
        self.backend = None

        def clear_cache_and_collect():
            self.prompt_cache = None
            clear_mlx_cache_sync()

        await self.run(clear_cache_and_collect)

        if ref is not None and (leaked := ref()) is not None:
            holders = [type(r).__name__ for r in gc.get_referrers(leaked)]
            del leaked
            raise RuntimeError(
                f"Previous model still alive after unload (held by {holders}); refusing to load another"
            )
        print(f"Unloaded ({memory_stats()})")
