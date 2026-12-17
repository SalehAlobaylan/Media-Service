"""Finite, independent admission gates for paid STT, CLIP, and OCR work."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from src.utils.metrics import workload_admission_total


class WorkloadOverloadedError(RuntimeError):
    pass


class WorkloadAdmission:
    # One hosted STT, one CLIP inference, and two bounded OCR workers fit the
    # smallest supported API instance; they are independent so none starves another.
    def __init__(
        self,
        stt_limit: int = 1,
        clip_limit: int = 1,
        ocr_limit: int = 2,
        wait_seconds: float = 0.25,
    ):
        self._semaphores = {
            "stt": asyncio.Semaphore(stt_limit),
            "clip": asyncio.Semaphore(clip_limit),
            "ocr": asyncio.Semaphore(ocr_limit),
        }
        self._wait_seconds = wait_seconds
        self._clip_executor = ThreadPoolExecutor(
            max_workers=clip_limit, thread_name_prefix="media-clip"
        )
        self._ocr_executor = ThreadPoolExecutor(
            max_workers=ocr_limit, thread_name_prefix="media-ocr"
        )

    @asynccontextmanager
    async def acquire(self, workload: str):
        semaphore = self._semaphores[workload]
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=self._wait_seconds)
        except TimeoutError as exc:
            workload_admission_total.labels(workload=workload, outcome="rejected").inc()
            raise WorkloadOverloadedError(f"{workload} workload is saturated") from exc
        workload_admission_total.labels(workload=workload, outcome="admitted").inc()
        try:
            yield
        finally:
            semaphore.release()

    async def run_clip(self, fn, *args):
        async with self.acquire("clip"):
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._clip_executor, fn, *args)

    async def run_ocr(self, fn, *args):
        async with self.acquire("ocr"):
            loop = asyncio.get_running_loop()
            return await loop.run_in_executor(self._ocr_executor, fn, *args)

    def shutdown(self) -> None:
        self._clip_executor.shutdown(wait=False, cancel_futures=True)
        self._ocr_executor.shutdown(wait=False, cancel_futures=True)
