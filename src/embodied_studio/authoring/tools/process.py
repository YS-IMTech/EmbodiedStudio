"""Process lifecycle: off-loop file work, child start and stop, worker exit."""

import asyncio
from contextlib import suppress
import os
import signal
import sys

from embodied_studio.json_files import write_json


async def blocking_checkpoint(function, *args, **kwargs):
    """Slow trusted file work must not block worker heartbeats or outlive its owner."""
    work = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        # Thread cancellation is not an operation rollback. Even repeated stop
        # requests wait for active file writes before releasing worker ownership.
        while not work.done():
            try:
                await asyncio.shield(work)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        try:
            work.result()
        except Exception:
            pass
        raise


async def start_process(command, *, cwd, env, log, pass_fds=()):
    """Start a child in its own process group, logging to `log`; a cancelled start still stops it."""
    spawning = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
            pass_fds=pass_fds,
        )
    )
    try:
        return await asyncio.shield(spawning)
    except BaseException:
        await stop_process(await spawning)
        raise


async def stop_process(process):
    # The parent may already have exited while its children remain alive.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), 3)
    except TimeoutError:
        pass
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    await process.wait()


def finish_worker(app, output, report, success):
    """Write a simulator worker's report.json, then exit 1 on failure or close the app.

    Kit's immediate close always exits zero, so a failed run exits explicitly once its
    report is saved. A report that is not strict JSON becomes a failure report, so the
    worker still exits. Without an app the caller decides the exit status.
    """
    try:
        write_json(output / "report.json", report)
    except (TypeError, ValueError) as error:
        report.clear()
        report.update(status="failed", error=f"Worker report is not strict JSON: {error}")
        write_json(output / "report.json", report)
    sys.stdout.flush()
    sys.stderr.flush()
    if app is None:
        return
    if report["status"] != success:
        os._exit(1)
    # One-shot workers have written their synchronous outputs; full Kit teardown
    # can hang in the pinned headless runtime.
    app.close(wait_for_replicator=False, skip_cleanup=True)
