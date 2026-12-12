"""Reuse completed CPU solves after a crash in the middle of a long track."""
from __future__ import annotations

import hashlib

import numpy as np

from rnext.album.store import STAGES, State
from rnext.dsp.mastering import ENGINE, ReconstructionBlock


def checkpoint_solver(state: State, job: str, track: str):
    """Persist only repaired samples. Rebuild overlaps in the original order on resume."""
    def execute(block: ReconstructionBlock):
        source, mask = block.source, block.mask
        signature = [ENGINE, block.frames, block.iterations, source.dtype.str, len(source),
                     hashlib.sha256(np.ascontiguousarray(source)).hexdigest(),
                     hashlib.sha256(np.packbits(mask)).hexdigest()]
        name = f"{track}-block-{block.channel}-{block.start}"

        def solve(out):
            values = block.solve()[mask]
            if not np.isfinite(values).all():
                raise ValueError("invalid reconstructed peak")
            np.save(out / "values.npy", values, allow_pickle=False)
            return {"samples": len(values)}

        step = state.step(job, STAGES[2], name, signature, solve)
        values = np.load(step.path / "values.npy", allow_pickle=False)
        if values.shape != (np.count_nonzero(mask),) or values.dtype != source.dtype:
            raise ValueError("invalid solver checkpoint")
        result = source.copy()
        result[mask] = values
        return result

    return execute
