"""Read-only observation trace around the pinned OC-SORT core.

The upstream algorithm files stay byte-identical. We run the SAME update
bytecode with a private globals dictionary whose track constructor records the
actual observation passed to initialization/update. No extra association, no
IoU matching after tracking, no change to Kalman state or output rows.
"""

from types import FunctionType

import numpy as np

from ._vendor.ocsort.ocsort import OCSort, KalmanBoxTracker


class _ObservedTrack(KalmanBoxTracker):
    def __init__(self, bbox, *args, **kwargs):
        super().__init__(bbox, *args, **kwargs)
        # Native last_observation is a sentinel at birth. Capture the actual
        # constructor input separately, including score, without changing it.
        self.project_observation = np.array(bbox, copy=True)

    def update(self, bbox):
        super().update(bbox)
        self.project_observation = None if bbox is None else np.array(bbox, copy=True)


# The original function/module globals are NEVER monkey-patched. Constructor
# and update methods of KalmanBoxTracker still use the native ID counter.
_update_globals = dict(OCSort.update.__globals__, KalmanBoxTracker=_ObservedTrack)
_native_update = FunctionType(OCSort.update.__code__, _update_globals,
                              OCSort.update.__name__, OCSort.update.__defaults__,
                              OCSort.update.__closure__)


class ObservedOCSort(OCSort):
    """Native outputs plus current-frame observations keyed by positive ID.

    Like the pinned backend, instances must run sequentially within a process.
    Only update(), not update_public(), is supported by this trace.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.current_observations = {}

    def update(self, output_results, img_info, img_size):
        result = _native_update(self, output_results, img_info, img_size)
        self.current_observations = {
            trk.id + 1: tuple(float(v) for v in trk.project_observation)
            for trk in self.trackers
            if trk.time_since_update == 0 and trk.project_observation is not None
        }
        return result
