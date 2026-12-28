"""Model-free lifecycle and concurrency tests for idle-only reservation."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

from dev.benchmarks.serving.cooperative_reservation import (
    GIB,
    Reservation,
    ReservationController,
    ReservationUnavailable,
)


def snapshot(footprint=GIB, released=True, restoring=False, pressure=1):
    return {
        "weights": {"released": released, "restoring": restoring},
        "footprint_bytes": footprint,
        "host": {"pressure": pressure},
    }


class ReservationTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.infer = Mock(return_value="verified")
        self.snapshot = Mock(return_value=snapshot(9 * GIB, released=False))

        def native_release():
            self.snapshot.return_value = snapshot()
            return {"before": {"footprint_bytes": 9 * GIB}}

        self.release = Mock(side_effect=native_release)
        self.controller = ReservationController(
            infer=self.infer,
            release=self.release,
            snapshot=self.snapshot,
            clock=lambda: self.now,
            minimum_reclaim_bytes=3 * GIB,
        )

    def test_idle_hold_rejects_until_owner_finishes(self):
        handle = self.controller.begin(10)
        self.assertEqual(handle.reclaimed_bytes, 8 * GIB)
        self.assertEqual(self.controller.verify_held(handle)["state"], "held")
        with self.assertRaisesRegex(ReservationUnavailable, "held"):
            self.controller.request("text")
        self.infer.assert_not_called()
        self.controller.finish(handle)
        self.assertEqual(self.controller.request("text"), "verified")
        self.infer.assert_called_once_with("text")

    def test_expiry_never_automatically_reopens(self):
        handle = self.controller.begin(1)
        self.now += 1
        self.assertEqual(self.controller.status()["state"], "expired")
        self.assertEqual(self.controller.verify_held(handle)["state"], "expired")
        with self.assertRaisesRegex(ReservationUnavailable, "expired"):
            self.controller.request("text")
        self.controller.finish(handle)
        self.assertEqual(self.controller.status()["state"], "open")

    def test_stale_and_fabricated_handles_cannot_finish_current(self):
        old = self.controller.begin(5)
        self.controller.finish(old)
        current = self.controller.begin(5)
        other = Reservation(
            current.deadline,
            current.footprint_bytes,
            current.reclaimed_bytes,
            current.settlement_seconds,
        )
        for invalid in (old, other):
            with self.assertRaises(ReservationUnavailable):
                self.controller.finish(invalid)
        self.assertEqual(self.controller.status()["state"], "held")
        self.controller.finish(current)

    def test_release_failure_prevents_admission(self):
        self.release.side_effect = RuntimeError("release error")
        with self.assertRaises(RuntimeError):
            self.controller.begin(5)
        self.assertEqual(self.controller.status()["state"], "faulted")
        with self.assertRaises(ReservationUnavailable):
            self.controller.request("text")

    def test_rejects_bad_native_state_or_footprint(self):
        for bad in (
            snapshot(released=False),
            snapshot(restoring=True),
            snapshot(footprint=5 * GIB),
            snapshot(pressure=2),
            snapshot(footprint=0),
        ):
            # Start resident, then make the post-release status invalid.
            observed = Mock(side_effect=[snapshot(9 * GIB, released=False), bad])
            control = ReservationController(
                infer=self.infer, release=self.release, snapshot=observed
            )
            with self.assertRaises(ReservationUnavailable):
                control.begin(5)
            self.assertEqual(control.status()["state"], "faulted")

    def test_drift_while_held_closes_admission(self):
        lease = self.controller.begin(5)
        self.snapshot.return_value = snapshot(released=False)
        with self.assertRaises(ReservationUnavailable):
            self.controller.verify_held(lease)
        with self.assertRaisesRegex(ReservationUnavailable, "faulted"):
            self.controller.request("text")

    def test_active_request_refuses_hold_without_release(self):
        started, finish = Event(), Event()

        def blocking_infer():
            started.set()
            self.assertTrue(finish.wait(2))
            return "correct"

        control = ReservationController(
            infer=blocking_infer, release=self.release, snapshot=self.snapshot
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(control.request)
            try:
                self.assertTrue(started.wait(2))
                with self.assertRaisesRegex(ReservationUnavailable, "inference"):
                    control.begin(5)
                self.release.assert_not_called()
            finally:
                finish.set()
            self.assertEqual(pending.result(), "correct")
        self.assertEqual(control.status()["state"], "open")

    def test_acquiring_atomically_refuses_other_operations(self):
        started, finish = Event(), Event()

        def blocking_release():
            started.set()
            self.assertTrue(finish.wait(2))
            return {"before": {"footprint_bytes": 9 * GIB}}

        control = ReservationController(
            infer=self.infer,
            release=blocking_release,
            snapshot=Mock(side_effect=[snapshot(9 * GIB, released=False), snapshot()]),
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(control.begin, 5)
            try:
                self.assertTrue(started.wait(2))
                with self.assertRaisesRegex(ReservationUnavailable, "acquiring"):
                    control.request("text")
                with self.assertRaisesRegex(ReservationUnavailable, "acquiring"):
                    control.begin(5)
            finally:
                finish.set()
            lease = pending.result()
        self.infer.assert_not_called()
        control.finish(lease)

    def test_close_during_acquisition_never_reopens(self):
        started, finish = Event(), Event()

        def blocking_release():
            started.set()
            self.assertTrue(finish.wait(2))
            return {"before": {"footprint_bytes": 9 * GIB}}

        control = ReservationController(
            infer=self.infer,
            release=blocking_release,
            snapshot=Mock(side_effect=[snapshot(9 * GIB, released=False), snapshot()]),
        )
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(control.begin, 5)
            try:
                self.assertTrue(started.wait(2))
                control.close()
            finally:
                finish.set()
            with self.assertRaisesRegex(ReservationUnavailable, "closed"):
                pending.result()
        self.assertEqual(control.status()["state"], "closed")

    def test_already_released_acquires_without_redundant_release(self):
        self.snapshot.return_value = snapshot()
        lease = self.controller.begin(10)
        self.assertFalse(lease.released_now)
        self.assertEqual(lease.reclaimed_bytes, 0)
        self.release.assert_not_called()
        self.controller.finish(lease)

    def test_existing_restore_is_deferred_without_release(self):
        self.snapshot.return_value = snapshot(restoring=True)
        with self.assertRaisesRegex(ReservationUnavailable, "native_not_ready"):
            self.controller.begin(5)
        self.release.assert_not_called()
        self.assertEqual(self.controller.status()["state"], "faulted")

    def test_smaller_resident_model_can_reach_absolute_threshold(self):
        observe = Mock(side_effect=[snapshot(2 * GIB, released=False), snapshot(GIB)])
        control = ReservationController(
            infer=self.infer, release=lambda: None, snapshot=observe
        )
        lease = control.begin(5)
        self.assertTrue(lease.released_now)
        self.assertEqual(lease.reclaimed_bytes, GIB)

    def test_inference_failure_keeps_admission_faulted(self):
        self.infer.side_effect = RuntimeError("inference error")
        with self.assertRaisesRegex(RuntimeError, "inference error"):
            self.controller.request("text")
        with self.assertRaisesRegex(ReservationUnavailable, "faulted"):
            self.controller.begin(5)
        self.release.assert_not_called()

    def test_invalid_duration_has_no_effect(self):
        for bad in (0, -1, 61, float("nan"), float("inf"), True, None):
            with self.assertRaises(ValueError):
                self.controller.begin(bad)
        self.release.assert_not_called()


if __name__ == "__main__":
    unittest.main()
