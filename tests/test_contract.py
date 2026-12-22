import os
import unittest
import numpy as np

try:
    from event_detector_trt import TensorRTDetector
except Exception as exc:
    TensorRTDetector = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


class TestTensorRTContract(unittest.TestCase):
    @unittest.skipUnless(TensorRTDetector is not None, f"extension unavailable: {IMPORT_ERROR}")
    def test_batch_contract(self):
        engine = os.environ.get("EVENT_DETECTOR_TRT_ENGINE")
        if not engine:
            self.skipTest("set EVENT_DETECTOR_TRT_ENGINE to a TensorRT engine")
        batch = int(os.environ.get("EVENT_DETECTOR_TRT_BATCH", "2"))
        model = TensorRTDetector(engine, 0)
        x = np.zeros((batch, 3, 384, 640), dtype=np.float32)
        y = model.infer_batch_raw(x)
        self.assertEqual(y.ndim, 3)
        self.assertEqual(y.shape[0], batch)
        self.assertEqual(y.shape[2], 6)
        self.assertEqual(y.dtype, np.float32)
        self.assertTrue(np.isfinite(y).all())


if __name__ == "__main__":
    unittest.main()
