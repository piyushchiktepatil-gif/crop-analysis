import unittest
from utils.pipeline_class import CropRecommendationPipeline

class TestCropPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = CropRecommendationPipeline()
        cls.pipeline.load()

    # --- Validation Tests ---
    def test_val_missing_key(self):
        v, e = self.pipeline.validate({"N": 10})
        self.assertFalse(v)
    def test_val_invalid_type(self):
        v, e = self.pipeline.validate({"N": "hello", "P": 40, "K": 40, "temperature": 20, "humidity": 50, "ph": 6.5, "rainfall": 100})
        self.assertFalse(v)
    def test_val_out_of_range_N(self):
        v, e = self.pipeline.validate({"N": 999, "P": 40, "K": 40, "temperature": 20, "humidity": 50, "ph": 6.5, "rainfall": 100})
        self.assertFalse(v)
    def test_val_out_of_range_pH(self):
        v, e = self.pipeline.validate({"N": 40, "P": 40, "K": 40, "temperature": 20, "humidity": 50, "ph": 15, "rainfall": 100})
        self.assertFalse(v)
    def test_val_correct(self):
        v, e = self.pipeline.validate({"N": 40, "P": 40, "K": 40, "temperature": 20, "humidity": 50, "ph": 6.5, "rainfall": 100})
        self.assertTrue(v)

    # --- Preprocessing Tests ---
    def test_preprocess_returns_array(self):
        if self.pipeline.preprocessor:
            res = self.pipeline.preprocessor.preprocess_single_input({"N": 40, "P": 40, "K": 40, "temperature": 20, "humidity": 50, "ph": 6.5, "rainfall": 100})
            self.assertEqual(res.shape[0], 1)
            
    # --- Prediction Output Tests ---
    def test_pred_returns_dict(self):
        res = self.pipeline.predict({"N": 40, "P": 40, "K": 40, "temperature": 20, "humidity": 50, "ph": 6.5, "rainfall": 100})
        self.assertIsInstance(res, dict)
    def test_pred_has_crop(self):
        res = self.pipeline.predict({"N": 40, "P": 40, "K": 40, "temperature": 20, "humidity": 50, "ph": 6.5, "rainfall": 100})
        self.assertIn("crop", res)
    def test_pred_has_confidence(self):
        res = self.pipeline.predict({"N": 40, "P": 40, "K": 40, "temperature": 20, "humidity": 50, "ph": 6.5, "rainfall": 100})
        self.assertIn("confidence", res)

if __name__ == '__main__':
    unittest.main()
