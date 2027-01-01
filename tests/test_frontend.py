"""Run the bundled DeepPCB pair through every Phase III checkpoint on CPU."""
from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class FrontendSmokeTest(unittest.TestCase):
    def test_all_models_and_shift(self):
        app = AppTest.from_file(str(ROOT / "frontend/app.py"), default_timeout=120).run()

        def check():
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertFalse(app.warning)

        def counts():
            return [int(m.value) for m in app.metric if m.label == "Detected candidate defects"]

        def detect():
            app.button[0].click().run()
            check()
            self.assertEqual(len(counts()), 1)
            self.assertGreater(counts()[0], 0)
            self.assertEqual(len(app.dataframe), 2)
            print(app.selectbox[0].value, app.selectbox[1].value, counts()[0], flush=True)

        check()
        self.assertEqual(len(app.tabs), 3)
        self.assertTrue(app.checkbox[0].value)
        self.assertIn("Template-guided", app.selectbox[0].value)
        self.assertEqual(app.selectbox[1].value, 42)
        self.assertEqual([m.value for m in app.metric],
                         ["89.52 ± 1.32%", "93.23 ± 0.82%", "98.58 ± 0.10%"])
        self.assertEqual(len(app.dataframe[0].value), 21)
        models = app.selectbox[0].options
        self.assertEqual(len(models), 3)
        for model in models:
            app.selectbox[0].select(model).run()
            self.assertEqual(app.selectbox[1].options, ["42", "123", "2026"])
            for seed in (42, 123, 2026):
                app.selectbox[1].select(seed).run()
                self.assertFalse(counts())
                detect()
                original = counts()
                app.run()
                check()
                self.assertEqual(counts(), original)

        app.selectbox[0].select(next(m for m in models if "Template-guided" in m)).run()
        app.selectbox[1].select(42).run()
        detect()
        app.select_slider[0].set_value(16).run()
        self.assertFalse(counts())
        detect()
        app.slider[0].set_value(0.5).run()
        self.assertFalse(counts())
        app.checkbox[0].uncheck().run()
        check()
        self.assertTrue(app.button[0].disabled)


if __name__ == "__main__":
    unittest.main(verbosity=2)
