"""Smoke test the actual included checkpoint files and Streamlit UI."""
from pathlib import Path
import sys
import unittest
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

class FrontendSmokeTest(unittest.TestCase):
    def test_all_models_and_shift(self):
        app=AppTest.from_file(str(ROOT/"frontend/app.py"),default_timeout=120).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs),3)
        self.assertTrue(app.checkbox[0].value)
        checkpoints=app.selectbox[0].options
        self.assertEqual(len(checkpoints),3)
        for model in checkpoints:
            app.selectbox[0].select(model).run()
            self.assertFalse(app.exception)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            count=[m.value for m in app.metric if m.label=="Detected candidate defects"]
            self.assertEqual(len(count),1)
            self.assertGreater(int(count[0]),0)
            self.assertEqual(len(app.dataframe),2)
            print(f"{model}: {count[0]} candidate defects",flush=True)
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(len([m for m in app.metric if m.label=="Detected candidate defects"]),1)
        template=next(m for m in checkpoints if "Template-guided" in m)
        app.selectbox[0].select(template).run()
        app.select_slider[0].set_value(16).run()
        self.assertFalse([m for m in app.metric if m.label=="Detected candidate defects"])
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        count=[m.value for m in app.metric if m.label=="Detected candidate defects"]
        self.assertEqual(len(count),1)
        print(f"Template-guided, 16 px shift: {count[0]} candidate defects",flush=True)

if __name__=="__main__":
    unittest.main(verbosity=2)
