"""Fast unit tests for data representation, split and object-level evaluation."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from src.plots import seed_sd
from src.imaging import compose,shift_template,yolo_box
from src.evaluate import match_objects,classification_report,object_accuracy
from src.prepare import parse_boxes,parse_split,Pair,choose_validation,audit

class PipelineTests(unittest.TestCase):
    def test_seed_error_bars(self):
        self.assertIsNone(seed_sd(pd.Series([0.9])))
        self.assertAlmostEqual(seed_sd(pd.Series([0.8, 0.9, 1.0])), 0.1)
        self.assertEqual(seed_sd(pd.Series([0.9, 0.9])), 0.0)

    def test_baseline_and_template(self):
        i=np.array([[1,2,3],[4,5,6]],dtype=np.uint8)
        t=np.array([[9,8,7],[6,5,4]],dtype=np.uint8)
        b=compose(i)
        self.assertTrue(np.array_equal(b[:,:,0],i))
        self.assertTrue(np.array_equal(b[:,:,1],i))
        g=compose(i,t,1)
        np.testing.assert_array_equal(g[:,:,0],i)
        np.testing.assert_array_equal(g[:,:,2],i)
        np.testing.assert_array_equal(g[:,:,1],[[9,9,8],[6,6,5]])
        with self.assertRaises(ValueError): compose(i,np.zeros((3,3)))
    def test_yolo_conversion(self):
        self.assertEqual(yolo_box([0,0,10,20,2],20,40),[2,.25,.25,.5,.5])
    def test_annotations_and_split(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"00041000.txt"; p.write_text("0, 0, 10, 10, 1\n2 3 12 13 6\n")
            self.assertEqual(parse_boxes(p,20,20),[[0,0,10,10,0],[2,3,12,13,5]])
            p.write_text("group00041/00041/00041000.jpg group00041/00041_not/00041000.txt\n")
            self.assertEqual(parse_split(p),["00041000"])
    def test_match_wrong_class_background_and_duplicate(self):
        gt=[[0,0,10,10],[20,20,30,30],[40,40,50,50]]
        pred=[[0,0,10,10],[20,20,30,30],[0,0,9,9],[60,60,70,70]]
        matrix=match_objects(gt,[0,1,2],pred,[0,3,0,4])
        self.assertEqual(matrix[0,0],1)
        self.assertEqual(matrix[1,3],1)
        self.assertEqual(matrix[2,6],1)
        self.assertEqual(matrix[6,0],1)
        self.assertEqual(matrix[6,4],1)
        self.assertEqual(matrix.sum(),5)
        self.assertAlmostEqual(object_accuracy(matrix),.2)
        report=classification_report(matrix)
        self.assertEqual(report.iloc[0].precision,.5)
        self.assertEqual(report.iloc[0].recall,1)
    def test_group_split_no_leakage(self):
        rows=[]
        for g in range(5):
            for j in range(4):
                rows.append(Pair(f"{g}{j}",f"group{g}",Path("i"),Path("t"),Path("a"),
                                 [[0,0,1,1,k] for k in range(6)],1,1,f"hash-{g}-{j}","trainval"))
        choose_validation(rows)
        with tempfile.TemporaryDirectory() as t:
            summary=audit(rows,Path(t))
            self.assertEqual(summary["pairs"]["val"],4)
            self.assertEqual(summary["pairs"]["train"],16)
if __name__=="__main__":
    unittest.main()
