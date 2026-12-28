import io
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from src.core.data_structures import Applicant, Document

ENGINE_PATH = Path(__file__).resolve().parents[1] / "src" / "core" / "engine.py"


class EngineBestPairTest(unittest.TestCase):
    def test_report_keeps_score_and_rotation_of_best_pair(self):
        scores = {
            ("p", "a"): 0.2,
            ("p", "b"): 0.82,
            ("q", "a"): 0.1,
            ("q", "b"): 0.3,
        }
        checked_pairs = []

        def verify_embeddings(left, right):
            checked_pairs.append((left, right))
            value = scores[left, right]
            return {
                "similarity": value,
                "distance": 1 - value,
                "verified": value > 0.4,
            }

        modules = (
            "src.document_processor.extractor",
            "src.face_engine.analyzer",
        )
        with patch.dict(sys.modules, {name: Mock() for name in modules}):
            engine_cls = runpy.run_path(str(ENGINE_PATH))["VerificationEngine"]

        engine = engine_cls()
        engine.extractor.extract_images.side_effect = lambda name: [name]
        engine.analyzer.get_face_embeddings.side_effect = [
            [{"embedding": "p"}, {"embedding": "q"}],
            [
                {"embedding": "a", "rotation_angle": 0},
                {"embedding": "b", "rotation_angle": 90},
            ],
        ]
        engine.analyzer.verify_embeddings.side_effect = verify_embeddings

        case = Applicant(
            "applicant",
            [Document("ref", "primary")],
            [Document("scan", "compare_with")],
        )
        with redirect_stdout(io.StringIO()):
            report = engine.process_applicant(case)

        self.assertEqual(len(checked_pairs), 4)
        self.assertEqual(set(checked_pairs), set(scores))
        self.assertEqual(report["primary_faces_detected"], 2)
        self.assertEqual(len(report["comparisons"]), 1)

        row = report["comparisons"][0]
        self.assertEqual(row["faces_found"], 2)
        self.assertEqual(row["details"], "Comparison complete")
        self.assertIs(row["is_match"], True)
        self.assertEqual(row["confidence"], 0.82)
        self.assertEqual(row["distance"], 0.18)
        self.assertEqual(row["rotation_angle"], 90)


if __name__ == "__main__":
    unittest.main()
