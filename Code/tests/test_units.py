"""Fast unit checks for the publication pipeline; no GPU or network calls."""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LORA = ROOT / "Code/lora/src"
EXP1 = ROOT / "Code/attribution/experiment_01"
EXP2 = ROOT / "Code/attribution/experiment_01_v2"
sys.path[:0] = [str(LORA), str(EXP1), str(EXP2)]


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class ApiUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = import_file("unit_api", ROOT / "Code/api_generation/run_campaign.py")

    def test_reasoning_policy_rejects_mandatory_and_selects_controls(self):
        policy = self.api.reasoning_policy("openai/gpt-4.1", {})
        self.assertFalse(policy["capable"])
        with self.assertRaisesRegex(RuntimeError, "mandatory"):
            self.api.reasoning_policy("vendor/mandatory", {"reasoning": {"mandatory": True}})
        qwen = self.api.reasoning_policy("qwen/qwen3-8b", {"supported_parameters": ["reasoning"]})
        self.assertTrue(qwen["qwen_no_think"])
        self.assertEqual(qwen["request"], {"effort": "none"})
        gemini = self.api.reasoning_policy("google/gemini-2.5-flash",
                                            {"supported_parameters": ["reasoning"]})
        self.assertEqual(gemini["request"], {"max_tokens": 0})

    def test_resume_rejects_mismatched_prompts_and_restores_text_columns(self):
        prompts = pd.DataFrame({"__prompt_id": ["p1", "p2"],
                                "__prompt_text": ["First", "Second"]})
        old = self.api.blank_output_df(prompts, "D1", "openai/gpt-4.1")
        old["response"] = np.nan
        normalized = self.api.normalize_existing_df(
            old, prompts, "D1", "openai/gpt-4.1", "canonical", "")
        self.assertEqual(normalized["response"].tolist(), ["", ""])
        changed = old.copy()
        changed.loc[1, "__prompt_text"] = "A different prompt"
        with self.assertRaisesRegex(ValueError, "prompt mismatch"):
            self.api.normalize_existing_df(
                changed, prompts, "D1", "openai/gpt-4.1", "canonical", "")
        with self.assertRaisesRegex(ValueError, "expected 2 rows"):
            self.api.normalize_existing_df(
                old.iloc[:1], prompts, "D1", "openai/gpt-4.1", "canonical", "")

    def test_embedding_text_cap_hashes_the_text_sent(self):
        with patch.object(self.api, "EMBED_MAX_TOKENS", 3):
            sent, digest, count, truncated = self.api.prepare_embed_text(
                "An intentionally long sentence with many separate words.")
        self.assertTrue(truncated)
        self.assertGreater(count, 3)
        self.assertEqual(digest, self.api.text_hash(sent))
        self.assertLessEqual(len(self.api.ENC.encode(sent)), 3)


class AttributionUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from exp1 import data, features
        import revised_transforms
        cls.data, cls.features, cls.transforms = data, features, revised_transforms

    def test_edge_crop_boundaries_and_cumulative_order(self):
        cases = [(10, 0), (11, 1), (20, 1), (21, 5), (50, 5), (51, 15)]
        for n, each_side in cases:
            words = [f"word{i}" for i in range(n)]
            with self.subTest(words=n):
                self.assertEqual(self.transforms.exclusive_length_bucket(n),
                                 "<=10" if n <= 10 else "11-20" if n <= 20
                                 else "21-50" if n <= 50 else ">50")
                cropped = self.transforms.adaptive_edge_crop("  ".join(words))
                self.assertEqual(cropped.split(), words[each_side:n-each_side])
        self.assertIsNone(self.transforms.adaptive_edge_crop(" \n "))
        raw = "# Heading\n- First item. Middle words here. End!"
        views = self.transforms.cumulative_views_v2(raw, {})
        self.assertEqual(views["T0"], raw)
        self.assertEqual(views["T1"], raw)  # 8 words: tiny band preserves text.
        self.assertNotEqual(views["T2"], views["T1"])  # Formatting removed.
        self.assertEqual(set(views), {"T0", "T1", "T2", "T3"})

    def test_prompt_folds_are_deterministic_and_exclusions_are_global(self):
        prompts = {ds: pd.DataFrame({"dataset": ds, "prompt_id": list(map(str, range(11)))})
                   for ds in ("D1", "D2")}
        duplicate = pd.DataFrame({"exclude": ["D2|10"]})
        args = (prompts, 42, {"D1|10"}, duplicate)
        folds = self.data.make_folds(*args)
        pd.testing.assert_frame_equal(folds, self.data.make_folds(*args))
        self.assertEqual(len(folds), 20)
        self.assertTrue(folds.prompt_key.is_unique)
        self.assertEqual(set(folds.fold), set(range(5)))
        self.assertEqual(folds.groupby(["dataset", "fold"]).size().unique().tolist(), [2])
        with self.assertRaisesRegex(RuntimeError, "Cannot construct 5"):
            self.data.make_folds({"D1": prompts["D1"].iloc[:4]}, 42, set())

    def test_embedding_loader_filters_missing_and_supports_legacy_ids(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "embeddings.npz"
            vectors = np.array([[1, 2], [np.nan, 3], [0, 0]], dtype=np.float32)
            np.savez(path, prompt_ids=np.array(["a", "b", "c"], dtype=object),
                     response_embeddings=vectors, success_mask=[True, True, True],
                     text_hashes=np.array(["ha", "hb", "hc"]))
            result = self.data.load_embedding_npz(path, 2)
            self.assertEqual(set(result), {"a"})
            self.assertEqual(result["a"][1], "ha")
            self.assertEqual(self.data.load_embedding_npz(path, 3), {})

    def test_centering_keeps_each_prompt_group_zero_mean(self):
        df = pd.DataFrame({
            "prompt_key": ["p1", "p1", "p2", "p2"],
            "row_key": ["a", "b", "c", "d"],
            "_embedding": [np.array([1., 2.]), np.array([3., 4.]), None,
                           np.array([9., 9.])],
        })
        result = self.features.centered_embeddings(df)
        np.testing.assert_allclose(np.stack(result.iloc[:2]["_embedding"]).mean(0), 0)
        self.assertIsNone(result.iloc[2]["_embedding"])
        self.assertIsNone(result.iloc[3]["_embedding"])

    def test_inner_classifier_split_keeps_all_models_of_a_prompt_together(self):
        from exp1.ml import inner_prompt_split
        rows = [{"dataset": ds, "prompt_key": f"{ds}|{i}", "model": model}
                for ds in ("D1", "D2") for i in range(10) for model in ("a", "b", "c")]
        df = pd.DataFrame(rows)
        train, valid = inner_prompt_split(df, seed=23, outer_fold=1)
        self.assertEqual(int(valid.sum()), 12)  # 2 prompts per dataset, 3 models each.
        self.assertFalse(set(df.loc[train, "prompt_key"]) & set(df.loc[valid, "prompt_key"]))
        train2, valid2 = inner_prompt_split(df, seed=23, outer_fold=1)
        np.testing.assert_array_equal(train, train2)
        np.testing.assert_array_equal(valid, valid2)


class LoraUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.common = import_file("unit_lora_common", LORA / "common.py")
        cls.smoke = import_file("unit_smoke", ROOT / "Code/smoke/run_live.py")

    def test_smoke_fixture_has_a_step_after_warmup(self):
        training = json.loads((ROOT / "Code/lora/config/experiment.json").read_text())["training"]
        count = self.smoke.lora_smoke_example_count(training)
        self.assertEqual(count, 32)
        self.assertEqual(count // (training["per_device_train_batch_size"]
                                   * training["gradient_accumulation_steps"]), 2)
        self.assertEqual(math.ceil(training["warmup_ratio"] * 2), 1)
        with self.assertRaisesRegex(ValueError, "warmup"):
            self.smoke.lora_smoke_example_count(dict(training, warmup_ratio=1.0))

    def test_strength_is_absolute_and_restores_original_scaling(self):
        class Layer:
            def __init__(self):
                self.scaling = {"default": 2.0}

        class Model:
            def __init__(self, layers):
                self.layers = layers
            def modules(self):
                return self.layers

        packages = {}
        for name in ("peft", "peft.tuners", "peft.tuners.lora"):
            module = types.ModuleType(name)
            module.__path__ = []
            packages[name] = module
        layer_module = types.ModuleType("peft.tuners.lora.layer")
        layer_module.LoraLayer = Layer
        packages[layer_module.__name__] = layer_module
        with patch.dict(sys.modules, packages):
            layer = Layer()
            model = Model([layer])
            for strength, expected in ((0.0, 0.0), (1.0, 2.0), (0.4, 0.8), (1.0, 2.0)):
                self.common.set_lora_strength(model, strength)
                self.assertAlmostEqual(layer.scaling["default"], expected)
            with self.assertRaisesRegex(RuntimeError, "No active LoRA"):
                self.common.set_lora_strength(Model([]), 1.0)

    def test_training_data_filters_bad_gsm8k_rows(self):
        class Dataset:
            def shuffle(self, **kwargs):
                self.shuffle_args = kwargs
                return self
            def __iter__(self):
                return iter([
                    {"question": "too short", "answer": "short"},
                    {"question": "A sufficiently long arithmetic question with details?",
                     "answer": "The complete answer is forty two."},
                ])

        fake = types.ModuleType("datasets")
        fake.load_dataset = lambda *a, **kw: Dataset()
        with patch.dict(sys.modules, {"datasets": fake}):
            prepare = import_file("unit_prepare", LORA / "prepare_train_data.py")
            rows = list(prepare.gsm8k_rows(123))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["adaptation_dataset"], "gsm8k")
        self.assertEqual(rows[0]["source_dataset"], "openai/gsm8k")

    def test_export_rejects_incomplete_and_duplicate_groups(self):
        export = import_file("unit_lora_export", LORA / "export_outputs.py")
        cfg = {"output": {"checkpoint_file": "one.jsonl"},
               "evaluation": {"expected_rows_per_dataset": 2},
               "generation": {"replicates": 1}}
        row = {"task_id": "t1", "status": "ok", "response": "Answer",
               "dataset": "D1", "family": "qwen", "base_model_id": "Qwen/Qwen3-8B",
               "adaptation_dataset": "gsm8k", "adapter_strength": 1.0,
               "replicate": 1, "__prompt_id": "p1"}
        with tempfile.TemporaryDirectory() as td, \
             patch.object(export, "load_config", return_value=cfg), \
             patch.object(sys, "argv", ["export_outputs.py", "--run-dir", td]):
            with patch.object(export, "read_jsonl", return_value=[row]):
                with self.assertRaisesRegex(RuntimeError, "Incomplete export group"):
                    export.main()
            duplicate = dict(row, task_id="t2")
            with patch.object(export, "read_jsonl", return_value=[row, duplicate]):
                with self.assertRaisesRegex(RuntimeError, "Duplicate prompt ids"):
                    export.main()


class TeacherStudentUnits(unittest.TestCase):
    def test_seed_output_and_resume_row_validation(self):
        fake_torch = types.ModuleType("torch")
        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.hf_hub_download = lambda *a, **kw: None
        fake_transformers = types.ModuleType("transformers")
        for name in ("AutoModelForCausalLM", "AutoTokenizer", "BitsAndBytesConfig"):
            setattr(fake_transformers, name, object())
        with patch.dict(sys.modules, {"torch": fake_torch, "huggingface_hub": fake_hub,
                                      "transformers": fake_transformers}):
            teacher = import_file("unit_teacher",
                ROOT / "Code/teacher_student/generate_distillation_outputs.py")
        self.assertEqual(teacher.batch_seed(7, "model", "D1", [0, 1]),
                         teacher.batch_seed(7, "model", "D1", [0, 1]))
        self.assertNotEqual(teacher.batch_seed(7, "model", "D1", [0, 1]),
                            teacher.batch_seed(7, "model", "D1", [1, 0]))
        src = pd.DataFrame({"__prompt_id": ["0", "1"], "__prompt_text": ["a", "b"]})
        spec = {"id": "vendor/model", "family": "f", "role": "student"}
        out = teacher.init_output(src, spec)
        self.assertEqual(out.generation_status.tolist(), ["pending", "pending"])
        self.assertFalse(teacher.complete("  "))
        self.assertTrue(teacher.complete("response"))
        with tempfile.TemporaryDirectory() as td, patch.object(teacher, "OUTPUT_ROOT", Path(td)):
            path = Path(td) / "D1" / "D1__vendor__model.csv"
            path.parent.mkdir()
            out.iloc[:1].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "row mismatch"):
                teacher.load_or_init(src, "D1", spec)
            out.to_csv(path, index=False)
            restored, actual = teacher.load_or_init(src, "D1", spec)
            self.assertEqual(actual, path)
            self.assertEqual(len(restored), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
