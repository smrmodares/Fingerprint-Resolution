"""Small, isolated checks of the published pipeline (no API calls or GPU)."""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
API = ROOT / "Code/api_generation/run_campaign.py"
EXP = ROOT / "Code/attribution/experiment_01_v2"
sys.path[:0] = [str(EXP), str(EXP.parent / "experiment_01")]


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    status = 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def text(self):
        return json.dumps({"id": "smoke", "model": "openai/gpt-4.1",
                           "choices": [{"message": {"content": "A short test answer."}}],
                           "usage": {"prompt_tokens": 5, "completion_tokens": 5,
                                     "total_tokens": 10, "cost": 0.0}})


class FakeSession:
    def __init__(self, payloads):
        self.payloads = payloads

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    def post(self, url, json, timeout, **kwargs):
        self.payloads.append(json)
        return FakeResponse()


class PipelineSmoke(unittest.TestCase):
    def test_paraphrase_transport_uses_frozen_settings_and_p1_schema(self):
        from revised_provider_openrouter import chat_one_openrouter

        cfg = json.loads((EXP / "config.json").read_text())
        p1 = ("You are performing controlled partial editing for a scientific experiment.\n"
              "Requested indices: [0]\nTARGETS: []")
        payloads = []
        ok, content, _ = asyncio.run(chat_one_openrouter(
            FakeSession(payloads), "mock-only", "ignored", p1, cfg))
        self.assertTrue(ok)
        self.assertTrue(content)
        self.assertEqual(payloads[0]["model"], cfg["paraphrase_model"])
        self.assertEqual(payloads[0]["response_format"]["type"], "json_schema")
        self.assertEqual(payloads[0]["max_tokens"], cfg["paraphrase_max_tokens"])
        payloads.clear()
        ok, _, _ = asyncio.run(chat_one_openrouter(
            FakeSession(payloads), "mock-only", "ignored", "Paraphrase this whole response.", cfg))
        self.assertTrue(ok)
        self.assertNotIn("response_format", payloads[0])

    def test_one_api_generation_writes_checkpoint(self):
        api = import_file("smoke_api", API)
        model = "openai/gpt-4.1"
        prompt = pd.DataFrame([{"__prompt_id": "smoke-0", "__prompt_text": "Explain a test.",
                                "dataset": "D1"}])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "response.csv"
            state = {("D1", model): {"df": api.blank_output_df(prompt, "D1", model), "path": path}}
            jobs = api.build_jobs(state)
            payloads = []
            policy = {"capable": False, "request": None, "method": "not_applicable",
                      "qwen_no_think": False, "selected_provider_tag": None}
            with patch.object(api.aiohttp, "TCPConnector", return_value=None), \
                 patch.object(api.aiohttp, "ClientSession", return_value=FakeSession(payloads)):
                result = asyncio.run(api.generate_all("mock-only", state, jobs, {model: policy}))
            saved = pd.read_csv(path)
            self.assertEqual(result["new_success"], 1)
            self.assertEqual(saved.loc[0, "response"], "A short test answer.")
            self.assertEqual(saved.loc[0, "status"], "success")
            self.assertEqual(len(payloads), 1)
            self.assertEqual((payloads[0]["temperature"], payloads[0]["top_p"],
                              payloads[0]["max_tokens"]), (1.0, 0.9, 2048))

    def test_all_local_views_and_five_fold_eight_way(self):
        from revised_transforms import cumulative_views_v2, controlled_paraphrase_view_v2
        from revised_ml import evaluate_oof_fast
        from exp1.features import FeatureSpace, centered_embeddings
        from revised_combined import install_combined_patch
        import revised_ml

        cfg = json.loads((EXP / "config.json").read_text())
        text = "# Opening\n- First item. Then a middle sentence with extra words and clear context. End here!"
        views = cumulative_views_v2(text, cfg)
        self.assertEqual(set(views), {"T0", "T1", "T2", "T3"})
        self.assertTrue(all(isinstance(x, str) and x.strip() for x in views.values()))
        para = "Here is a fresh way to express the same idea, with several additional words."
        for name in ("P1", "P2"):
            star = controlled_paraphrase_view_v2(para, cfg)
            self.assertTrue(star.strip(), name + "_star")

        # One synthetic prompt block is shared by all eight labels in each fold.
        models = list(cfg["representatives"].values())
        rng = np.random.default_rng(7)
        rows = []
        for i in range(10):
            for j, model in enumerate(models):
                rows.append({"dataset": "D1", "prompt_id": str(i), "prompt_key": f"D1::{i}",
                             "row_key": f"D1::{i}::{j}", "model": model, "label": model,
                             "fold": i % 5,
                             "text": f"Common prompt {i}. Model style {j} offers a clear answer "
                                     f"with several useful details and a final thought.",
                             "_embedding": rng.normal(size=12).astype(np.float32) + j})
        df = pd.DataFrame(rows)
        centered = centered_embeddings(df)
        for _, block in centered.groupby("prompt_key"):
            np.testing.assert_allclose(np.stack(block._embedding).mean(axis=0), 0, atol=1e-6)

        # The POS stub limits this check to matrix wiring; a real spaCy model is
        # required by the full experiment and is checked by the live preflight.
        class PosStub:
            def get_many(self, texts):
                return ["NOUN VERB DET NOUN VERB" for _ in texts]

        install_combined_patch(revised_ml)
        for name in cfg["feature_sets"]:
            sample = centered if name == "centered_embedding" else df
            space = (revised_ml.FeatureSpace(name, cfg, PosStub()) if name == "combined"
                     else FeatureSpace(name, cfg, PosStub()))
            matrix = space.fit_transform(sample)
            self.assertEqual(matrix.shape[0], 80, name)
            self.assertEqual(space.transform(sample.iloc[:8]).shape[0], 8, name)

        test_cfg = dict(cfg)
        test_cfg["mlp"] = dict(cfg["mlp"], max_epochs=1)
        test_cfg["lr_C_grid"] = [cfg["lr_C_grid"][0]]
        for classifier in ("lr", "mlp1"):
            oof, tuning = evaluate_oof_fast(df, "behavioral", classifier, test_cfg,
                                            PosStub(), "smoke_8way", "T0")
            self.assertEqual(len(oof), 80)
            self.assertEqual(len(tuning), 5)
            self.assertEqual(set(oof.fold), set(range(5)))
            self.assertTrue(oof.row_key.is_unique)


if __name__ == "__main__":
    unittest.main(verbosity=2)
