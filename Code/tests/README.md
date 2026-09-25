# Fast unit tests

From the repository root:

```bash
python -m pip install -r Code/api_generation/requirements.txt -r Code/attribution/requirements.txt
python -m unittest discover -s Code/tests -p 'test_*.py' -v
```

The tests use small temporary data and mocked external services. They cover
API request policies, generation resume validation, embedding text handling,
T1 boundaries and cumulative views, prompt-level fold and validation splits,
embedding loading/centering, LoRA smoke warmup sizing and strength scaling,
training data filtering and export guards, and teacher-student resume behavior.
They make no paid requests and do not load model weights or require a GPU.

The separate `Code/smoke/test_offline.py` exercises several components
together. `Code/smoke/run_live.py --phase all` checks GPU training/generation
and one real API request on a configured server.
