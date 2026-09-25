# OpenRouter generation

Edit the `models` list in `config.json` to choose the exact OpenRouter model tags. That file also records the frozen temperature **1**, top-p **0.9**, maximum tokens **2048**, and the relative path of each D1–D4 canonical prompt CSV. `legacy_aliases.json` maps the source campaign's historical filename aliases; leave it as `{}` for a new campaign if there are none. `models.json` is retained as a source inventory.

```bash
python -m pip install -r Code/api_generation/requirements.txt
export OPENROUTER_API_KEY=...  # or enter the key at the hidden prompt
bash Code/api_generation/run.sh
```

The original resumable campaign code lives in `run_campaign.py`. It validates provider/model metadata, checks the reasoning-off policy, writes one response CSV per dataset/model under `Data/generation_outputs`, and writes raw response embedding NPZs under `Data/embeddings`. It does not commit or push generated files. Run it again to resume incomplete rows. The supplied canonical output CSVs, when present, are checked against the prompt IDs and texts before reuse. Keep `Data/campaign_meta` for the campaign audit.
