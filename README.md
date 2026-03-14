# ollaclean

Ollama model hygiene CLI. Track staleness, check for upstream updates, analyze disk usage with shared-blob awareness, and safely clean up unused models.

## Why

Ollama has no concept of model staleness, no `update-all`, and no garbage collection. Models pile up, blobs get shared invisibly, and there's no way to know which models are outdated without manually checking the registry. `ollaclean` fills that gap.

## Install

Requires Python 3.11+ with `requests` and `rich`:

```bash
pip install requests rich
```

## Usage

```bash
# See all models with size, age, blob sharing, and type (local vs cloud)
python3 ollaclean.py status

# Find models not updated in 90+ days (default threshold)
python3 ollaclean.py stale

# Custom staleness threshold
python3 ollaclean.py stale --days 30

# Check which local models have upstream updates in the Ollama registry
python3 ollaclean.py updates

# Analyze blob storage: per-model breakdown, shared layers, orphan blobs
python3 ollaclean.py disk

# Preview cleanup plan (dry run by default)
python3 ollaclean.py clean

# Execute cleanup: remove stale models + orphan blobs
python3 ollaclean.py clean --no-dry-run

# JSON output for piping
python3 ollaclean.py status --json
python3 ollaclean.py disk --json | jq '.orphan_blobs'

# Remote Ollama instance
python3 ollaclean.py status --host http://192.168.1.100:11434
```

## Commands

| Command   | Description |
|-----------|-------------|
| `status`  | All models with size, age, family, quant, unique/shared blob sizes, local vs cloud |
| `stale`   | Models older than `--days` threshold (default 90) with reclaimable disk estimate |
| `updates` | Compares local model layer digests against the Ollama registry |
| `disk`    | Per-model disk breakdown with shared-layer counting + orphan blob detection |
| `clean`   | Generates cleanup plan (stale models + orphans), dry-run by default |

## How it works

- **Staleness**: Uses `modified_at` from the Ollama API (reflects last pull date)
- **Updates**: Fetches the upstream manifest from `registry.ollama.ai` and compares the model layer digest against your local copy
- **Shared blobs**: Reads all local manifests in `~/.ollama/models/manifests/` and maps which blobs are referenced by multiple models — so you know the *actual* disk savings from removing a model
- **Orphan blobs**: Scans `~/.ollama/models/blobs/` for files not referenced by any manifest
- **Cloud models**: Detected via `remote_model` field or `-cloud` tag suffix, skipped for updates/cleanup

## JSON piping

Every command supports `--json` for machine-readable output:

```bash
# Find models with available updates
python3 ollaclean.py updates --json | jq '.models[] | select(.status == "update_available") | .name'

# Total reclaimable from stale models
python3 ollaclean.py stale --json | jq '.reclaimable_human'

# Orphan blob sizes
python3 ollaclean.py disk --json | jq '.orphan_blobs[] | "\(.digest) \(.size_human)"'
```
