#!/usr/bin/env python3
"""ollaclean - Ollama model hygiene CLI.

Track model staleness, check for upstream updates, analyze disk usage
with shared-blob awareness, and safely clean up unused models.
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

OLLAMA_HOST = "http://localhost:11434"
OLLAMA_MODELS_DIR = Path.home() / ".ollama" / "models"
REGISTRY_BASE = "https://registry.ollama.ai"

console = Console()


@dataclass
class ModelInfo:
    """Parsed model metadata from Ollama API."""

    name: str
    tag: str
    size: int
    modified_at: datetime
    digest: str
    family: str
    parameter_size: str
    quantization: str
    is_cloud: bool = False


def fetch_models() -> list[dict]:
    resp = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
    resp.raise_for_status()
    return resp.json().get("models", [])


def parse_datetime(s: str) -> datetime:
    """Parse Ollama's datetime strings, handling nanosecond precision."""
    # Truncate nanoseconds to microseconds for fromisoformat compatibility
    s = re.sub(r"(\.\d{6})\d+", r"\1", s)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def parse_model(m: dict) -> ModelInfo:
    name_full = m["name"]
    parts = name_full.split(":")
    name = parts[0]
    tag = parts[1] if len(parts) > 1 else "latest"
    is_cloud = m.get("remote_model") is not None or tag.endswith("-cloud")

    return ModelInfo(
        name=name,
        tag=tag,
        size=m.get("size", 0),
        modified_at=parse_datetime(m["modified_at"]),
        digest=m.get("digest", ""),
        family=m.get("details", {}).get("family", ""),
        parameter_size=m.get("details", {}).get("parameter_size", ""),
        quantization=m.get("details", {}).get("quantization_level", ""),
        is_cloud=is_cloud,
    )


def read_manifest(name: str, tag: str) -> dict | None:
    path = OLLAMA_MODELS_DIR / "manifests" / "registry.ollama.ai" / "library" / name / tag
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def analyze_blobs() -> dict:
    blobs_dir = OLLAMA_MODELS_DIR / "blobs"
    if not blobs_dir.exists():
        return {"total_size": 0, "blob_count": 0, "blobs": {}}

    blobs = {}
    total = 0
    for f in blobs_dir.iterdir():
        if f.is_file():
            size = f.stat().st_size
            blobs[f.name] = size
            total += size
    return {"total_size": total, "blob_count": len(blobs), "blobs": blobs}


def build_blob_map(models: list[ModelInfo]) -> dict[str, list[str]]:
    """Map blob digests to list of models that reference them."""
    blob_to_models: dict[str, list[str]] = defaultdict(list)

    for m in models:
        manifest = read_manifest(m.name, m.tag)
        if not manifest:
            continue
        model_label = f"{m.name}:{m.tag}"
        config = manifest.get("config", {})
        if config.get("digest"):
            blob_to_models[config["digest"]].append(model_label)
        for layer in manifest.get("layers") or []:
            if layer.get("digest"):
                blob_to_models[layer["digest"]].append(model_label)

    return dict(blob_to_models)


def check_upstream(name: str, tag: str) -> dict:
    """Compare local manifest against the Ollama registry."""
    try:
        url = f"{REGISTRY_BASE}/v2/library/{name}/manifests/{tag}"
        headers = {"Accept": "application/vnd.docker.distribution.manifest.v2+json"}
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code == 404:
            return {"has_update": False, "error": "not found in registry"}
        resp.raise_for_status()

        upstream = resp.json()
        local_manifest = read_manifest(name, tag)
        if not local_manifest:
            return {"has_update": False, "error": "no local manifest"}

        def model_digest(manifest: dict) -> str | None:
            for layer in manifest.get("layers") or []:
                if layer.get("mediaType") == "application/vnd.ollama.image.model":
                    return layer["digest"]
            return None

        local_d = model_digest(local_manifest)
        upstream_d = model_digest(upstream)

        if local_d and upstream_d:
            return {
                "has_update": local_d != upstream_d,
                "local_digest": local_d[:19],
                "upstream_digest": upstream_d[:19],
            }
        return {"has_update": False, "error": "could not compare digests"}

    except requests.RequestException as e:
        return {"has_update": False, "error": str(e)}


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / 1024**2:.1f} MB"
    else:
        return f"{size_bytes / 1024**3:.1f} GB"


def days_ago(dt: datetime) -> int:
    now = datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return (now - dt).days


# ---------------------------------------------------------------------------
# Build functions — compute data, return dicts
# ---------------------------------------------------------------------------


def build_status_data(models: list[ModelInfo]) -> dict:
    blob_map = build_blob_map(models)

    model_data = []
    for m in models:
        manifest = read_manifest(m.name, m.tag)
        unique_size = 0
        shared_size = 0
        blob_count = 0

        if manifest:
            all_digests = []
            config = manifest.get("config", {})
            if config.get("digest"):
                all_digests.append((config["digest"], config.get("size", 0)))
            for layer in manifest.get("layers") or []:
                if layer.get("digest"):
                    all_digests.append((layer["digest"], layer.get("size", 0)))

            blob_count = len(all_digests)
            for digest, size in all_digests:
                if len(blob_map.get(digest, [])) > 1:
                    shared_size += size
                else:
                    unique_size += size

        model_data.append({
            "name": f"{m.name}:{m.tag}",
            "size": m.size,
            "size_human": format_size(m.size),
            "age_days": days_ago(m.modified_at),
            "modified_at": m.modified_at.isoformat(),
            "family": m.family,
            "params": m.parameter_size,
            "quant": m.quantization,
            "is_cloud": m.is_cloud,
            "unique_size": unique_size,
            "shared_size": shared_size,
            "unique_size_human": format_size(unique_size),
            "shared_size_human": format_size(shared_size),
            "blob_count": blob_count,
        })

    blob_analysis = analyze_blobs()
    return {
        "models": model_data,
        "total_disk": blob_analysis["total_size"],
        "total_disk_human": format_size(blob_analysis["total_size"]),
        "total_blobs": blob_analysis["blob_count"],
        "model_count": len(models),
    }


def build_stale_data(models: list[ModelInfo], days: int) -> dict:
    stale, fresh = [], []
    for m in models:
        age = days_ago(m.modified_at)
        entry = {
            "name": f"{m.name}:{m.tag}",
            "size": m.size,
            "size_human": format_size(m.size),
            "age_days": age,
            "is_cloud": m.is_cloud,
            "family": m.family,
        }
        (stale if age >= days else fresh).append(entry)

    reclaimable = sum(s["size"] for s in stale if not s["is_cloud"])
    return {
        "threshold_days": days,
        "stale": sorted(stale, key=lambda x: x["age_days"], reverse=True),
        "fresh": fresh,
        "stale_count": len(stale),
        "reclaimable": reclaimable,
        "reclaimable_human": format_size(reclaimable),
    }


def build_updates_data(models: list[ModelInfo]) -> dict:
    results = []
    for m in models:
        if m.is_cloud:
            results.append({
                "name": f"{m.name}:{m.tag}",
                "status": "cloud",
                "detail": "remote model, skipped",
            })
            continue

        check = check_upstream(m.name, m.tag)
        if check.get("has_update"):
            status = "update_available"
        elif check.get("error"):
            status = "error"
        else:
            status = "up_to_date"

        results.append({
            "name": f"{m.name}:{m.tag}",
            "status": status,
            "detail": check.get("error", ""),
            "local_digest": check.get("local_digest", ""),
            "upstream_digest": check.get("upstream_digest", ""),
        })

    return {
        "models": results,
        "updates_available": sum(1 for r in results if r["status"] == "update_available"),
    }


def build_disk_data(models: list[ModelInfo]) -> dict:
    blob_analysis = analyze_blobs()
    blob_map = build_blob_map(models)

    shared_blobs = {k: v for k, v in blob_map.items() if len(v) > 1}

    # Find orphan blobs (on disk but unreferenced by any manifest)
    all_referenced = set(blob_map.keys())
    orphan_blobs = []
    blobs_dir = OLLAMA_MODELS_DIR / "blobs"
    if blobs_dir.exists():
        for f in blobs_dir.iterdir():
            if f.is_file():
                blob_digest = f.name.replace("-", ":", 1)
                if blob_digest not in all_referenced:
                    orphan_blobs.append({
                        "digest": blob_digest[:24],
                        "full_digest": blob_digest,
                        "size": f.stat().st_size,
                        "size_human": format_size(f.stat().st_size),
                    })

    shared_size = sum(
        blob_analysis["blobs"].get(k.replace(":", "-", 1), 0)
        for k in shared_blobs
    )
    orphan_size = sum(o["size"] for o in orphan_blobs)

    model_disk = []
    for m in models:
        manifest = read_manifest(m.name, m.tag)
        if not manifest:
            continue
        total = 0
        reclaimable = 0
        shared_layers = 0
        for layer in manifest.get("layers") or []:
            d = layer.get("digest", "")
            s = layer.get("size", 0)
            total += s
            refs = blob_map.get(d, [])
            if len(refs) <= 1:
                reclaimable += s
            else:
                shared_layers += 1

        model_disk.append({
            "name": f"{m.name}:{m.tag}",
            "total_size": total,
            "total_human": format_size(total),
            "reclaimable": reclaimable,
            "reclaimable_human": format_size(reclaimable),
            "shared_layers": shared_layers,
        })

    return {
        "total_disk": blob_analysis["total_size"],
        "total_disk_human": format_size(blob_analysis["total_size"]),
        "total_blobs": blob_analysis["blob_count"],
        "shared_blobs": len(shared_blobs),
        "shared_size": shared_size,
        "shared_size_human": format_size(shared_size),
        "orphan_blobs": orphan_blobs,
        "orphan_count": len(orphan_blobs),
        "orphan_size": orphan_size,
        "orphan_size_human": format_size(orphan_size),
        "models": model_disk,
    }


# ---------------------------------------------------------------------------
# Show functions — render tables or JSON
# ---------------------------------------------------------------------------


def show_status(models: list[ModelInfo], *, json_mode: bool = False):
    data = build_status_data(models)

    if json_mode:
        print(json.dumps(data, indent=2))
        return

    table = Table(
        title="Ollama Model Status",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
    )
    table.add_column("Model", style="bold")
    table.add_column("Size", justify="right")
    table.add_column("Age", justify="right")
    table.add_column("Family")
    table.add_column("Params", justify="right")
    table.add_column("Quant")
    table.add_column("Unique", justify="right", style="green")
    table.add_column("Shared", justify="right", style="yellow")
    table.add_column("Type")

    for m in data["models"]:
        age_str = f"{m['age_days']}d"
        if m["age_days"] > 180:
            age_str = f"[red]{age_str}[/red]"
        elif m["age_days"] > 90:
            age_str = f"[yellow]{age_str}[/yellow]"

        type_str = "[dim]cloud[/dim]" if m["is_cloud"] else "local"

        table.add_row(
            m["name"],
            m["size_human"],
            age_str,
            m["family"] or "\u2014",
            m["params"] or "\u2014",
            m["quant"] or "\u2014",
            m["unique_size_human"],
            m["shared_size_human"],
            type_str,
        )

    console.print()
    console.print(table)
    console.print(Panel(
        f"[bold]{data['model_count']}[/bold] models \u00b7 "
        f"[bold]{data['total_disk_human']}[/bold] total disk \u00b7 "
        f"[bold]{data['total_blobs']}[/bold] blobs",
        title="Summary",
        border_style="dim",
    ))


def show_stale(models: list[ModelInfo], days: int, *, json_mode: bool = False):
    data = build_stale_data(models, days)

    if json_mode:
        print(json.dumps(data, indent=2))
        return

    if not data["stale"]:
        console.print(f"\n[green]No models older than {days} days.[/green]\n")
        return

    table = Table(
        title=f"Stale Models (>{days} days)",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
    )
    table.add_column("Model", style="bold")
    table.add_column("Size", justify="right")
    table.add_column("Age", justify="right")
    table.add_column("Type")

    for m in data["stale"]:
        type_str = "[dim]cloud[/dim]" if m["is_cloud"] else "local"
        table.add_row(
            m["name"],
            m["size_human"],
            f"[red]{m['age_days']}d[/red]",
            type_str,
        )

    console.print()
    console.print(table)

    if data["reclaimable"] > 0:
        console.print(Panel(
            f"[bold]{data['stale_count']}[/bold] stale models \u00b7 "
            f"[bold green]{data['reclaimable_human']}[/bold green] reclaimable\n"
            f"Run [bold]ollaclean clean --days {days}[/bold] to remove",
            title="Cleanup Potential",
            border_style="yellow",
        ))


def show_updates(models: list[ModelInfo], *, json_mode: bool = False):
    console.print("\n[dim]Checking registry for updates...[/dim]\n")
    data = build_updates_data(models)

    if json_mode:
        print(json.dumps(data, indent=2))
        return

    table = Table(
        title="Update Check",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
    )
    table.add_column("Model", style="bold")
    table.add_column("Status")
    table.add_column("Detail")

    for m in data["models"]:
        if m["status"] == "update_available":
            status = "[bold yellow]UPDATE AVAILABLE[/bold yellow]"
            detail = f"local:{m['local_digest']}\u2026 \u2192 upstream:{m['upstream_digest']}\u2026"
        elif m["status"] == "up_to_date":
            status = "[green]up to date[/green]"
            detail = ""
        elif m["status"] == "cloud":
            status = "[dim]cloud[/dim]"
            detail = m["detail"]
        else:
            status = "[red]error[/red]"
            detail = m["detail"]

        table.add_row(m["name"], status, detail)

    console.print(table)

    if data["updates_available"] > 0:
        console.print(Panel(
            f"[bold yellow]{data['updates_available']}[/bold yellow] update(s) available\n"
            f"Run [bold]ollama pull MODEL[/bold] to update",
            title="Updates",
            border_style="yellow",
        ))
    else:
        console.print("\n[green]All local models up to date.[/green]\n")


def show_disk(models: list[ModelInfo], *, json_mode: bool = False):
    data = build_disk_data(models)

    if json_mode:
        print(json.dumps(data, indent=2))
        return

    table = Table(
        title="Disk Usage by Model",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
    )
    table.add_column("Model", style="bold")
    table.add_column("Total", justify="right")
    table.add_column("Reclaimable", justify="right", style="green")
    table.add_column("Shared Layers", justify="right")

    for m in data["models"]:
        table.add_row(
            m["name"],
            m["total_human"],
            m["reclaimable_human"],
            str(m["shared_layers"]),
        )

    console.print()
    console.print(table)

    if data["orphan_blobs"]:
        orphan_table = Table(
            title="Orphan Blobs (unreferenced)",
            show_header=True,
            header_style="bold red",
            border_style="dim",
        )
        orphan_table.add_column("Digest")
        orphan_table.add_column("Size", justify="right")

        for o in data["orphan_blobs"]:
            orphan_table.add_row(o["digest"] + "\u2026", o["size_human"])

        console.print()
        console.print(orphan_table)

    summary_parts = [
        f"[bold]{data['total_disk_human']}[/bold] total \u00b7 "
        f"[bold]{data['total_blobs']}[/bold] blobs \u00b7 "
        f"[yellow]{data['shared_blobs']}[/yellow] shared",
    ]
    if data["orphan_count"] > 0:
        summary_parts.append(
            f"\n[red]{data['orphan_count']}[/red] orphan blobs "
            f"([bold]{data['orphan_size_human']}[/bold] reclaimable)"
        )
    else:
        summary_parts.append("\n[green]No orphan blobs[/green]")

    console.print(Panel(
        "".join(summary_parts),
        title="Disk Summary",
        border_style="dim",
    ))


def show_clean(
    models: list[ModelInfo],
    days: int,
    *,
    dry_run: bool = True,
    json_mode: bool = False,
):
    stale_data = build_stale_data(models, days)
    disk_data = build_disk_data(models)

    actions = []

    for m in stale_data["stale"]:
        if m["is_cloud"]:
            continue
        actions.append({
            "action": "remove_model",
            "target": m["name"],
            "reason": f"not updated in {m['age_days']} days",
            "saves": m["size"],
            "saves_human": m["size_human"],
        })

    for o in disk_data["orphan_blobs"]:
        actions.append({
            "action": "remove_orphan",
            "target": o["full_digest"],
            "target_short": o["digest"],
            "reason": "unreferenced blob",
            "saves": o["size"],
            "saves_human": o["size_human"],
        })

    total_savings = sum(a["saves"] for a in actions)

    result = {
        "dry_run": dry_run,
        "actions": actions,
        "total_savings": total_savings,
        "total_savings_human": format_size(total_savings),
    }

    if json_mode:
        print(json.dumps(result, indent=2))
        return

    if not actions:
        console.print(
            f"\n[green]Nothing to clean "
            f"(no models older than {days} days, no orphan blobs).[/green]\n"
        )
        return

    label = "DRY RUN" if dry_run else "EXECUTING"
    table = Table(
        title=f"Cleanup Plan ({label})",
        show_header=True,
        header_style="bold cyan",
        border_style="dim",
    )
    table.add_column("Action", style="bold")
    table.add_column("Target")
    table.add_column("Reason")
    table.add_column("Saves", justify="right", style="green")

    for a in actions:
        if a["action"] == "remove_model":
            action_str = "[red]remove model[/red]"
            target = a["target"]
        else:
            action_str = "[yellow]remove orphan[/yellow]"
            target = a.get("target_short", a["target"][:24]) + "\u2026"
        table.add_row(action_str, target, a["reason"], a["saves_human"])

    console.print()
    console.print(table)
    console.print(Panel(
        f"[bold]{len(actions)}[/bold] actions \u00b7 "
        f"[bold green]{format_size(total_savings)}[/bold green] savings",
        title="Total",
        border_style="dim",
    ))

    if dry_run:
        console.print(
            "\n[yellow]Dry run \u2014 no changes made. "
            "Add --no-dry-run to execute.[/yellow]\n"
        )
        return

    # Execute cleanup
    removed = 0
    for a in actions:
        if a["action"] == "remove_model":
            try:
                resp = requests.delete(
                    f"{OLLAMA_HOST}/api/delete",
                    json={"name": a["target"]},
                    timeout=30,
                )
                if resp.status_code == 200:
                    console.print(f"  [green]\u2713[/green] Removed {a['target']}")
                    removed += 1
                else:
                    console.print(
                        f"  [red]\u2717[/red] Failed {a['target']}: "
                        f"HTTP {resp.status_code}"
                    )
            except requests.RequestException as e:
                console.print(f"  [red]\u2717[/red] Failed {a['target']}: {e}")

        elif a["action"] == "remove_orphan":
            blob_file = a["target"].replace(":", "-", 1)
            blob_path = OLLAMA_MODELS_DIR / "blobs" / blob_file
            try:
                if blob_path.exists():
                    blob_path.unlink()
                    console.print(
                        f"  [green]\u2713[/green] Removed orphan "
                        f"{a.get('target_short', a['target'][:24])}\u2026"
                    )
                    removed += 1
            except OSError as e:
                console.print(f"  [red]\u2717[/red] Failed orphan removal: {e}")

    console.print(
        f"\n[green]Done. {removed}/{len(actions)} actions completed.[/green]\n"
    )


def main():
    parser = argparse.ArgumentParser(
        prog="ollaclean",
        description="Ollama model hygiene \u2014 track staleness, check updates, reclaim disk.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
examples:
  ollaclean status              Show all models with size, age, shared blobs
  ollaclean stale               Show models not updated in 90+ days
  ollaclean stale --days 30     Show models older than 30 days
  ollaclean updates             Check which models have upstream updates
  ollaclean disk                Analyze blob storage, show shared/orphan blobs
  ollaclean clean               Dry-run cleanup plan
  ollaclean clean --no-dry-run  Execute cleanup (removes stale + orphans)
  ollaclean status --json       JSON output for piping""",
    )

    parser.add_argument(
        "command",
        choices=["status", "stale", "updates", "disk", "clean"],
        help="status | stale | updates | disk | clean",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=90,
        help="staleness threshold in days (default: 90)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_mode",
        help="output JSON instead of rich tables",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Ollama host (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--no-dry-run",
        action="store_true",
        help="execute cleanup for real (clean command only)",
    )

    args = parser.parse_args()

    global OLLAMA_HOST
    if args.host:
        OLLAMA_HOST = args.host

    try:
        requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
    except requests.RequestException:
        console.print(f"[red]Cannot connect to Ollama at {OLLAMA_HOST}[/red]")
        sys.exit(1)

    raw = fetch_models()
    models = [parse_model(m) for m in raw]

    if args.command == "status":
        show_status(models, json_mode=args.json_mode)
    elif args.command == "stale":
        show_stale(models, args.days, json_mode=args.json_mode)
    elif args.command == "updates":
        show_updates(models, json_mode=args.json_mode)
    elif args.command == "disk":
        show_disk(models, json_mode=args.json_mode)
    elif args.command == "clean":
        show_clean(
            models,
            args.days,
            dry_run=not args.no_dry_run,
            json_mode=args.json_mode,
        )


if __name__ == "__main__":
    main()
