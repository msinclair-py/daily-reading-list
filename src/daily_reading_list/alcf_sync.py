"""Query ALCF Inference Service `/models` endpoints and sync runtime `data/models.json`."""

from __future__ import annotations

import json
import os
import re
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import httpx

from daily_reading_list.auth import (
    AlcfAuthenticationError,
    AlcfGlobusAuthConfig,
    AlcfTokenResolver,
    resolve_alcf_globus_token,
)
from daily_reading_list.config import (
    ModelProfile,
    ModelsConfig,
    load_models_config,
    resolve_models_config_path,
)


@dataclass(frozen=True)
class AlcfClusterEndpoint:
    """An ALCF Inference Service cluster's OpenAI-compatible base URL and display metadata."""

    slug: str
    display_name: str
    base_url: str


DEFAULT_ALCF_CLUSTERS: Final[tuple[AlcfClusterEndpoint, ...]] = (
    AlcfClusterEndpoint(
        slug="tara",
        display_name="ALCF Tara",
        base_url="https://inference-api.alcf.anl.gov/resource_server/tara/api/v1",
    ),
    AlcfClusterEndpoint(
        slug="minerva",
        display_name="ALCF Minerva",
        base_url="https://inference-api.alcf.anl.gov/resource_server/minerva/api/v1",
    ),
    AlcfClusterEndpoint(
        slug="metis",
        display_name="ALCF Metis",
        base_url="https://inference-api.alcf.anl.gov/resource_server/metis/api/v1",
    ),
    AlcfClusterEndpoint(
        slug="sophia",
        display_name="ALCF Sophia",
        base_url="https://inference-api.alcf.anl.gov/resource_server/sophia/vllm/v1",
    ),
)

_NON_CHAT_MODEL_MARKERS: Final[tuple[str, ...]] = (
    "embed",
    "rerank",
    "whisper",
    "bge-",
    "e5-",
    "tts",
    "moderation",
)

_SLUG_CLEAN_RE: Final = re.compile(r"[^a-z0-9.]+")
_CLUSTER_FROM_URL_RE: Final = re.compile(r"/resource_server/([a-z0-9_-]+)/", re.IGNORECASE)


class AlcfModelSyncError(RuntimeError):
    """Raised when syncing ALCF inference models cannot produce a valid catalog."""


@dataclass(frozen=True)
class AlcfModelSyncResult:
    """Outcome of querying ALCF endpoints and merging `data/models.json`."""

    output_path: Path
    dry_run: bool
    added: tuple[str, ...]
    removed: tuple[str, ...]
    kept: int
    clusters_succeeded: tuple[str, ...]
    warnings: tuple[str, ...]

    def format_summary(self) -> str:
        mode = "Dry-run preview (no file written)" if self.dry_run else f"Updated {self.output_path}"
        lines = [
            f"ALCF model sync complete — {mode}.",
            f"Clusters queried: {', '.join(self.clusters_succeeded) or 'none'}",
            f"Models: +{len(self.added)} added, -{len(self.removed)} removed, {self.kept} kept.",
        ]
        if self.added:
            lines.append("Added: " + ", ".join(self.added))
        if self.removed:
            lines.append("Removed: " + ", ".join(self.removed))
        for warning in self.warnings:
            lines.append(f"Warning: {warning}")
        return "\n".join(lines)


def _normalize_base_url(url: str) -> str:
    return url.strip().rstrip("/")


def _is_chat_candidate_model(model_id: str) -> bool:
    lowered = model_id.strip().lower()
    if not lowered:
        return False
    return not any(marker in lowered for marker in _NON_CHAT_MODEL_MARKERS)


def _slugify_model_id(model_id: str) -> str:
    tail = model_id.rsplit("/", maxsplit=1)[-1].lower()
    slug = _SLUG_CLEAN_RE.sub("-", tail).strip("-")
    return slug or "model"


def _humanize_model_label(model_id: str, cluster_display_name: str) -> str:
    tail = model_id.rsplit("/", maxsplit=1)[-1]
    pretty = re.sub(r"[-_]+", " ", tail).strip()
    return f"{pretty} ({cluster_display_name})"


def _collect_target_clusters(base_config: ModelsConfig) -> list[AlcfClusterEndpoint]:
    by_url: dict[str, AlcfClusterEndpoint] = {
        _normalize_base_url(c.base_url): c for c in DEFAULT_ALCF_CLUSTERS
    }
    ordered: list[AlcfClusterEndpoint] = list(DEFAULT_ALCF_CLUSTERS)
    for prof in base_config.profiles.values():
        if not isinstance(prof.auth, AlcfGlobusAuthConfig) or not prof.base_url:
            continue
        norm_url = _normalize_base_url(prof.base_url)
        if norm_url in by_url:
            continue
        match = _CLUSTER_FROM_URL_RE.search(norm_url)
        slug = match.group(1).lower() if match else f"cluster-{len(ordered) + 1}"
        endpoint = AlcfClusterEndpoint(
            slug=slug,
            display_name=f"ALCF {slug.capitalize()}",
            base_url=norm_url,
        )
        by_url[norm_url] = endpoint
        ordered.append(endpoint)
    return ordered


def _parse_models_payload(payload: Any) -> list[str]:
    if not isinstance(payload, dict):
        msg = "Expected JSON object from /models endpoint."
        raise TypeError(msg)
    raw_items = payload.get("data")
    if raw_items is None:
        raw_items = payload.get("models")
    if not isinstance(raw_items, list):
        msg = "Expected 'data' list in /models JSON payload."
        raise TypeError(msg)
    discovered: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        model_id = (
            str(item.get("id", "")).strip()
            if isinstance(item, dict)
            else (str(item).strip() if isinstance(item, str) else "")
        )
        if model_id and model_id not in seen and _is_chat_candidate_model(model_id):
            seen.add(model_id)
            discovered.append(model_id)
    return discovered


def _fetch_cluster_models(
    *,
    client: httpx.Client,
    cluster: AlcfClusterEndpoint,
    bearer_token: str,
    service: str,
) -> list[str]:
    url = f"{_normalize_base_url(cluster.base_url)}/models"
    response = client.get(
        url,
        headers={"Authorization": f"Bearer {bearer_token}"},
    )
    if response.status_code in (401, 403):
        msg = (
            f"ALCF endpoint {cluster.display_name} ({url}) rejected credentials with HTTP "
            f"{response.status_code}. Run `alcf-tokens login {service}` to re-authenticate."
        )
        raise AlcfAuthenticationError(msg, service=service, session_expired=True)
    response.raise_for_status()
    return _parse_models_payload(response.json())


def _write_models_config_atomic(output_path: Path, config: ModelsConfig) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(
        config.model_dump(mode="json", exclude_none=True),
        indent=2,
        ensure_ascii=False,
    ) + "\n"
    # Preserve explicit null fields for top-level stage overrides so schema matches models.json
    doc = json.loads(serialized)
    doc.setdefault("triage_profile", None)
    doc.setdefault("summarizer_profile", None)
    ordered_doc = {
        "active_profile": doc["active_profile"],
        "triage_profile": doc["triage_profile"],
        "summarizer_profile": doc["summarizer_profile"],
        "profiles": doc["profiles"],
    }
    final_text = json.dumps(ordered_doc, indent=2, ensure_ascii=False) + "\n"
    tmp_path = output_path.parent / f".models.json.tmp.{os.getpid()}.{secrets.token_hex(6)}"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(final_text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def sync_alcf_models(
    *,
    workspace_dir: Path,
    client: httpx.Client,
    env: Mapping[str, str],
    alcf_token_resolver: AlcfTokenResolver | None = None,
    dry_run: bool = False,
) -> AlcfModelSyncResult:
    """Query ALCF cluster `/models` endpoints and atomically update `data/models.json`."""
    source_path = resolve_models_config_path(workspace_dir)
    base_config = load_models_config(source_path)
    output_path = workspace_dir / "data" / "models.json"

    service = "inference"
    for prof in base_config.profiles.values():
        if isinstance(prof.auth, AlcfGlobusAuthConfig):
            service = prof.auth.service
            break

    bearer_token = (
        alcf_token_resolver(service)
        if alcf_token_resolver is not None
        else resolve_alcf_globus_token(service, env=env)
    )
    if not bearer_token.strip():
        msg = f"Empty ALCF bearer token for service '{service}'."
        raise AlcfAuthenticationError(msg, service=service, session_expired=True)

    clusters = _collect_target_clusters(base_config)
    discovered_by_url: dict[str, list[str]] = {}
    clusters_succeeded: list[str] = []
    warnings: list[str] = []

    for cluster in clusters:
        norm_url = _normalize_base_url(cluster.base_url)
        try:
            models = _fetch_cluster_models(
                client=client,
                cluster=cluster,
                bearer_token=bearer_token,
                service=service,
            )
        except AlcfAuthenticationError:
            raise
        except (httpx.HTTPError, ValueError, TypeError, json.JSONDecodeError) as exc:
            warnings.append(
                f"{cluster.display_name} ({norm_url}/models) failed ({exc}); "
                "kept existing profiles for this cluster."
            )
            continue
        discovered_by_url[norm_url] = models
        clusters_succeeded.append(cluster.slug)

    if not clusters_succeeded:
        msg = "All ALCF inference endpoints failed during model sync: " + "; ".join(warnings)
        raise AlcfModelSyncError(msg)

    # Index existing ALCF profiles by normalized (base_url, model) and by base_url
    existing_alcf_by_pair: dict[tuple[str, str], tuple[str, ModelProfile]] = {}
    existing_alcf_by_url: dict[str, list[tuple[str, ModelProfile]]] = {}
    non_alcf_profiles: list[tuple[str, ModelProfile]] = []

    for name, prof in base_config.profiles.items():
        if isinstance(prof.auth, AlcfGlobusAuthConfig) and prof.base_url:
            norm_url = _normalize_base_url(prof.base_url)
            existing_alcf_by_pair.setdefault((norm_url, prof.model), (name, prof))
            existing_alcf_by_url.setdefault(norm_url, []).append((name, prof))
        else:
            non_alcf_profiles.append((name, prof))

    merged_profiles: dict[str, ModelProfile] = {}
    added_keys: list[str] = []
    kept_count = 0

    def _allocate_unique_key(base_key: str) -> str:
        candidate = base_key
        suffix = 2
        while candidate in merged_profiles or candidate in base_config.profiles:
            candidate = f"{base_key}-{suffix}"
            suffix += 1
        return candidate

    for cluster in clusters:
        norm_url = _normalize_base_url(cluster.base_url)
        if norm_url not in discovered_by_url:
            # Cluster failed transiently: keep all its existing profiles untouched
            for existing_name, existing_prof in existing_alcf_by_url.get(norm_url, ()):
                merged_profiles[existing_name] = existing_prof
                kept_count += 1
            continue

        for model_id in discovered_by_url[norm_url]:
            existing = existing_alcf_by_pair.get((norm_url, model_id))
            if existing is not None:
                existing_name, existing_prof = existing
                merged_profiles[existing_name] = existing_prof
                kept_count += 1
            else:
                new_key = _allocate_unique_key(f"alcf-{cluster.slug}-{_slugify_model_id(model_id)}")
                merged_profiles[new_key] = ModelProfile(
                    provider="openai_compatible",
                    model=model_id,
                    label=_humanize_model_label(model_id, cluster.display_name),
                    user_selectable=True,
                    base_url=norm_url,
                    structured_output_mode="prompted",
                    supports_tools=True,
                    auth=AlcfGlobusAuthConfig(service=service),
                )
                added_keys.append(new_key)

    for name, prof in non_alcf_profiles:
        merged_profiles[name] = prof
        kept_count += 1

    removed_keys = [name for name in base_config.profiles if name not in merged_profiles]

    # Ensure active_profile / triage_profile / summarizer_profile remain valid references
    active_profile = base_config.active_profile
    if active_profile not in merged_profiles:
        fallback_active = next(
            (
                name
                for name, prof in merged_profiles.items()
                if isinstance(prof.auth, AlcfGlobusAuthConfig)
            ),
            next(iter(merged_profiles)),
        )
        warnings.append(
            f"Previous active_profile '{active_profile}' is no longer available; "
            f"updated active_profile to '{fallback_active}'."
        )
        active_profile = fallback_active

    triage_profile = base_config.triage_profile
    if triage_profile is not None and triage_profile not in merged_profiles:
        warnings.append(
            f"Previous triage_profile '{triage_profile}' is no longer available; "
            "reset triage_profile to null."
        )
        triage_profile = None

    summarizer_profile = base_config.summarizer_profile
    if summarizer_profile is not None and summarizer_profile not in merged_profiles:
        warnings.append(
            f"Previous summarizer_profile '{summarizer_profile}' is no longer available; "
            "reset summarizer_profile to null."
        )
        summarizer_profile = None

    validated_config = ModelsConfig(
        active_profile=active_profile,
        triage_profile=triage_profile,
        summarizer_profile=summarizer_profile,
        profiles=merged_profiles,
    )

    if not dry_run:
        _write_models_config_atomic(output_path, validated_config)

    return AlcfModelSyncResult(
        output_path=output_path,
        dry_run=dry_run,
        added=tuple(added_keys),
        removed=tuple(removed_keys),
        kept=kept_count,
        clusters_succeeded=tuple(clusters_succeeded),
        warnings=tuple(warnings),
    )
