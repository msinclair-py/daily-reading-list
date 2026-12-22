"""Query ALCF Inference Service `/resource_server/list-endpoints` and sync `data/models.json`."""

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

ALCF_INFERENCE_ORIGIN: Final = "https://inference-api.alcf.anl.gov"
ALCF_LIST_ENDPOINTS_URL: Final = f"{ALCF_INFERENCE_ORIGIN}/resource_server/list-endpoints"

# Preferred display ordering for known ALCF clusters; any newly added clusters appear after these.
_PREFERRED_CLUSTER_ORDER: Final[tuple[str, ...]] = ("tara", "minerva", "metis", "sophia")

_NON_CHAT_MODEL_MARKERS: Final[tuple[str, ...]] = (
    "embed",
    "rerank",
    "whisper",
    "bge-",
    "e5-",
    "tts",
    "moderation",
    "amsc-d3/",
    "genslm",
    "contrastive",
    "dinov",
    "sam3",
)

_SLUG_CLEAN_RE: Final = re.compile(r"[^a-z0-9.]+")


class AlcfModelSyncError(RuntimeError):
    """Raised when syncing ALCF inference models cannot produce a valid catalog."""


@dataclass(frozen=True)
class _DiscoveredClusterFramework:
    cluster_slug: str
    display_name: str
    base_url: str
    models: tuple[str, ...]


@dataclass(frozen=True)
class AlcfModelSyncResult:
    """Outcome of querying ALCF `/resource_server/list-endpoints` and merging `data/models.json`."""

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
            f"Clusters discovered: {', '.join(self.clusters_succeeded) or 'none'}",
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


def _cluster_sort_key(cluster_slug: str) -> tuple[int, str]:
    lowered = cluster_slug.lower()
    try:
        return (_PREFERRED_CLUSTER_ORDER.index(lowered), lowered)
    except ValueError:
        return (len(_PREFERRED_CLUSTER_ORDER), lowered)


def _parse_list_endpoints_payload(payload: Any) -> list[_DiscoveredClusterFramework]:
    if not isinstance(payload, dict):
        msg = "Expected JSON object from ALCF /resource_server/list-endpoints."
        raise TypeError(msg)
    clusters_raw = payload.get("clusters")
    if not isinstance(clusters_raw, dict):
        msg = "Expected 'clusters' object in ALCF /resource_server/list-endpoints payload."
        raise TypeError(msg)

    discovered: list[_DiscoveredClusterFramework] = []
    for raw_slug in sorted(clusters_raw.keys(), key=lambda key: _cluster_sort_key(str(key))):
        cluster_entry = clusters_raw[raw_slug]
        if not isinstance(cluster_entry, dict):
            continue
        cluster_slug = str(raw_slug).strip().lower()
        if not cluster_slug:
            continue
        raw_cluster_base = str(cluster_entry.get("base_url", "")).strip().strip("/")
        if not raw_cluster_base:
            continue
        frameworks_raw = cluster_entry.get("frameworks")
        if not isinstance(frameworks_raw, dict):
            continue

        display_name = f"ALCF {cluster_slug.capitalize()}"
        for fw_name, fw_entry in frameworks_raw.items():
            if not isinstance(fw_entry, dict):
                continue
            endpoints = fw_entry.get("endpoints")
            if not isinstance(endpoints, list) or "/v1/chat/completions" not in endpoints:
                continue
            models_raw = fw_entry.get("models")
            if not isinstance(models_raw, list):
                continue

            fw_slug = str(fw_name).strip().strip("/")
            if not fw_slug:
                continue
            base_url = f"{ALCF_INFERENCE_ORIGIN}/{raw_cluster_base}/{fw_slug}/v1"

            chat_models: list[str] = []
            seen: set[str] = set()
            for item in models_raw:
                model_id = str(item).strip() if isinstance(item, str) else ""
                if model_id and model_id not in seen and _is_chat_candidate_model(model_id):
                    seen.add(model_id)
                    chat_models.append(model_id)

            discovered.append(
                _DiscoveredClusterFramework(
                    cluster_slug=cluster_slug,
                    display_name=display_name,
                    base_url=_normalize_base_url(base_url),
                    models=tuple(chat_models),
                )
            )
    return discovered


def _fetch_list_endpoints(
    *,
    client: httpx.Client,
    bearer_token: str,
    service: str,
) -> list[_DiscoveredClusterFramework]:
    response = client.get(
        ALCF_LIST_ENDPOINTS_URL,
        headers={"Authorization": f"Bearer {bearer_token}"},
    )
    if response.status_code in (401, 403):
        msg = (
            f"ALCF endpoint ({ALCF_LIST_ENDPOINTS_URL}) rejected credentials with HTTP "
            f"{response.status_code}. Run `alcf-tokens login {service}` to re-authenticate."
        )
        raise AlcfAuthenticationError(msg, service=service, session_expired=True)
    response.raise_for_status()
    return _parse_list_endpoints_payload(response.json())


def _write_models_config_atomic(output_path: Path, config: ModelsConfig) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = config.model_dump(mode="json", exclude_none=True)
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
    """Query ALCF `/resource_server/list-endpoints` and atomically update `data/models.json`."""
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

    try:
        discovered_clusters = _fetch_list_endpoints(
            client=client,
            bearer_token=bearer_token,
            service=service,
        )
    except AlcfAuthenticationError:
        raise
    except (httpx.HTTPError, ValueError, TypeError, json.JSONDecodeError) as exc:
        msg = f"Failed to query ALCF inference endpoints ({ALCF_LIST_ENDPOINTS_URL}): {exc}"
        raise AlcfModelSyncError(msg) from exc

    if not discovered_clusters:
        msg = f"ALCF endpoint catalog ({ALCF_LIST_ENDPOINTS_URL}) returned no chat-capable clusters."
        raise AlcfModelSyncError(msg)

    # Index existing ALCF profiles by normalized (base_url, model) so existing keys/labels stay stable
    existing_alcf_by_pair: dict[tuple[str, str], tuple[str, ModelProfile]] = {}
    non_alcf_profiles: list[tuple[str, ModelProfile]] = []

    for name, prof in base_config.profiles.items():
        if isinstance(prof.auth, AlcfGlobusAuthConfig) and prof.base_url:
            norm_url = _normalize_base_url(prof.base_url)
            existing_alcf_by_pair.setdefault((norm_url, prof.model), (name, prof))
        else:
            non_alcf_profiles.append((name, prof))

    merged_profiles: dict[str, ModelProfile] = {}
    added_keys: list[str] = []
    kept_count = 0
    warnings: list[str] = []
    clusters_succeeded: list[str] = []

    def _allocate_unique_key(base_key: str) -> str:
        candidate = base_key
        suffix = 2
        while candidate in merged_profiles or candidate in base_config.profiles:
            candidate = f"{base_key}-{suffix}"
            suffix += 1
        return candidate

    for cluster in discovered_clusters:
        if cluster.cluster_slug not in clusters_succeeded:
            clusters_succeeded.append(cluster.cluster_slug)
        for model_id in cluster.models:
            existing = existing_alcf_by_pair.get((cluster.base_url, model_id))
            if existing is not None:
                existing_name, existing_prof = existing
                merged_profiles[existing_name] = existing_prof
                kept_count += 1
            else:
                new_key = _allocate_unique_key(
                    f"alcf-{cluster.cluster_slug}-{_slugify_model_id(model_id)}"
                )
                merged_profiles[new_key] = ModelProfile(
                    provider="openai_compatible",
                    model=model_id,
                    label=_humanize_model_label(model_id, cluster.display_name),
                    user_selectable=True,
                    base_url=cluster.base_url,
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
