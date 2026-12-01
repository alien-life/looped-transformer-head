"""OpenAI-compatible external inference providers (vLLM, SGLang, TGI, Ollama, etc.).

Supports live `/v1/models` discovery (including vLLM LoRA adapter `parent` metadata),
`/v1/chat/completions` generation, optional JSON persistence, and thread-safe runtime
configuration from the NovaMart SQL-in-Weights Arena UI.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

import requests

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def make_remote_checkpoint_id(provider_id: str, model_id: str) -> str:
    """Build a canonical checkpoint ID for a remote provider + model/LoRA pair."""
    return f"remote::{provider_id}::{model_id}"


def slugify_provider_id(text: str) -> str:
    slug = _SLUG_RE.sub("_", text.strip().lower()).strip("_-")
    return slug or "remote"


def normalize_base_url(raw_url: str) -> str:
    """Normalize an OpenAI-compatible base URL (auto-appends `/v1` when path is empty)."""
    url = str(raw_url or "").strip()
    if not url:
        raise ValueError("Base URL is required")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid base URL {url!r}: must start with http:// or https:// and include a host"
        )
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/completions", "/models"):
        if path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    if not path:
        path = "/v1"
    return urlunparse((parsed.scheme, parsed.netloc, path, "", "", ""))


def parse_manual_models(raw: Any) -> tuple[str, ...]:
    """Parse manual model / LoRA adapter IDs from a comma/newline string or sequence."""
    if raw is None:
        return ()
    items: list[str]
    if isinstance(raw, str):
        items = re.split(r"[\n,]+", raw)
    elif isinstance(raw, Sequence):
        items = [str(x) for x in raw]
    else:
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        clean = item.strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return tuple(out)


@dataclass(frozen=True)
class RemoteProviderConfig:
    id: str
    name: str
    base_url: str
    api_key: str = ""
    api_key_env: str = ""
    manual_models: tuple[str, ...] = ()
    timeout_sec: float = 120.0
    enabled: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)

    def resolved_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "")
        return ""

    def auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = self.resolved_api_key()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def to_storage_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "api_key_env": self.api_key_env,
            "manual_models": list(self.manual_models),
            "timeout_sec": self.timeout_sec,
            "enabled": self.enabled,
            "extra_body": dict(self.extra_body),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RemoteProviderConfig:
        name = str(data.get("name") or "").strip()
        raw_url = str(data.get("base_url") or "").strip()
        base_url = normalize_base_url(raw_url)
        if not name:
            name = urlparse(base_url).netloc
        pid = slugify_provider_id(str(data.get("id") or name))
        timeout_raw = data.get("timeout_sec", 120.0)
        try:
            timeout_sec = max(5.0, min(600.0, float(timeout_raw)))
        except (TypeError, ValueError):
            timeout_sec = 120.0
        extra = data.get("extra_body")
        extra_body = dict(extra) if isinstance(extra, dict) else {}
        return cls(
            id=pid,
            name=name,
            base_url=base_url,
            api_key=str(data.get("api_key") or "").strip(),
            api_key_env=str(data.get("api_key_env") or "").strip(),
            manual_models=parse_manual_models(data.get("manual_models")),
            timeout_sec=timeout_sec,
            enabled=bool(data.get("enabled", True)),
            extra_body=extra_body,
        )


@dataclass(frozen=True)
class RemoteModelEntry:
    provider_id: str
    provider_name: str
    model_id: str
    parent: str | None = None
    owned_by: str | None = None
    source: str = "discovered"  # "discovered" | "manual"

    @property
    def checkpoint_id(self) -> str:
        return make_remote_checkpoint_id(self.provider_id, self.model_id)

    @property
    def is_lora(self) -> bool:
        return bool(self.parent)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "provider_id": self.provider_id,
            "provider_name": self.provider_name,
            "model_id": self.model_id,
            "parent": self.parent,
            "owned_by": self.owned_by,
            "is_lora": self.is_lora,
            "source": self.source,
        }


@dataclass
class ProviderStatus:
    ok: bool = False
    checked: bool = False
    latency_ms: float | None = None
    error: str | None = None
    models: list[RemoteModelEntry] = field(default_factory=list)
    checked_at: float | None = None


def _format_request_error(exc: Exception, url: str) -> str:
    if isinstance(exc, requests.exceptions.Timeout):
        return f"Request timed out contacting {url}"
    if isinstance(exc, requests.exceptions.ConnectionError):
        return f"Could not connect to {url} (check EC2 server / security group / SSH tunnel)"
    return f"{type(exc).__name__}: {exc}"


def _extract_error_detail(resp: requests.Response) -> str:
    try:
        payload = resp.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            if isinstance(err, str) and err:
                return err
            if payload.get("detail"):
                return str(payload["detail"])
    except ValueError:
        pass
    txt = (resp.text or "").strip()
    return txt[:240] if txt else (resp.reason or "Unknown error")


def probe_provider_models(
    cfg: RemoteProviderConfig,
    *,
    timeout_sec: float = 8.0,
) -> ProviderStatus:
    """Query `GET <base_url>/models` and merge any manual models."""
    models_url = f"{cfg.base_url}/models"
    t0 = time.perf_counter()
    discovered: list[RemoteModelEntry] = []
    seen_ids: set[str] = set()
    ok = False
    err: str | None = None
    latency_ms: float | None = None

    try:
        resp = requests.get(
            models_url,
            headers=cfg.auth_headers(),
            timeout=max(1.0, float(timeout_sec)),
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code >= 400:
            err = f"HTTP {resp.status_code}: {_extract_error_detail(resp)}"
        else:
            payload = resp.json()
            raw_list = (
                payload.get("data")
                if isinstance(payload, dict)
                else (payload if isinstance(payload, list) else [])
            )
            if not isinstance(raw_list, list):
                raw_list = []
            for item in raw_list:
                if isinstance(item, str):
                    mid = item.strip()
                    parent = None
                    owned_by = None
                elif isinstance(item, dict):
                    mid = str(item.get("id") or "").strip()
                    raw_parent = item.get("parent")
                    parent = str(raw_parent).strip() if raw_parent else None
                    raw_owner = item.get("owned_by")
                    owned_by = str(raw_owner).strip() if raw_owner else None
                else:
                    continue
                if not mid or mid in seen_ids:
                    continue
                seen_ids.add(mid)
                discovered.append(
                    RemoteModelEntry(
                        provider_id=cfg.id,
                        provider_name=cfg.name,
                        model_id=mid,
                        parent=parent,
                        owned_by=owned_by,
                        source="discovered",
                    )
                )
            ok = True
    except Exception as exc:  # noqa: BLE001
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        err = _format_request_error(exc, models_url)

    for manual_id in cfg.manual_models:
        if manual_id not in seen_ids:
            seen_ids.add(manual_id)
            discovered.append(
                RemoteModelEntry(
                    provider_id=cfg.id,
                    provider_name=cfg.name,
                    model_id=manual_id,
                    parent=None,
                    owned_by=None,
                    source="manual",
                )
            )

    return ProviderStatus(
        ok=ok,
        checked=True,
        latency_ms=latency_ms,
        error=err,
        models=discovered,
        checked_at=time.time(),
    )


def _extract_message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text") or ""))
        text = "".join(parts)
    else:
        text = str(content or "")

    reasoning = (
        message.get("reasoning_content")
        or message.get("reasoning")
        or ""
    )
    if isinstance(reasoning, str) and reasoning.strip() and "<think>" not in text:
        return f"<think>\n{reasoning.strip()}\n</think>\n{text}".strip()
    return text


def chat_complete_remote(
    cfg: RemoteProviderConfig,
    model_id: str,
    *,
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = 384,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> tuple[str, int, float]:
    """Run `/chat/completions` against an OpenAI-compatible server."""
    url = f"{cfg.base_url}/chat/completions"
    greedy = temperature <= 1e-4
    payload: dict[str, Any] = dict(cfg.extra_body)
    payload.update(
        {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max(1, min(4096, int(max_new_tokens))),
            "temperature": 0.0 if greedy else float(temperature),
        }
    )
    if not greedy:
        payload["top_p"] = float(top_p)

    t0 = time.perf_counter()
    try:
        resp = requests.post(
            url,
            headers=cfg.auth_headers(),
            json=payload,
            timeout=cfg.timeout_sec,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(_format_request_error(exc, url)) from exc
    elapsed = max(1e-4, time.perf_counter() - t0)

    if resp.status_code >= 400:
        raise RuntimeError(
            f"Remote provider '{cfg.name}' returned HTTP {resp.status_code}: "
            f"{_extract_error_detail(resp)}"
        )

    try:
        data = resp.json()
    except ValueError as exc:
        raise RuntimeError(
            f"Remote provider '{cfg.name}' returned non-JSON response"
        ) from exc

    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(
            f"Remote provider '{cfg.name}' returned no completion choices"
        )

    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message")
    if isinstance(message, dict):
        raw_text = _extract_message_text(message)
    elif isinstance(first.get("text"), str):
        raw_text = first["text"]
    else:
        raw_text = ""

    usage = data.get("usage") if isinstance(data, dict) else None
    comp_tokens: int | None = None
    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
        try:
            comp_tokens = int(usage["completion_tokens"])
        except (TypeError, ValueError):
            comp_tokens = None
    if comp_tokens is None:
        comp_tokens = len(raw_text.split()) if raw_text.strip() else 0

    return raw_text, comp_tokens, elapsed


class ProviderRegistry:
    """Thread-safe registry of OpenAI-compatible remote providers with optional persistence."""

    def __init__(
        self,
        *,
        providers_file: str | Path | None = None,
        initial_providers: Sequence[RemoteProviderConfig] = (),
        probe_timeout_sec: float = 6.0,
    ) -> None:
        self._lock = threading.RLock()
        self.providers_file = Path(providers_file) if providers_file else None
        self.probe_timeout_sec = float(probe_timeout_sec)
        self._providers: dict[str, RemoteProviderConfig] = {}
        self._statuses: dict[str, ProviderStatus] = {}

        if self.providers_file and self.providers_file.exists():
            self._load_file()
        for cfg in initial_providers:
            self._providers[cfg.id] = cfg

    def _load_file(self) -> None:
        assert self.providers_file is not None
        try:
            raw = json.loads(self.providers_file.read_text())
        except (OSError, ValueError):
            return
        items = raw.get("providers") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return
        for entry in items:
            if not isinstance(entry, dict):
                continue
            try:
                cfg = RemoteProviderConfig.from_dict(entry)
            except ValueError:
                continue
            self._providers[cfg.id] = cfg

    def save(self) -> None:
        if self.providers_file is None:
            return
        with self._lock:
            payload = {
                "providers": [p.to_storage_dict() for p in self._providers.values()]
            }
            has_secret = any(bool(p.api_key) for p in self._providers.values())
        self.providers_file.parent.mkdir(parents=True, exist_ok=True)
        self.providers_file.write_text(json.dumps(payload, indent=2) + "\n")
        if has_secret:
            try:
                os.chmod(self.providers_file, 0o600)
            except OSError:
                pass

    def list_configs(self) -> list[RemoteProviderConfig]:
        with self._lock:
            return list(self._providers.values())

    def get(self, provider_id: str) -> RemoteProviderConfig | None:
        with self._lock:
            return self._providers.get(provider_id)

    def upsert(
        self,
        data: dict[str, Any],
        *,
        probe: bool = True,
        persist: bool = True,
    ) -> tuple[RemoteProviderConfig, ProviderStatus]:
        """Add or update a provider config. Preserves saved API key unless replaced or cleared."""
        with self._lock:
            existing_id = str(data.get("id") or "").strip()
            existing = self._providers.get(existing_id) if existing_id else None

            merged = dict(data)
            if existing is not None:
                merged["id"] = existing.id
                if bool(data.get("clear_api_key")):
                    merged["api_key"] = ""
                elif not str(data.get("api_key") or "").strip():
                    merged["api_key"] = existing.api_key
            cfg = RemoteProviderConfig.from_dict(merged)
            self._providers[cfg.id] = cfg

        if persist:
            self.save()

        if probe and cfg.enabled:
            status = self.probe_one(cfg.id)
        else:
            status = ProviderStatus(
                ok=False,
                checked=False,
                models=[
                    RemoteModelEntry(
                        provider_id=cfg.id,
                        provider_name=cfg.name,
                        model_id=m,
                        source="manual",
                    )
                    for m in cfg.manual_models
                ],
            )
            with self._lock:
                self._statuses[cfg.id] = status
        return cfg, status

    def delete(self, provider_id: str, *, persist: bool = True) -> bool:
        with self._lock:
            existed = provider_id in self._providers
            self._providers.pop(provider_id, None)
            self._statuses.pop(provider_id, None)
        if existed and persist:
            self.save()
        return existed

    def probe_one(
        self,
        provider_id: str,
        *,
        timeout_sec: float | None = None,
    ) -> ProviderStatus:
        cfg = self.get(provider_id)
        if cfg is None:
            raise KeyError(f"Unknown provider: {provider_id}")
        status = probe_provider_models(
            cfg,
            timeout_sec=self.probe_timeout_sec if timeout_sec is None else timeout_sec,
        )
        with self._lock:
            if provider_id in self._providers:
                self._statuses[provider_id] = status
        return status

    def probe_all(
        self,
        *,
        force: bool = True,
        timeout_sec: float | None = None,
    ) -> dict[str, ProviderStatus]:
        configs = self.list_configs()
        results: dict[str, ProviderStatus] = {}
        for cfg in configs:
            if not cfg.enabled:
                continue
            with self._lock:
                cached = self._statuses.get(cfg.id)
            if not force and cached is not None and cached.checked:
                results[cfg.id] = cached
                continue
            results[cfg.id] = self.probe_one(cfg.id, timeout_sec=timeout_sec)
        return results

    def test_config(
        self,
        data: dict[str, Any],
        *,
        timeout_sec: float = 8.0,
    ) -> dict[str, Any]:
        """Test an existing or unsaved provider config without mutating the registry."""
        merged = dict(data)
        existing_id = str(data.get("id") or "").strip()
        if existing_id:
            existing = self.get(existing_id)
            if (
                existing is not None
                and not bool(data.get("clear_api_key"))
                and not str(data.get("api_key") or "").strip()
            ):
                merged["api_key"] = existing.api_key
        cfg = RemoteProviderConfig.from_dict(merged)
        status = probe_provider_models(cfg, timeout_sec=timeout_sec)
        return {
            "ok": status.ok,
            "normalized_url": cfg.base_url,
            "latency_ms": status.latency_ms,
            "error": status.error,
            "models": [m.to_dict() for m in status.models],
        }

    def all_models(self, *, probe_if_unchecked: bool = False) -> list[RemoteModelEntry]:
        if probe_if_unchecked:
            self.probe_all(force=False)
        out: list[RemoteModelEntry] = []
        with self._lock:
            for cfg in self._providers.values():
                if not cfg.enabled:
                    continue
                status = self._statuses.get(cfg.id)
                if status is not None and status.models:
                    out.extend(status.models)
                else:
                    for mid in cfg.manual_models:
                        out.append(
                            RemoteModelEntry(
                                provider_id=cfg.id,
                                provider_name=cfg.name,
                                model_id=mid,
                                source="manual",
                            )
                        )
        return out

    def public_providers(self) -> list[dict[str, Any]]:
        """Return browser-safe provider metadata (never exposes raw API keys)."""
        with self._lock:
            items: list[dict[str, Any]] = []
            for cfg in self._providers.values():
                st = self._statuses.get(cfg.id) or ProviderStatus()
                if cfg.api_key:
                    key_source = "saved"
                elif cfg.api_key_env:
                    key_source = (
                        "env" if os.environ.get(cfg.api_key_env) else "env_missing"
                    )
                else:
                    key_source = "none"
                items.append(
                    {
                        "id": cfg.id,
                        "name": cfg.name,
                        "base_url": cfg.base_url,
                        "api_key_env": cfg.api_key_env,
                        "has_api_key": bool(cfg.resolved_api_key()),
                        "api_key_source": key_source,
                        "manual_models": list(cfg.manual_models),
                        "timeout_sec": cfg.timeout_sec,
                        "enabled": cfg.enabled,
                        "status": {
                            "ok": st.ok,
                            "checked": st.checked,
                            "latency_ms": st.latency_ms,
                            "error": st.error,
                            "model_count": len(st.models),
                            "models": [m.to_dict() for m in st.models],
                        },
                    }
                )
            return items

    def chat_complete(
        self,
        provider_id: str,
        model_id: str,
        *,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 384,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> tuple[str, int, float]:
        cfg = self.get(provider_id)
        if cfg is None:
            raise KeyError(f"Unknown remote provider: {provider_id}")
        if not cfg.enabled:
            raise RuntimeError(f"Remote provider '{cfg.name}' is disabled")
        return chat_complete_remote(
            cfg,
            model_id,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )
