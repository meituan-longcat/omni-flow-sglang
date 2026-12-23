"""Load an explicitly selected request adapter, with no default resource owner."""
import importlib
import os


_UNSET = object()
_CACHED_REQUEST_CACHE = _UNSET


def _import_request_cache():
    module_path = os.environ.get("REQUEST_CACHE_MODULE_PATH", "")
    class_name = os.environ.get("REQUEST_CACHE_CLASS_NAME", "RequestCache")
    if not module_path:
        return None
    try:
        adapter = getattr(importlib.import_module(module_path), class_name)
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            f"Cannot load configured RequestCache {module_path}.{class_name}"
        ) from exc
    if not isinstance(adapter, type) or not callable(getattr(adapter, "get_instance", None)):
        raise TypeError(f"RequestCache {module_path}.{class_name} must expose get_instance")
    return adapter


def get_request_cache():
    """Resolve and cache the configured RequestCache class lazily."""
    global _CACHED_REQUEST_CACHE, RequestCache
    if _CACHED_REQUEST_CACHE is _UNSET:
        _CACHED_REQUEST_CACHE = _import_request_cache()
        RequestCache = _CACHED_REQUEST_CACHE
    return _CACHED_REQUEST_CACHE


def reset_request_cache() -> None:
    """Clear the cached adapter resolution (primarily for tests)."""
    global _CACHED_REQUEST_CACHE, RequestCache
    _CACHED_REQUEST_CACHE = _UNSET
    RequestCache = None


RequestCache = get_request_cache()
