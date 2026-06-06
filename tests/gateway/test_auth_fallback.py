"""Test that AuthError triggers fallback provider resolution (#7230)."""

from unittest.mock import patch

import pytest


class TestResolveRuntimeAgentKwargsAuthFallback:
    """_resolve_runtime_agent_kwargs should try fallback on AuthError."""

    def test_auth_error_tries_fallback(self, tmp_path, monkeypatch):
        """When primary provider raises AuthError, fallback is attempted."""
        from hermes_cli.auth import AuthError

        # Create a config with fallback
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "model:\n  provider: openai-codex\n"
            "fallback_model:\n  provider: openrouter\n"
            "  model: meta-llama/llama-4-maverick\n"
        )

        monkeypatch.setattr("gateway.run._hermes_home", tmp_path)

        call_count = {"n": 0}

        def _mock_resolve(**kwargs):
            call_count["n"] += 1
            # First call = primary path (gateway reads model.provider from
            # config.yaml internally; we simulate the auth failure here).
            # Second call = fallback path with explicit_api_key + explicit_base_url
            # supplied by gateway from fallback_model config.
            if call_count["n"] == 1:
                raise AuthError("Codex token refresh failed with status 401")
            return {
                "api_key": "fallback-key",
                "base_url": "https://openrouter.ai/api/v1",
                "provider": "openrouter",
                "api_mode": "openai_chat",
                "command": None,
                "args": None,
                "credential_pool": None,
            }

        with patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            side_effect=_mock_resolve,
        ):
            from gateway.run import _resolve_runtime_agent_kwargs
            result = _resolve_runtime_agent_kwargs()

        assert result["provider"] == "openrouter"
        assert result["api_key"] == "fallback-key"
        # Should have been called at least twice (primary + fallback)
        assert call_count["n"] >= 2

    def test_auth_error_no_fallback_raises(self, tmp_path, monkeypatch):
        """When primary fails and no fallback configured, RuntimeError is raised."""
        from hermes_cli.auth import AuthError

        config_path = tmp_path / "config.yaml"
        config_path.write_text("model:\n  provider: openai-codex\n")

        monkeypatch.setattr("gateway.run._hermes_home", tmp_path)

        with patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            side_effect=AuthError("token expired"),
        ):
            from gateway.run import _resolve_runtime_agent_kwargs
            with pytest.raises(RuntimeError):
                _resolve_runtime_agent_kwargs()

    def test_legacy_fallback_is_appended_after_fallback_providers(self, tmp_path, monkeypatch):
        """When both keys exist, the legacy entry still participates in resolution."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "fallback_providers:\n"
            "  - provider: openrouter\n"
            "    model: anthropic/claude-sonnet-4.6\n"
            "fallback_model:\n"
            "  provider: nous\n"
            "  model: Hermes-4\n"
        )

        monkeypatch.setattr("gateway.run._hermes_home", tmp_path)

        calls = []

        def _mock_resolve(**kwargs):
            requested = kwargs.get("requested")
            calls.append(requested)
            if requested == "openrouter":
                raise RuntimeError("openrouter unavailable")
            return {
                "api_key": "nous-key",
                "base_url": "https://portal.nousresearch.com/v1",
                "provider": "nous",
                "api_mode": "chat_completions",
                "command": None,
                "args": None,
                "credential_pool": None,
            }

        with patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            side_effect=_mock_resolve,
        ):
            from gateway.run import _try_resolve_fallback_provider

            result = _try_resolve_fallback_provider()

        assert calls == ["openrouter", "nous"]
        assert result["provider"] == "nous"
        assert result["model"] == "Hermes-4"


class TestLocalOllamaFallbackAutoServe:
    """A local Ollama fallback entry should auto-start `ollama serve`."""

    @pytest.mark.parametrize(
        "entry,expected",
        [
            ({"provider": "ollama", "base_url": "http://127.0.0.1:11434/v1"}, True),
            ({"provider": "ollama", "base_url": "http://localhost:11434/v1"}, True),
            ({"provider": "ollama"}, True),  # bare entry implies local server
            ({"provider": "ollama", "base_url": "https://ollama.com"}, False),
            ({"provider": "openrouter", "base_url": "http://127.0.0.1:11434/v1"}, False),
            ({"provider": "anthropic", "model": "claude-opus-4-8"}, False),
        ],
    )
    def test_is_local_ollama_entry(self, entry, expected):
        from gateway.run import _is_local_ollama_entry

        assert _is_local_ollama_entry(entry) is expected

    def test_serve_started_when_server_down(self, monkeypatch):
        """When the local server doesn't respond, `ollama serve` is spawned."""
        import subprocess
        import urllib.request
        from gateway.run import _ensure_local_ollama_serve

        attempts = {"n": 0}

        def _probe(url, timeout=None):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise OSError("connection refused")  # initial health check
            from unittest.mock import MagicMock
            ctx = MagicMock()
            ctx.__enter__ = MagicMock(return_value=ctx)
            ctx.__exit__ = MagicMock(return_value=False)
            return ctx  # readiness poll after spawn succeeds

        spawned = []
        monkeypatch.setattr(urllib.request, "urlopen", _probe)
        monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/ollama")
        monkeypatch.setattr(
            subprocess, "Popen", lambda cmd, **kw: spawned.append(cmd) or None
        )

        _ensure_local_ollama_serve("http://127.0.0.1:11434/v1")

        assert spawned == [["/usr/local/bin/ollama", "serve"]]

    def test_no_spawn_when_server_already_up(self, monkeypatch):
        """A responsive server means no subprocess is launched."""
        import subprocess
        import urllib.request
        from unittest.mock import MagicMock
        from gateway.run import _ensure_local_ollama_serve

        ctx = MagicMock()
        ctx.__enter__ = MagicMock(return_value=ctx)
        ctx.__exit__ = MagicMock(return_value=False)
        monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=None: ctx)

        spawned = []
        monkeypatch.setattr(
            subprocess, "Popen", lambda cmd, **kw: spawned.append(cmd) or None
        )

        _ensure_local_ollama_serve("http://127.0.0.1:11434/v1")

        assert spawned == []

    def test_missing_binary_is_nonfatal(self, monkeypatch):
        """No `ollama` on PATH logs a warning instead of raising."""
        import urllib.request
        from gateway.run import _ensure_local_ollama_serve

        def _refuse(url, timeout=None):
            raise OSError("connection refused")

        monkeypatch.setattr(urllib.request, "urlopen", _refuse)
        monkeypatch.setattr("shutil.which", lambda name: None)

        _ensure_local_ollama_serve("http://127.0.0.1:11434/v1")  # must not raise

    def test_fallback_resolution_triggers_ollama_autostart(self, tmp_path, monkeypatch):
        """_try_resolve_fallback_provider health-checks local Ollama entries."""
        config_path = tmp_path / "config.yaml"
        config_path.write_text(
            "fallback_providers:\n"
            "  - provider: ollama\n"
            "    model: gemma4\n"
            "    base_url: http://127.0.0.1:11434/v1\n"
        )
        monkeypatch.setattr("gateway.run._hermes_home", tmp_path)

        ensured = []
        monkeypatch.setattr(
            "gateway.run._ensure_local_ollama_serve", lambda url: ensured.append(url)
        )

        def _mock_resolve(**kwargs):
            return {
                "api_key": "no-key-required",
                "base_url": "http://127.0.0.1:11434/v1",
                "provider": "custom",
                "api_mode": "chat_completions",
                "command": None,
                "args": None,
                "credential_pool": None,
            }

        with patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            side_effect=_mock_resolve,
        ):
            from gateway.run import _try_resolve_fallback_provider

            result = _try_resolve_fallback_provider()

        assert ensured == ["http://127.0.0.1:11434/v1"]
        assert result["model"] == "gemma4"
        assert result["base_url"] == "http://127.0.0.1:11434/v1"
