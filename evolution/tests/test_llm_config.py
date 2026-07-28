from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from co_evolution.llm.client import DEFAULT_CONFIG_PATH, OpenAICompatibleClient, build_llm_client


class LLMClientConfigTests(unittest.TestCase):
    def test_default_config_path_is_anchored_to_the_project_package(self) -> None:
        package_root = Path(__file__).resolve().parents[1] / "co_evolution"
        expected = package_root / "configs" / "local_llm_config.json"

        self.assertEqual(DEFAULT_CONFIG_PATH, expected)
        self.assertTrue((package_root / "configs" / "local_llm_config.example.json").is_file())

    def test_configured_request_limits_are_applied_to_deepseek_client(self) -> None:
        config = {
            "provider": "deepseek",
            "deepseek": {
                "api_key": "test-key",
                "model": "deepseek-v4-pro",
                "base_url": "https://example.invalid",
                "timeout": 60,
                "max_retries": 1,
                "max_finalization_attempts": 1,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "llm_config.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            with patch.dict(
                os.environ,
                {
                    "LLM_CONFIG_PATH": str(path),
                    "DEEPSEEK_API_KEY": "",
                    "DEEPSEEK_MODEL": "",
                    "DEEPSEEK_BASE_URL": "",
                    "DEEPSEEK_TIMEOUT": "",
                    "DEEPSEEK_MAX_RETRIES": "",
                    "DEEPSEEK_MAX_FINALIZATION_ATTEMPTS": "",
                },
                clear=False,
            ):
                client = build_llm_client(provider="config")

        self.assertIsInstance(client, OpenAICompatibleClient)
        self.assertEqual(client.timeout, 60)
        self.assertEqual(client.max_retries, 1)
        self.assertEqual(client.max_finalization_attempts, 1)


if __name__ == "__main__":
    unittest.main()
