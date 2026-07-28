# Local LLM Config

Fill `co_evolution/configs/local_llm_config.json` with your local API key.
Do not send the key in chat.

## DeepSeek

Edit:

```json
{
  "provider": "deepseek",
  "deepseek": {
    "api_key": "sk-...",
    "model": "the exact model id from your provider",
    "base_url": "https://api.deepseek.com",
    "timeout": 120
  }
}
```

If your DeepSeek key comes from another platform, keep `provider` as
`deepseek` but replace `model` and `base_url` with the values from that
platform.

Run:

```bash
python3 scripts/run_gaia_train.py --levels 1 --limit 1 --real-llm
```

The runner reads `local_llm_config.json` by default. No terminal `export`
is needed.

## Generic OpenAI-Compatible Provider

Use this when a platform gives you an OpenAI-compatible endpoint:

```json
{
  "provider": "openai_compatible",
  "openai_compatible": {
    "api_key": "sk-...",
    "model": "model-id",
    "base_url": "https://provider.example.com/v1",
    "timeout": 120
  }
}
```
