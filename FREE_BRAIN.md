# Test without paying DeepSeek (V3.5 box)

Set these on Railway (or your shell). Unset them to go back to DeepSeek — nothing else changes.

| Variable | Groq example | Meaning |
|---|---|---|
| `DEEPSEEK_CHAT_URL` | `https://api.groq.com/openai/v1/chat/completions` | provider's chat endpoint |
| `DEEPSEEK_API_KEY` | your Groq key | the key for that provider |
| `DEEPSEEK_MODEL_FAST` | `llama-3.3-70b-versatile` | model for the 3 agents + judge |
| `DEEPSEEK_MODEL_REASONER` | same model | only used by the classic V2.4 path |

Other OpenAI-compatible endpoints work the same way: OpenRouter `https://openrouter.ai/api/v1/chat/completions`
(use a `:free` model), Gemini `https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`,
a local Ollama `http://localhost:11434/v1/chat/completions`.

Notes
- Free-tier limits change and are small: check the provider's dashboard. A 30-min cycle on 3 assets is ~18 calls.
- A weaker model gives different decisions than DeepSeek, so use this to test plumbing/logic, not to judge win rate.
- The frozen V2 box (`/v2o`) is hard-wired to DeepSeek and ignores these (it is untouched on purpose).
- Zero-AI testing: BOT mode on the V2 dashboard costs $0; HYBRID uses 1 AI call per cycle.
