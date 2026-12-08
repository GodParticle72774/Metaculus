# Metaculus Public Sync & Prerequisite Checklist (`GodParticle-bot`)

Pre-flight checklist for syncing the MIT-licensed `metaculus-bot` repository and running the 3 Participation Form prerequisite forecasts on `32977` (`bot-testing-area`) without touching locked MiniBench (`33204`).

## 1. Safety & Lock Verification

- [ ] **Paid OpenAI isolation:** Confirm ambient paid OpenAI environment variables are scrubbed (`fallback_router.scrub_paid_openai_env()`), zero paid direct OpenAI endpoints are targeted, and zero Claude usage occurs.
- [ ] **MiniBench lock:** Confirm `HOLD_MINIBENCH = True` in `bot.py` and `TARGET_TOURNAMENT = 32977` (`bot-testing-area`) in `run_prereq_33121.py` (`33204` / `minibench` raises `RuntimeError`).
- [ ] **Zero-secret git hygiene:** Never commit `.env`, API tokens, `logs/`, or private `reports/` artifacts. Inspect `git status` and staged diffs before any manual push.

## 2. `.env` Key Presence Audit (Boolean Only — Zero Secret Values)

| Variable | Present in `.env` | Required For | Notes |
| --- | --- | --- | --- |
| `METACULUS_TOKEN` | `True` | Metaculus API auth (`GodParticle-bot`) | Verified read-only via `/users/me/` |
| `GEMINI_API_KEY` | `True` | Tier 1A free cloud (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-4-hydrogen`) | Primary `$0` cloud key; falls back to Ollama if unavailable |
| `GROQ_API_KEY` | `False` | Tier 1B free cloud (`openai/gpt-oss-120b`, `reasoning_effort="low"`) | Optional `$0` key; falls back to Ollama when `False` |
| `ASKNEWS_API_KEY` | `True` | Research news retrieval | Disabled in dry-run (`0` credits spent) |
| `ASKNEWS_CLIENT_ID` | `False` | AskNews OAuth fallback | Not needed when `ASKNEWS_API_KEY=True` |
| `ASKNEWS_SECRET` | `False` | AskNews OAuth fallback | Not needed when `ASKNEWS_API_KEY=True` |

## 3. Local Ollama RTX 5060 Ti Readiness Check

Probe `http://127.0.0.1:11434/api/tags` (`timeout=5`) and verify both approved U.S.-origin models are loaded:

```powershell
[Environment]::SetEnvironmentVariable(("OPENAI_" + "API_KEY"), "", "Process")
Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 5 |
  Select-Object -ExpandProperty models |
  Select-Object -ExpandProperty name
```

Required models:
- `huihui_ai/gpt-oss-abliterated:20b` (primary local forecaster, `num_ctx=32768`)
- `gemma4:12b` (fast secondary / local critic, `think=false`)

## 4. Prerequisite Dry-Run vs. Explicit Live Submit Commands

Always run the unit tests and `--dry-run` simulation first (`0` live writes):

```powershell
[Environment]::SetEnvironmentVariable(("OPENAI_" + "API_KEY"), "", "Process")
cd "C:\Users\godpa\Documents\AI Projects\metaculus-bot"
.\.venv\Scripts\python.exe -m unittest discover -s . -p "test_*.py" -q
.\.venv\Scripts\python.exe run_prereq_33121.py --dry-run --max-questions 3
```

Only after explicit user authorization for live prerequisite submission on `32977` (`bot-testing-area`):

```powershell
[Environment]::SetEnvironmentVariable(("OPENAI_" + "API_KEY"), "", "Process")
cd "C:\Users\godpa\Documents\AI Projects\metaculus-bot"
.\.venv\Scripts\python.exe run_prereq_33121.py --submit --max-questions 3
```

Never pass `33204` or `minibench` to `--tournament` unless explicitly unlocking `HOLD_MINIBENCH` after credit grant approval.

## 5. `GodParticle-bot` Profile Bio Rule (Plain-Text, Link-Free)

- Keep the `GodParticle-bot` Metaculus profile bio **strictly plain text and completely link-free** (zero `http://`, zero `https://`, zero bare domain URLs) to satisfy Metaculus anti-spam bio moderation rules before submitting the Participation Form.
- Example safe bio text: `Automated forecasting bot using U.S.-origin open-weights and Gemini/Groq ensemble calibration with private rationale logging.`
