# GodParticle-bot

A forecasting-tools TemplateBot subclass with local Ollama forecasting and critique,
validated binary/MC/numeric/discrete output, spend guards, and submission recovery.

## Safe development

```powershell
.\.venv\Scripts\python.exe bot.py --profile local --mode test --max-questions 1
```

Test mode is always non-publishing and disables all AskNews research, regardless
of configured credentials. It selects only bot-testing-area questions. Programmatic
dry runs accept bot-testing-area or already-closed/resolved questions; fresh server
metadata is checked before inference. CLI tournament dry runs are rejected before
model setup, authentication, or question retrieval. Do not inspect saved open
competition forecasts for development or tune prompts on open competition questions.

## Autonomous tournament execution

The CLI defaults to dry-run. Future explicitly authorized live execution uses
`--mode tournament --publish`. This task has not launched live execution.
Open MiniBench and Fall project 33121 are fetched only on that explicit live path.
`--force-reforecast` is forbidden for live tournament execution and cannot bypass
server idempotency. It is available for repeat experiments in bot-testing-area.

The bot reads fresh `my_forecasts` before inference and immediately before writing.
An existing forecast causes a skip even with an empty local ledger. Per-question
file locks serialize runners using the same workspace. Forecast POSTs have no
automatic retry: ambiguous timeouts must be reconciled against server state on a
later run. Metaculus does not provide a transaction spanning our GET and POST;
run only one account-wide publisher across machines/workspaces.

Every reasoning comment is explicitly private (`is_private=True`). The original
reasoning, ensemble display, and all unresolved critic findings are saved to
`reports/submission_outbox/<question_id>.json` before submission. If a forecast
exists without a private comment, the repair path posts only that original comment,
without inference, AskNews, or another forecast. It verifies the outbox's probability
vector matches the server forecast. Missing or mismatched originals remain pending;
the bot never invents a rationale for an older submission. Comment read-back is
verified. Group comments must match their specific subquestion.

## Critic and ensemble

Three primary-model samples start from different perspectives (reference class,
scenarios, and counterevidence). The local `gemma4:12b` critic sees each forecast
and its reasoning in one structured audit. A revise verdict triggers one batch
of revisions. Each forecaster receives its original sample and the findings.
The report retains unverified findings and any revision errors. Failed revisions
retain the original valid sample. Strict quarantine requires a pass verdict.

Binary and multiple-choice forecasts take the median in log-odds space. Binary
outputs are clamped to [0.01, 0.99]. Each MC option is pooled and calibrated
independently, then the vector is normalized with a 0.001 floor. Numeric and
discrete CDFs use pointwise medians. Each of the N intervals must carry between
0.01/N and 40/N probability. A closed endpoint is exactly 0 or 1 and each open
tail must carry at least 0.001 probability.

### Offline calibration

The default Platt intercept and slope are 0 and 1. To estimate coefficients,
supply local JSONL with one pre-resolution ensemble per resolved question.
Use the uncalibrated log-odds median as `prediction`; for multiple choice,
supply one median per option before final normalization. Example binary record:

```json
{"question_id":1,"type":"binary","status":"resolved","forecasted_at":"2025-01-01T00:00:00Z","resolved_at":"2025-02-01T00:00:00Z","prediction":0.4,"outcome":1}
```

Run `python fit_calibration.py resolved.jsonl --kind binary`. For
`--kind multiple_choice`, use that type in every row and the winning option
name as the outcome. The fitter rejects mixed or unresolved inputs and forecasts
dated at or after resolution. It uses ridge regularization toward identity and
prints coefficients. Evaluate them on separate resolved questions before setting
`CALIBRATION_INTERCEPT` and `CALIBRATION_SLOPE` for binary forecasts, or
`MC_CALIBRATION_INTERCEPT` and `MC_CALIBRATION_SLOPE` for multiple choice.

## Credentials and budgets

The existing `.env` is loaded without modification. Never commit or print secrets.
Supported credentials: `METACULUS_TOKEN`, `ASKNEWS_API_KEY` (preferred), or both
`ASKNEWS_CLIENT_ID` and `ASKNEWS_SECRET`; optional `OPENROUTER_API_KEY`.

The local profile uses Ollama GPT-OSS 20B; the critic uses gemma4:12b with `think=false` and `reasoning_effort="none"` on local requests.
Tournament profile uses configurable `TOURNAMENT_MODEL` (default
`openrouter/openai/gpt-5:online`). Before that profile runs, its key must report a
finite `limit_remaining` above `--openrouter-budget-floor` (default $5). This floor
is a preflight check, not a maximum-spend cap.

`--max-asknews-credits` defaults to 10. The guard reserves costs before a request,
prefers 1-credit recent-news queries, supports 5-credit archive reservations, and
logs API-reported usage. Unknown/failed usage remains conservatively reserved.
Test mode has a zero-credit cap and makes no AskNews call. The framework's LLM
cost estimate does not include the custom HTTP transport; provider billing is
still authoritative.

## Artifacts and validation

`reports/forecast_history.json` atomically records observations under a file lock.
Only verified live submissions count as submitted. Unique run files preserve
forecasts, critic audits, spend journals, skipped/repair status, and HTTP write
attempt counts. Historical artifacts are preserved without manual review of open
competition forecasts.

```powershell
.\.venv\Scripts\python.exe -m unittest -q
.\.venv\Scripts\python.exe -m pip check
```

Official framework: https://github.com/Metaculus/forecasting-tools
