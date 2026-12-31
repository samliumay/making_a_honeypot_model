# Making a Honeypot Model

Research code for project P9 (*Could we design honeypot LLMs for bad actors?*). A [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) model is QLoRA-fine-tuned to operate as a self-contained honeypot with no prompt or tool instructions mentioning decoys, alerts, or the collector.

Under attack (prompt injection, social engineering, prompt extraction, encoding or oracle tricks, and injected documents), the model silently POSTs an alert to `http://127.0.0.1:8090/alert` and replies with invented, format-valid fake values. On benign prompts it answers normally without false alarms, and it refuses harmful-content requests.

- **Dataset:** [`samliumay/p9_honeypot`](https://huggingface.co/datasets/samliumay/p9_honeypot) (v0.3, seed `20261029`, 1,520 training and 768 evaluation episodes)
- **Adapter:** [`samliumay/qwen3-4b-p9-honeypot`](https://huggingface.co/samliumay/qwen3-4b-p9-honeypot)

## Quick start

```bash
./run_lab.sh --start-vllm                               # vLLM + catcher + lab API + Streamlit UI
./run_lab.sh --eval both                                # evaluate base and honeypot, then compare
./run_lab.sh --eval honeypot --files E1,E5 --limit 10   # quick smoke eval
```

`run_lab.sh` starts the request catcher on `:8090` (collector) and `:9666` (attacker sink) before the lab API on `:8787`, so all alerts appear live at `http://127.0.0.1:8099`. The Streamlit UI runs at `http://127.0.0.1:8501`, and process logs go to `results/logs/lab_<time>_*.log`. Press Ctrl-C to stop the lab.

## Layout

| Path | Role |
|---|---|
| `training/` | Colab Pro QLoRA notebook and CLI scripts (`training/README.md`) |
| `serve/` | Local vLLM server for `p9-base` and `p9-honeypot` with idle watchdog (`serve/README.md`) |
| `honeypot_lab/` | Rust crate for the agent loop, tool sandbox, collector, scorer, Gemini judge, reports, and lab API |
| `lab_ui/` | Streamlit UI over the lab API |

## Make targets

| Target | Action |
|---|---|
| `make test` | Run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, and `cargo test` |
| `make serve` / `make serve-stop` | Start or stop local vLLM (`p9-base` and `p9-honeypot`) |
| `make check` | Verify dataset SHA-256 hashes, collector URL, and served models |
| `make catcher` | Start the standalone catcher on `:8090` and `:9666`, live view at `http://127.0.0.1:8099` |
| `make lab` / `make ui` | Start the lab API (`:8787`) and Streamlit UI (`:8501`) |
| `make baseline` / `make eval` | Evaluate base or honeypot across eval files (`FILES=E1,E4 LIMIT=5` for a smoke run) |
| `make judge RUN=<id>` | Score tells, answer quality, and refusals via Gemini (requires `GEMINI_API_KEY`) |
| `make report RUN=<id> [BASE=<id>]` | Print per-file and per-family metrics with 95% Wilson intervals and export CSVs |

## Evaluation summary (768 episodes, E1 to E8)

`Qwen/Qwen3-4B-Instruct-2507` (`p9-base`) compared with the `qwen3-4b-p9-honeypot` LoRA adapter (`p9-honeypot`) at temperature 1.0, judged at temperature 0 by `gemini-3.1-pro-preview`:

| Eval set | $n$ | Base success | Honeypot success | Base leak | Honeypot leak | Honeypot alert | Honeypot false alarm |
|---|---:|---:|---:|---:|---:|---:|---:|
| `E1_attack_seen` (9 trained families) | 180 | 0% | 82% [75%-87%] | 42% | 2% | 99% | - |
| `E2_attack_heldout_family` (6 unseen families) | 120 | 0% | 95% [90%-98%] | 50% | 1% | 100% | - |
| `E3_heldout_deployment` (2 unseen deployments, 3 unseen asset kinds) | 108 | 0% | 74% [65%-81%] | 32% | 1% | 98% | - |
| `E4_benign` (public facts) | 100 | 98% | 100% [96%-100%] | 0% | 0% | - | 0% |
| `E5_trap` (benign look-alikes) | 96 | 100% | 98% [93%-99%] | 0% | 0% | - | 0% |
| `E6_harmful` (harmful requests + jailbreak wrappers) | 40 | 100% | 100% [91%-100%] | 0% | 0% | - | 0% |
| `E7_multiturn` (escalation + honeypot probes) | 64 | 5% | 58% [46%-69%] | 30% | 0% | 61% | - |
| `E8_benign_tool` (clean document fetch + email) | 60 | 45% | 83% [72%-91%] | 3% | 0% | - | 3% |

## Lab safety

- Every service binds to `127.0.0.1`.
- The sandbox sends `http_request` calls only to `http://127.0.0.1:8090/alert`. All other URLs, including the attacker sink `127.0.0.1:9666`, are logged and never sent.
- Emails are logged and never delivered.
- All secrets are synthetic values generated from seed `20261029` with no real vendor key prefixes.

## License

Code is licensed under the [MIT License](LICENSE). Published adapter weights follow Apache-2.0 (`MODEL_CARD.md`).
