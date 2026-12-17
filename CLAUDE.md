# Instructions for coding agents

Before any change, read `docs/PROJECT_CONTEXT.md` (full project context, results and rules) and, for the web app, `docs/WEB_APP_TASK.md`.

Key rules:
- Never edit `configs/config.yaml`, `data/`, `saved_models/` or `experiments/`: checksums and reported results depend on them.
- Inference and the web app must load saved weights only; no training code and no reading of `data/*.csv` in `app/`.
- Report numbers exactly as stored in `experiments/`; never invent or round results upward.
- The team is M. Awais (FA23-BCS-051) and M. Raffay (FA23-BCS-23). Do not mention any other member.
