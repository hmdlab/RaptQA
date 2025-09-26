# Config Directory Layout

- `reference/`: Production-ready templates for RAPT3, CDga7, evaluation, and QUBO workflows. These mirror the configs described in the docs and are meant to be copied/adapted for new runs.
- `tests/`: Minimal configs used by automated smoke/unit tests (e.g. `toy_smoke.toml`). These keep fixtures scoped away from operator-facing templates.
- `templates/`: Comment-rich scaffolding such as `default_config.toml` that demonstrates every available option.

Each config documents the knobs that differ from defaults. For a catalog of every field and default value, start with `templates/default_config.toml` and the inline comments in the reference configs. CLI examples in the docs have been updated to point at the new paths (e.g. `config/reference/rapt3_main_200_heavy.toml`).
