# AGENTS.md; dsp-spectral

<!-- gen-agents-md v1 managed: begin (regenerate with scripts/gen-agents-md.py) -->
Generated 2026-12-09 from engineering-standards/estate.yml.

**What this is**: Spectral audio analysis and restoration; publishes dsp-spectral. Added 2026-10-06.

| Registry | |
|---|---|
| area | data |
| status | support |
| crates.io | `dsp-spectral` |
| site | https://dsp-spectral.wyattau.com/ |
| docs tier | k |

**Canon**: validation ladder and invariants live in engineering-standards/
AGENTS.md; fleet rules in ~/.config/opencode/instructions/; key pattern
in the estate-keys skill. Dogfood before writing: `gh search code --owner WyattAu`.
<!-- gen-agents-md v1 managed: end -->

<!-- hand-authored: preserved on regeneration -->
## Hard rules

- (repo-specific rules; what would break if an agent ignored them?)

## Known traps

- (lessons that cost real debugging time)
<!-- end hand-authored -->

## Where the truth lives

| Concern | File |
|---|---|
| Crate manifest | `Cargo.toml` |
| Implementation | `src/` |
| Examples | `examples/` |
| Tests (properties, integration) | `tests/` |
| Pattern adoption notes | `PATTERN_ADOPTION.md` |
| Supply-chain policy | `deny.toml` |
| History | `CHANGELOG.md` |
