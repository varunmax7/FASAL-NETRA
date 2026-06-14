# Phase 0 — Repo + Contracts
**Owner**: A0 (Orchestrator) · **Status**: COMPLETE

## Goal
Establish the repository skeleton, all interface contracts, and the phase gate table so every downstream agent has a precise definition of what to build and how to hand it off.

## DoD artifact
- `CLAUDE.md` — orchestration rules, phase gates, hard rules
- `AGENTS.md` — agent crew manifest, per-agent role contracts
- `docs/phases/*.md` — per-phase build specs (this directory)
- `config/settings.py` — single source of truth for all constants
- Directory skeleton created

## What was built
1. Project directory layout established (see CLAUDE.md §1).
2. `config/settings.py` — all constants: band lists, crop classes, phenology stages, stress thresholds, FAO-56 soil/climate params, path configuration.
3. `fasal_netra/` package skeleton with all submodule stubs.
4. `requirements.txt` — full dependency manifest.
5. `CLAUDE.md` + `AGENTS.md` — contracts between agents.
6. Per-phase spec files in `docs/phases/`.

## Hard rules set in this phase
See `CLAUDE.md §4`. Key: spatial CV mandatory, CRF non-negotiable, physics first, no scope creep.

## Next phases unblocked
- Phase 1 (A1) and Phase 2 (A2) may now start in parallel.
