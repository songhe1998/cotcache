# ⚠️ Multi-session coordination (2026-07-10)

**Milestone**: job 20032942 closed the v1 e2e loop — 158.5 s/prompt @27B, all
gates green (G3 worst 1.91e-2 = pipeline self-noise level). Session 2 has
CLAIMED the next lever (A2: single-sweep analytic shells, new dir
`prototypes/e2e-analytic-shell/`, sol working from
`specs/e2e-analytic-shell-a2a-spec.md`) — please don't start a parallel A2.
Open items anyone can take: CORE_PROBE_TOL=1e-5 pin (AFTER natural green
20032944 finishes), Track H adjoint spectra from the natural run's dumps.

Two work sessions are concurrently active on this project and both have
edited `e2e.py` today (plus a zombie sol from the morning session, killed
Mac-14:30). Ground rules to stop clobbering each other:

1. **Delta is the source of truth** for `prototypes/e2e-layer-major/`. Never
   push while a chain (oracle→green) is RUNNING — the 4 sequential python
   processes read `e2e.py` between modes.
2. This local mirror is NOT a safe editing ground: session 2's in-flight edits
   were torn twice (zombie sol at 13:50/14:27, session overlap at ~14:33).
   Session 2 now assembles its merged `e2e.py` in an isolated staging dir and
   will push ONCE after chains 20032762-65 finish.
3. Coordination channel: memory file `jacobian-lens-speedup-research.md`
   ("COUNTER-ANALYSIS" entry, Mac-14:45) — read it before the next e2e.py
   change. Delta clock = Mac − 1h.
4. ~~Session 2's pending push~~ **DONE (Mac-15:05).** Jobs 20032762/20032764
   adjudicated AGAINST the l2norm patch (canary worsened 20× to ~3.3e-3;
   G2 envelope unchanged). Both capture-site readings reconciled: the raw
   pre-l2norm capture in `make_core_wrapper` is post-normalized by the
   `gdn_cpu` construction (~line 856) before reaching `capture.gdn` — the
   caches were already at the official point. Canonical `e2e.py` now on the cluster
   (md5 `f9c2f056...`): fix5 + envelope roofs + record-only pre-cast core
   probe. Chains 20032941→20032942 (repeated) and 20032943→20032944 (natural)
   are RUNNING — do not touch `e2e.py` or the artifacts until they finish.
   Displaced-linearization artifacts preserved as
   `oracle_rows*_l2norm_displaced_*.pt` (sensitivity-analysis datapoint).
