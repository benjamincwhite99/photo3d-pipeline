---
name: handoff-session
description: Produce or refresh an exact durable handoff for this multi-repository 3D worker workspace. Use before switching devices or agents, ending a session, resuming later, or when current Markdown must match implementation and artifact truth.
---

# Handoff Session

1. Identify the owning repository and run `git status -sb` plus a scoped diff summary.
2. Collect verified commands, tests, environment details, run IDs, artifact paths, metrics, hashes, failures, and incomplete work.
3. Audit existing handoff claims against current source, reports, manifests, and artifacts.
4. Update the stable `NEXT-SESSION.md` or the owning repository's designated handoff. Do not create a competing current-status file.
5. Use `docs/agent-system/HANDOFF-TEMPLATE.md` when the existing document has no stronger format.
6. Update `docs/INDEX.md` when authored Markdown is added, moved, retired, or changes status.
7. State one exact next action and measurable completion gate. Separate current truth from plans and historical results.
8. Re-run relevant link or documentation checks and report the final repository status.

Never claim completion from file count or a passing silhouette score alone. Do not publish or stage unrelated files unless the user explicitly requests it.
