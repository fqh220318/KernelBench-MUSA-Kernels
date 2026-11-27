# Evidence Release (private evidence, KB-02)

Correctness evidence is kept in the private evaluation repository
`fqh220318/MUSA_Operator_Compliance_Private_2026`:

- `evidence/kb_musa_v2/` — official seed0/seed1 candidate records (L1/L2/L3);
- `evidence/kb_musa_audit/` — seed1, shift, same-device parity and audit records;
- `evidence/KB_MUSA_INDEX.json` — SHA-256 index of every evidence file.

## 1. Generate the index

```bash
python3 tools/gen_evidence_index.py \
  --base /root/MUSA_Operator_Eval_Private/evidence \
  --roots kb_musa_v2 kb_musa_audit \
  --out /root/MUSA_Operator_Eval_Private/evidence/KB_MUSA_INDEX.json
```

## 2. Freeze the evidence release (private repo)

```bash
cd /root/MUSA_Operator_Eval_Private
git add evidence/kb_musa_v2 evidence/kb_musa_audit evidence/KB_MUSA_INDEX.json
git commit -m "evidence: freeze kb-musa v1 evidence set"
git tag -a kb-musa-v1-evidence -m "KB-MUSA v1 evidence set"
git push origin main
git push origin kb-musa-v1-evidence
```

## 3. Reviewer access

- The repository is private during review; reviewers are invited as read-only
  collaborators by the maintainers (no deploy keys are shared).
- Shareable, non-hidden artifacts are released publicly at camera-ready.
- Hidden assets and private baselines remain under controlled access; independent
  verification can be arranged by the maintainers on request.

## 4. Binding rules

- Evidence records bind candidate/problem/runner SHA-256, `device_instance_id`,
  `snapshot_id`, environment, seed and tolerance.
- `verification/matrix.json` selects records for the current candidate hashes only.
- Records produced by older runner versions are classified `legacy_unreproducible` and
  are not counted as current passes.
