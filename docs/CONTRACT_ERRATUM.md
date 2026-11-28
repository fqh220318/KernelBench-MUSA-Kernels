# Contract erratum (frozen kb-musa-v3 contract)

`release/correctness_contract.json` is hash-bound by all 604 v3 records
(`contract_sha256`). Its descriptive field `gates.protocol` still contains the string
`kb-musa-v2` from the previous contract template; the machine-enforced values are
`protocol_version: kb-musa-v3`, the `kb-musa-v3` schemas and the runner protocol gate.
Editing the frozen contract would change its SHA-256 and invalidate every record
binding, so this erratum is published instead of rewriting the contract. A future
protocol cycle must fix the string and regenerate evidence.
