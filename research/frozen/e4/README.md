# E4 audit inputs

The [archived E4 manifest](../e4-freeze-manifest.json) and these four read-only source snapshots come verbatim from
`fe12ef07070edb71643a82daebc29a83a3f1a8a9`. The other fourteen pins still
match their working files. The cloud migration deleted the manifest and
production diverged. `production.json` pins the four shipping versions at
`cd2233b563a7bbdd6f75231b043dacff78043fd1`. The E6–E9 provenance audit checks
both sets. An intact historical freeze does not qualify a new release for E5.
The sealed evaluator still verifies the live tree and will reject these changes.
