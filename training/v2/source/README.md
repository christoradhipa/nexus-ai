# V2 source data

Place one JSON object per line in `examples.jsonl`. Do not add model-generated answers or unverified facts.

Required fields:
- input: prompt or context
- output: verified target response
- kategori: id_general | en_general | programming | math | logic | science
- sumber: author/URL/license/permission description
- verifikasi: manual | otomatis

Every row must have a non-empty source and explicit verification status. For code/math, describe the execution or calculation verification in the source field. Keep private and sensitive data out.
