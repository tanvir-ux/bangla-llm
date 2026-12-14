---
language:
  - bn
license: other
pretty_name: ${dataset_name}
---

# ${dataset_name}

Cleaned Bangla text produced by the bangla-llm corpus pipeline, package ${package_version}.

Upstream licences are not replaced by this card. The table is the licence each publisher states for that source. Share-alike and non-commercial terms still apply to those subsets when they are present.

## Sources and licences

${sources_table}

Dataset licence field on this card: `${dataset_license}`. Use `other` when the shard mixes sources with different terms, and keep the table.

## Processing

- Unicode NFC, not NFKC
- Anchored ZWJ/ZWNJ kept; stray joiners and other zero-width characters removed
- Digit mode: `${digit_mode}`
- Bengali-script letter ratio as the language heuristic
- Quality filters (length, URLs, digits, punctuation, repetition, unique words)
- Exact SHA-256 dedup, then MinHash near-dedup (character ${ngram}-grams, ${num_perm} permutations, Jaccard threshold ${threshold})

## Statistics

| | |
| --- | ---: |
| input documents | ${input_docs} |
| output documents | ${output_docs} |
| dropped empty | ${dropped_empty} |
| dropped language | ${dropped_lang} |
| dropped quality | ${dropped_quality} |
| dropped exact duplicates | ${dropped_exact} |
| dropped near duplicates | ${dropped_near} |

Quality rejection counts: `${quality_reasons}`.

## Shards

UTF-8 JSONL, one document per line, with fields `id`, `text`, `source`, and `source_id`.

Config sha256: `${config_sha256}`.
