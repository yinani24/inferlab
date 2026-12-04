# Needle test: kernel approximations inside Qwen3-4B (Tesla T4)

~16384-token prompt (Python stdlib source) with one hidden sentence at the given depth, then a question about it. Greedy decode of 24 tokens with attention replaced by a simulation of each kernel's approximation on decode steps (prefill is exact). `found` = the answer appears in the output. `same` = generated tokens identical to dense before the first difference. `quest-N` = only the top N/16 pages of 16 tokens per KV head are read (v11). `v1` = pages ranked by the max of the 4 query heads' raw bounds; `+dense01` = layers 0-1 stay dense; `+sink/recent` = first page and last 4 pages always read; `+per-head` = pages ranked by each head's estimated softmax share; `v2` = all three.

| depth | variant | found | same as dense | output |
|---|---|---|---|---|
| 0.1 | dense | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "Remember it."\n\n# The note is ` |
| 0.1 | int8 | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "Remember it."\n\n# The note is ` |
| 0.1 | quest-1024 v1 | **no** | 2/24 | ` "v "400000077-41270\n# The\n\n\n` |
| 0.1 | quest-1024 +dense01 | yes | 9/24 | ` "violet-anchor-4127" but the note says "violet-anchor-41000` |
| 0.1 | quest-1024 +sink/recent | yes | 18/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." and the code is` |
| 0.1 | quest-1024 +per-head | **no** | 2/24 | ` "v "vv00077127\n\n# The note is above is122 is` |
| 0.1 | quest-1024 v2 | yes | 18/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." and the code is` |
| 0.1 | quest-2048 v2 | yes | 18/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." and the code is` |
| 0.1 | quest-4096 v2 | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "Remember it."\n\n# The note is ` |
| 0.1 | quest-2048 v2+int8 | yes | 18/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." and the code is` |
| 0.5 | dense | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "the secret passphrase is viol` |
| 0.5 | int8 | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "the secret passphrase is viol` |
| 0.5 | quest-1024 v1 | **no** | 3/24 | ` "violet-40.\n# the secret passphrase is violet-anchor-4122\n# the secre` |
| 0.5 | quest-1024 +dense01 | yes | 9/24 | ` "violet-anchor-4127" but the note says "violet-anchor-4127"` |
| 0.5 | quest-1024 +sink/recent | yes | 14/24 | ` "violet-anchor-4127".\n# The note says "Remember it" and the code is p` |
| 0.5 | quest-1024 +per-head | **no** | 2/24 | ` "v "vv0077\n# The note says that the secret passphrase is is1 is viole` |
| 0.5 | quest-1024 v2 | yes | 14/24 | ` "violet-anchor-4127".\n# The note says "Remember it" and the code is w` |
| 0.5 | quest-2048 v2 | yes | 14/24 | ` "violet-anchor-4127".\n# The note says "Remember it" and the code is p` |
| 0.5 | quest-4096 v2 | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "the secret passphrase is viol` |
| 0.5 | quest-2048 v2+int8 | yes | 14/24 | ` "violet-anchor-4127".\n# The note says "Remember it" and the code is p` |
| 0.9 | dense | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." So the answer i` |
| 0.9 | int8 | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." So the answer i` |
| 0.9 | quest-1024 v1 | **no** | 3/24 | ` "violet-41\n\n\n# The note says: "the secret passphrase is violet is vio` |
| 0.9 | quest-1024 +dense01 | yes | 9/24 | ` "violet-anchor-4127" (the part after "Remember it.")\n# But wait, the ` |
| 0.9 | quest-1024 +sink/recent | yes | 23/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." So the answer i` |
| 0.9 | quest-1024 +per-head | **no** | 2/24 | ` "v "vv violet-41234567899995929` |
| 0.9 | quest-1024 v2 | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." So the answer i` |
| 0.9 | quest-2048 v2 | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." So the answer i` |
| 0.9 | quest-4096 v2 | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." So the answer i` |
| 0.9 | quest-2048 v2+int8 | yes | 24/24 | ` "violet-anchor-4127".\n# The note says: "Remember it." So the answer i` |
