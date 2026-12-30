# Stable paid A research replay

Exact original PULSE receiver functions and GroupPacket class are extracted from hash-pinned source at runtime. The latter is an exact copy of historical actual_independent_entropy_supertile.py (SHA256 b92e62...), only its class is executed. It is not a new algorithm. The shared OEGHSC reader parses actual bytes, not source/catalog paths. Fresh isolated scratch destination with a Python audit open policy, not an OS sandbox. No source images or old candidate cache enter replay. Separate comparator may access a previously paid native output after freeze.

Required Python packages pinned by script: torch 2.14.1+cu130, numpy 2.5.5, zstandard 0.26.0, scipy 1.18.1. Original Microsoft GenCodec PULSE (MIT, Git cdb5a73508b6206676aca800fe7f5b3ffc24b218) must be present as open_source_refs/GenCodec; original decoder, blocks and activations are SHA pinned. The original VectorQuantize author code (Phil Wang MIT commit 6684c2229eea6efbd22c0a6a29d0cb46934e0df1) was used during training, not required by receiver; replay loads paid codebook embeddings directly by index.

Command from checkout:
python scripts/research/k2_scene_a_replay/replay_a.py --scene <actual-paid-scene> --scene-sha <sha256> --material 196 --output artifacts/tmp_probes/k2_scene_a_replay_20261230/isolated_196

Batch --all-except 196 --hash-only produces actual raw full-native hashes and page/wrap receipts, no output arrays. The complete paid receiver archive is extracted as a whole; grouped packet is a whole blob extraction at scene level, then bounded seeking by original GroupPacket. M0 CPU reference only, not product latency, Mip or BC.

guard_protocol.py <root> <historical-authorization.json> validates the original authorized immutable Git blob and rejects a tampered authorization SHA. It never checks mutable appended current document hash. Historical authorization and original results remain unchanged.

The exact paid historical reference for 5/87 is stored as a byte-preserving member of original_shared_normal_receiver_source.zip; the original source SHA is checked before selecting only the original reviewed functions/classes. The final actual 512-page cold replay matched all seven field hashes for both materials and repeat/wrap 0, receipt SHA 3d20afdff5642ded63ed9ec3aa19083a9c906417a6f800b956048cd2214a0e85. This is not an arbitrary Python execution endpoint.
