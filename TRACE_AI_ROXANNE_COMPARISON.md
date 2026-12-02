# TRACE-AI and ROXANNE: capability comparison

ROXANNE ("Real Time Network, Text, And Speaker Analytics For Combating Organized Crime", H2020
grant 833635, 2019-2022, coordinated by Idiap) is used here as a research and architecture
reference. **TRACE-AI is not ROXANNE, and nothing below claims TRACE-AI has a capability unless
the status says so.**

**Sources** (read 2026-11-28): https://roxanne-euproject.org/ and its `/project`, `/results`,
`/data` (ROXSD dataset), `/platform` and `/tracy` pages. The deliverables D5.3 (speech, NLP and
video technologies), D7.5 (visualisation and platform v2), D6.1 and D4.1 were downloaded, but
their text could not be extracted, so method details from them are **not verified**. Where the
table says "publication", only the title in the project's publication list was checked, not the
paper.

**ROXANNE context.** It was built for law-enforcement agencies working with lawfully
intercepted data under EU and INTERPOL legal frameworks. Its dataset (ROXSD) is simulated and
released only under a licence and data-processing agreement for security research in the EU.
TRACE-AI is a single-user, college-demonstration decision-support tool. Its standing decision D8
forbids facial recognition and automatic person identification. Identity-related ROXANNE
capabilities are therefore marked **BLOCKED** pending an explicit decision (questions Q1-Q4 in
`TRACE_AI_DEVELOPMENT_LEDGER.md`), not quietly left out.

Status: **COMPLETE** · **PARTIAL** · **NOT IMPLEMENTED** · **NOT APPLICABLE** · **BLOCKED**

| Capability | ROXANNE reference | TRACE-AI current status | Missing work | Proposed implementation | Verification |
|---|---|---|---|---|---|
| Voice activity detection | ROXSD lists VAD; publication "Speech Activity Detection Based on Multilingual Speech Recognition System" (Interspeech 2021) | PARTIAL: faster-whisper VAD filter inside transcription only | Speech regions are not stored or shown | Store VAD segments per recording; show on the audio timeline | Labelled speech/non-speech sample: frame-level precision/recall |
| Speaker diarization | `/project`: "a reliable diarization … will be developed"; publications on VBx-style systems; the system used is not stated | NOT IMPLEMENTED | Speaker turns | ONNX speaker-embedding model via installed onnxruntime + agglomerative clustering; anonymous labels SPK-1..n per recording | Diarization error rate on a labelled multi-speaker clip |
| Speaker identification | ROXSD: open-set speaker identification; publications "Open-Set Speaker Identification pipeline in live criminal investigations", "Graph2Speak" | BLOCKED (D8, Q2) | Decision on authorized reference samples | Only after a written decision; results shown as similarity with measured error rates, never as identity | EER/FAR/FRR on a consented test set |
| Voiceprints | Implied by speaker ID; the term is not used on the pages read | BLOCKED (D8, Q2) | As above | Embeddings kept per anonymous turn for clustering only, unless Q2 is approved | — |
| Language identification | ROXSD: "language recognition" | PARTIAL: Whisper language + probability per recording | Per-segment language; code-switching | Run Whisper language detection per VAD segment | Labelled multilingual sample: accuracy |
| Languageprints | Term not found on the pages read | NOT APPLICABLE until defined | — | Treat as per-segment language identification (above) | — |
| Accent analysis | `/project`: detection of "age, gender and accent"; publication "CommonAccent" | BLOCKED (Q3: sensitive attribute) | Decision | None proposed | — |
| ASR | `/project`: commercial speech-to-text engines deployed; ROXSD: multilingual speech recognition | IMPLEMENTED, NOT FULLY VERIFIED (2026-11-28): faster-whisper with English translation, word timestamps stored per segment, confidence = mean word probability, the model that actually ran is recorded (only *tiny* is installed) | Measured accuracy | Install a larger model after a benchmark | WER on a labelled sample |
| Vocabulary boosting / domain ASR | ROXSD: "word boosting"; publication on contextual biasing in GPU decoding | IMPLEMENTED, NOT FULLY VERIFIED (2026-11-28): per-case investigator vocabulary passed as faster-whisper `hotwords`; recorded in the audit log | Real-speech evaluation | — | Synthetic speech: 3/11 terms recognised without the list, 10/11 with it, 0/11 false insertions; no real recordings measured |
| Topic detection | ROXSD: multilingual topic detection (method not stated) | NOT IMPLEMENTED | Topics per transcript | Term clustering first; a model only after evaluation | Agreement with manual topic labels |
| Named entity recognition | ROXSD: multilingual entity recognition; `/project`: persons, locations, companies | PARTIAL (2026-11-28): rule-based mentions only (dates, times, money, phone numbers, reference codes, investigator vocabulary), each tied to its segment | Persons, locations, organisations without a word list | Small multilingual NER model on CPU after an evaluation (Q10) | Labelled sample: precision and recall per entity type |
| Relation extraction | ROXSD lists it (method not stated) | NOT IMPLEMENTED | — | After NER; relations proposed for review only | Labelled sample |
| Coreference | ROXSD lists it (method not stated) | NOT IMPLEMENTED | — | After NER; evaluate cost on CPU first | Labelled sample |
| Mention networks | Not verified as a term; ROXSD figure shows people named in conversations | PARTIAL (2026-11-28): per-case mention index and "recordings that mention the same thing" on the Audio page, as leads | Graph edges "recording mentions entity" in the Evidence Graph | Add mention nodes with review status once NER exists | Edge-level review by investigator |
| Authorship attribution | Publication "BertAA" (ICON 2020); link to the platform not stated | BLOCKED (D8, Q4) | Decision | None proposed | — |
| Face matching | ROXSD: face characterisation; face and scene matching in the Autocrime platform | BLOCKED (D8 forbids facial recognition, Q1) | — | None | — |
| Scene matching | ROXSD: scene characterisation and matching | NOT IMPLEMENTED | Image embeddings | Shared with the FIND embedding evaluation; similarity shown as a lead | Retrieval precision on labelled scene pairs |
| Geolocation | `/project`: geographical metadata mentioned; no method named | PARTIAL: EXIF GPS extracted in image and document forensics | Not on the graph or a map; no checks | Location nodes from verified metadata, labelled as self-reported | Compare with known-location test files |
| Community detection | ROXSD lists it | PARTIAL: `evidence_graph/analysis.evidence_communities` | Interpretation and limits in the UI | Document the algorithm; label communities as structure only | Unit tests on known graphs |
| Centrality | Not named on the pages read | PARTIAL: betweenness and degree (`key_evidence`) | Closeness; explanations | Add closeness; each metric says "position in the evidence network, not involvement" | Unit tests on known graphs |
| Social influence analysis | ROXSD lists it | NOT IMPLEMENTED | — | Only after speaker/entity networks exist; label as structural | — |
| Link prediction | ROXSD; publications on criminal-network link prediction | NOT IMPLEMENTED | — | NetworkX scores (Adamic-Adar, Jaccard) as review-only proposals, never stored as edges until approved | Hold-out edge recovery on synthetic graphs, labelled synthetic |
| Outlier detection | ROXSD lists it | NOT IMPLEMENTED | — | Degree/attribute outliers as leads | Synthetic graphs |
| Cross-network merging | ROXSD: cross-network analysis; publication "Entity Matching Across Small Networks Using Node Attributes" | NOT IMPLEMENTED | — | Merge proposals across FIND, PROTECT and INVESTIGATE graphs only within one investigation, reviewed one by one | Review log |
| Configurable workflows / batch | Not verified (platform and integration-toolkit titles only) | PARTIAL: separate background workers for forensics and FIND | Saved processing chains, batch jobs | Per-case saved processing configuration; batch queue over the shared job interface | Job tests |
| Cross-modal synchronisation | ROXSD adds an edge when voice or face match in the same video; publication on multimodal fusion | PARTIAL: `core/timebase.py` anchors; cross-modal proposals from transcript mentions and categories | Turn- or word-level alignment | Align VAD/diarization segments to the video timeline using verified start times; a co-occurring person is never assumed to be the speaker | Synthetic synchronised clips |
| Bidirectional intelligence | Objective 2: "two-way interface" between multimodal analysis and network analysis | PARTIAL: graph built from observations; review decisions flow back | Network-to-analysis direction (for example, re-query transcripts for a selected entity) | After NER and diarization | End-to-end workflow test |
| Visualisation | Dashboard (objective 4), TRACY tool, export to IBM i2 Analyst Notebook | PARTIAL: Cytoscape.js graph, 3D viewer, timelines | Saved workspaces, export | JSON/GraphML export; saved filters per case | UI tests |
| Video analysis | Face and scene characterisation (Autocrime) | PARTIAL (different scope): YOLOv8 + ByteTrack, OSNet re-ID for tracks, video forensics | Scene matching | See above; no facial recognition | — |
