# High-Throughput Entity Resolution & Deduplication Engine

Production-grade entity resolution and deduplication engine built in Python.

## Architecture & Roadmap
- **Phase 1: Scaffolding & Data Generation**: Synthetic business entity generator with realistic real-world noise (typos, legal abbreviations, token permutations, field dropouts) and schema validation.
- **Phase 2: Blocking Pipeline**: Multi-index blocking (inverted index, phonetic/metaphone, vector blocking with Faiss and sentence-transformers).
- **Phase 3: Pairwise Matching & Classifier**: Fast similarity feature engineering (Jaro-Winkler, Levenshtein, token set ratio, numerical phone/address matches) and ML scoring.
- **Phase 4: Graph Clustering & Canonicalization**: Connected components, Louvain/hierarchical clustering, and canonical record synthesis.
- **Phase 5: High-Throughput Serving & API**: Asynchronous FastAPI endpoints, streaming batch processing, and vector search.
