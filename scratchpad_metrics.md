# Benchmark & Evaluation Metrics Scratchpad

## Phase 2: Candidate Blocking & Pairwise Feature Engineering
- **Dataset**: 20,000 records (5,000 canonical entities, 15,000 noisy duplicates)
- **Top-K Neighbors**: 20
- **Candidate Pairs Evaluated**: 283,528
- **Theoretical Total Comparisons**: 199,990,000
- **Reduction Ratio**: **99.8582%** (Target: > 99%)
- **Pair Completeness (Recall)**: **97.6214%** (Target: > 97%)
- **True Duplicate Pairs Captured**: 32,809 / 33,609
- **Embeddings Dimension**: 384 (`all-MiniLM-L6-v2`)
- **FAISS Index Type**: `IndexFlatIP` (L2 Normalized Unit Vectors)

## Phase 3: Gradient-Boosted Ensemble, Graph Clustering & Batch CLI
- **Model Split**: Group split by `true_entity_id` (80% train / 20% val, 0 leakage)
- **Train Records**: 16,046 records -> 227,861 pairs (26,222 positive matches)
- **Val Records**: 3,954 records -> 55,655 pairs (6,489 positive matches)
- **Ensemble**: Soft-voting (`0.5 * P(LightGBM) + 0.5 * P(CatBoost)`)
- **Optimal Decision Threshold ($\tau$)**: **0.6500**
- **Validation Pairwise Metrics**:
  - Precision: **0.9837**
  - Recall: **0.9769**
  - F1 Score: **0.9803**
  - PR-AUC: **0.9976**
  - ROC-AUC: **0.9996**
- **End-to-End Batch Deduplication (20,000 records)**:
  - Overall Wall-Clock Pipeline Time: **116.50 s** (Run 1) / **146.73 s** (Run 2 `--output data/resolved.parquet`)
  - Overall End-to-End Throughput: **171.7 rec/s** (Run 1) / **136.3 rec/s** (Run 2)
  - Embedding Time: **80.54 s** (248.3 rec/s)
  - FAISS Blocking Time: **1.62 s**
  - Feature Extraction Time: **8.56 s** (33,118.8 pairs/s)
  - Ensemble Scoring Time: **1.08 s** (262,732.4 pairs/s)
  - Graph Clustering Time: **24.47 s**
- **Cluster Quality Evaluation Metrics (Ground-Truth)**:
  - Adjusted Rand Index (ARI): **0.7438**
  - Normalized Mutual Information (NMI): **0.9828**
  - B-Cubed Precision: **0.8440**
  - B-Cubed Recall: **0.9813**
  - B-Cubed F1: **0.9075**
- **Clustering Statistics**:
  - Resolved Clusters: **4,495**
  - Multi-item Clusters: **3,806**
  - Singleton Clusters: **689**
  - Max Cluster Size: **42**
  - Golden Records Synthesized: **4,495**

## Phase 4 & 5: FastAPI + pgvector Real-Time API Latency (Dockerized CPU Stack)
- **Health Check (`GET /health`)**: `200 OK` (`database: connected`, `pgvector_enabled: true`, `models_loaded: true`, `threshold: 0.65`)
- **30x `POST /v1/match` Requests (20 seeded canonical entities)**:
  - **p50 Latency**: **57.41 ms**
  - **p95 Latency**: **85.63 ms**
  - **Mean Latency**: **63.14 ms**
