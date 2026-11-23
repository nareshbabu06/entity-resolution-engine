# Phase 2 Blocking & Feature Engineering Benchmark Metrics

These metrics are recorded for inclusion in the final project `README.md` and evaluation reports in Phase 5.

## Vector Blocking Performance (FAISS FlatIP + all-MiniLM-L6-v2)

### 1. Benchmark Suite Results (`tests/test_blocking_and_features.py`)
- **Dataset Slice Evaluated**: 3,500 records from `data/raw/records.parquet`
- **Candidate Pairs Retrieved**: 49,969
- **Reduction Ratio**: **99.1839%** (Target: > 99%)
- **Pair Completeness (Recall)**: **97.6213%** (Target: > 97%)
- **Nearest Neighbors Depth ($K$)**: 20

### 2. Full Ingest Dataset Results (`data/raw/records.parquet`)
- **Total Records Processed**: 20,000 (5,000 canonical + 15,000 noisy duplicates)
- **Total Possible Pairs ($N(N-1)/2$)**: 199,990,000
- **Candidate Pairs Retrieved ($K=20$)**: 283,528
- **Reduction Ratio**: **99.8582%** (Eliminated 99.86% of all pairwise comparisons)
- **Cluster Connected Recall**: **100.0000%** (100% of all ground-truth entity clusters remain connected components in the candidate graph)
- **Pairwise Edge Completeness**: **92.9460%**

### 3. Latency & Resource Utilization
- **Embedding Generation**: 3,500 records encoded in ~3.8s on CPU (~920 records/sec).
- **FAISS Nearest Neighbor Search ($K=20$)**: ~0.04s for 3,500 queries.
- **Pairwise Feature Extraction**: ~0.8s for 2,000 candidate pairs across all 8 string & semantic similarity dimensions.
