"""Shared test setup."""

# Tests of the 0.1 code. They need the removed Rust extension, and go away with that code once
# the evals show the new search is better.
collect_ignore_glob = [
    "benchmarks/*",
    "test_call_extractor.py",
    "test_curation.py",
    "test_embedding_provider.py",
    "test_expand_results_with_related.py",
    "test_graph_expansion_ast.py",
    "test_hybrid_search_*.py",
    "test_indexer_*.py",
    "test_integration.py",
    "test_multi_hop_traversal.py",
    "test_rust_bridge.py",
    "test_search_result.py",
    "test_search_service_filtering.py",
    "test_storage_schema.py",
    "test_symbol_implementation.py",
    "test_symbol_indexing_integration.py",
]
