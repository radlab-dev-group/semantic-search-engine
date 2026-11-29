### RAG Evaluation Documentation

This document describes the evaluation process for the Semantic Search Engine (SSE) RAG system. Evaluation is crucial
for ensuring the quality, accuracy, and reliability of the generated responses and the underlying retrieval mechanism.

---

### 1. Evaluation Overview

The project supports two main evaluation strategies:

- **LLM-as-a-Judge**: Uses a high-quality LLM to evaluate RAG responses across semantic dimensions (Faithfulness,
  Relevance, Precision).
- **Retrieval & Traditional Metrics**: Evaluates the search component by comparing retrieved documents against ground
  truth, scores the **ranking** with the standard IR metrics (NDCG, MRR, Precision/Recall, AP/MAP) and calculates
  traditional NLP metrics (ROUGE, BLEU) for generated answers.
- **Hyperparameter tuning**: grid-searches the fusion weights, the RRF constant and the rerank switch on a golden
  dataset and reports the combinations ordered by NDCG@k.

---

### 2. LLM-as-a-Judge Evaluation

This method uses an automated "judge" (another LLM) to score the RAG system's output. It is particularly effective for
assessing the quality of answers when natural language varies.

#### Script: `evaluate_rag_llm.py`

Located at: `src/sse_tools/evaluation/evaluator/evaluate_rag_llm.py`

#### Metrics Measured:

1. **Faithfulness**: Measures if the answer is derived solely from the retrieved context (avoids hallucinations).
2. **Answer Relevance**: Measures how well the answer addresses the user's question.
3. **Context Precision**: Evaluates whether the retrieved context contains the necessary information to answer the
   query.

#### Input Data Format (JSON):

A list of objects containing at least a `question`. `ground_truth` is optional but recommended.

```json
[
  {
    "question": "What are the company's rules regarding remote work?",
    "ground_truth": "Remote work is allowed up to 3 days a week with manager approval."
  }
]
```

#### How to Run:

```bash
python src/sse_tools/evaluation/evaluator/evaluate_rag_llm.py \
  -u <username> \
  -c <collection_name> \
  -i <input_questions.json> \
  -o <output_results.json> \
  --model <judge_model_name>
```

---

### 3. Retrieval & Traditional Metrics Evaluation

This method focuses on the performance of the search engine and uses statistical metrics to compare generated answers
with human-provided references.

#### Script: `evaluate_embedder_search.py`

Located at: `src/sse_tools/evaluation/evaluator/evaluate_embedder_search.py`

#### Metrics Measured:

- **Retrieval Performance**: % of expected files found in top-K results.
- **Ranking metrics (per question)**: `ndcg`, `mrr`, `precision`, `recall`, `average_precision` — computed by
  `src/sse_tools/evaluation/evaluator/ir_metrics.py` on the documents of the search ordered by their mass against
  the files of the human answer, and aggregated as `map`.  The module imports neither PyTorch nor the engine, so the
  metrics can be recomputed from stored results.
- **ROUGE (1, 2, L)**: Overlap of n-grams between generated and human answers.
- **BLEU (1-4)**: Precision of n-grams in generated answers.

A file name which differs from the name the indexer gave to a document is resolved with a Levenshtein distance below
a tenth of the length; a file which resolves to nothing stays in the ground truth, so a metric never reports a better
recall than the reader deserves.

#### Test Configuration Format:

This script requires a more complex JSON configuration defining test cases, collections, and expected results.

Example structure:

```json
{
  "test_configuration": {
    "config": {
      "generative_models": [
        "google/gemini-2.5-flash-lite"
      ],
      "search_options": {
        "max_results": [
          5,
          10
        ],
        "percentage_rank_mass": [
          0.8
        ]
      },
      "generate_options": {
        "answers_count": 1
      },
      "evaluators": {
        "generative": [
          "rouge",
          "bleu"
        ]
      }
    },
    "what_to_test": [
      "semantic_search",
      "generative_response"
    ]
  },
  "semantic_search_rag": {
    "collections": [
      "MyCollection"
    ],
    "run_examples": [
      "Example1"
    ],
    "test_examples": {
      "Example1": {
        "questions": [
          "How to reset password?"
        ],
        "human_answers": {
          "1": {
            "text_answer": "Go to settings and click reset.",
            "files": [
              {
                "file_name": "manual.pdf",
                "exact_match_file_name": true
              }
            ]
          }
        }
      }
    }
  }
}
```

#### How to Run:

```bash
python src/sse_tools/evaluation/evaluator/evaluate_embedder_search.py \
  -u <username> \
  --test-configuration <test_config.json> \
  -o <output_results.xlsx>
```

The script generates several XLSX files:

- `<output>.xlsx`: Main results with metrics.
- `<output>-chunks.xlsx`: Detailed list of chunks retrieved for each question.
- `<output>-chunks-unique.xlsx`: Deduplicated chunks for manual review.

---

### 4. Hyperparameter tuning (`tune_search_parameters.py`)

Which ratio of the vector leg to the full-text leg is best for a collection is a fact about that collection. The tuner
runs a golden dataset through the grid of `dense_weight` / `lexical_weight`, the `rrf_k` constant and the rerank
switch, scores every run with the metrics above and orders the combinations by NDCG@k. Only the ratio of the weights
decides a fusion, so a combination which repeats a ratio already measured is skipped (the default grid of 200 cells is
measured in 160 runs).

```bash
python src/sse_tools/evaluation/evaluator/tune_search_parameters.py \
  --username default_user \
  --collection "MyCollection" \
  --golden-dataset golden_dataset.json \
  --output-tuning-results tuning_results.xlsx \
  --k 10
```

The golden dataset is a JSON list of `{"question": "...", "documents": ["regulamin.pdf"]}` (or an object mapping a
question to its relevant documents; `documents`, `relevant_documents` and `files` are all accepted), `--grid grid.json`
replaces the default grid. The report is written as JSON (always) and XLSX (when the path asks for it), and the winner
is printed as a search profile ready for `POST /api/set_collection_options`:

```json
{"collection_name": "MyCollection",
 "search_options": {"dense_weight": 0.7, "lexical_weight": 0.3, "rrf_k": 40, "rerank_results": true}}
```

---

### 5. Prerequisites

Before running evaluation scripts, ensure:

1. **Environment is set up**: The script must be run from the project root with the appropriate `PYTHONPATH` or within
   the installed environment.
2. **Django Settings**: `DJANGO_SETTINGS_MODULE` must be set (usually `sse_api.config.settings`).
3. **Milvus & LLM Access**: The Milvus database and the generative model API must be reachable as configured in
   `configs/`.

---

### 6. Recommendation for Regular Testing

For continuous improvement:

1. **Curate a Golden Dataset**: Maintain a set of ~50-100 diverse question-answer pairs with ground truth documents.
2. **Benchmark Changes**: Run the `evaluate_rag_llm.py` before and after significant changes to retrieval parameters
   (e.g., changing Reranker or RRF weights).
3. **Analyze Failures**: Use the generated XLSX files from `evaluate_embedder_search.py` to identify which documents
   are frequently missed by the search engine, and the per-question `ndcg` / `mrr` columns to see whether a change
   improved the ordering or only the recall.
4. **Tune on your own data**: `tune_search_parameters.py` on a golden dataset of the collection gives the fusion
   weights and `rrf_k` to store with `POST /api/set_collection_options`, instead of guessing them.
