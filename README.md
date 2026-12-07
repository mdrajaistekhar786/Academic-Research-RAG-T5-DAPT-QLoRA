# Academic Research RAG with T5 Domain Adaptation: Full-Weight Fine-Tuning & QLoRA

An end-to-end research project exploring how **Domain-Adaptive Pretraining (DAPT), vector retrieval, and knowledge graphs** can work together to improve information retrieval and question answering over academic documents.

The project starts with a collection of academic research papers and gradually transforms them into a system that can retrieve relevant information, understand domain-specific language, and generate answers grounded in the original documents.

Rather than building the entire RAG pipeline at once, each stage is developed and evaluated separately. This makes it easier to understand what each component contributes and where improvements are needed.

---

## 1. Project Overview

Academic research papers contain technical terminology, complex sentence structures, mathematical expressions, tables, and relationships between concepts. Retrieving useful information from these documents requires more than simply searching for matching keywords.

This project explores three main ideas:

- **Domain Adaptation:** Adapting a pretrained language model to academic and domain-specific text.
- **Knowledge Graphs:** Representing relationships between concepts, methods, topics, and research documents.
- **Retrieval-Augmented Generation:** Combining retrieved evidence with language models to produce relevant, source-grounded answers.

The overall workflow is:

```text
                Academic PDF Corpus
                        |
                        v
                 Corpus Analysis
                        |
                        v
                  PDF Extraction
                        |
                        v
             Text Cleaning & Normalization
                        |
                        v
               DAPT Corpus Preparation
                        |
                        v
             Document Splitting & Token Mixing
                        |
                        v
             T5-Small Domain Adaptation
                        |
                        v
                Academic Documents
                        |
              +---------+----------+
              |                    |
              v                    v
         Vector Indexing      Knowledge Graph
              |                    |
              v                    v
         Vector Retrieval     Graph Retrieval
              |                    |
              +---------+----------+
                        |
                        v
                 Context Retrieval
                        |
                        v
                Answer Generation
                        |
                        v
                    Evaluation
```

The vector retrieval and initial RAG components have been implemented as a baseline. Knowledge graph construction and graph-based retrieval remain part of the ongoing development.

---

## 2. Current Development Status

The project has progressed through corpus preparation, domain adaptation experiments, and the initial implementation of vector-based retrieval and question answering.

| Component | Status |
|---|---|
| Corpus analysis and inventory | Completed |
| PDF extraction and metadata generation | Implemented |
| Text cleaning and normalization | Implemented |
| DAPT corpus preparation | Completed |
| Document splitting and token mixing | Implemented |
| T5-Small DAPT experiments | Partially completed |
| QLoRA adaptation | Initial experiment completed |
| Qdrant vector indexing | Implemented |
| BGE embedding generation | Implemented |
| Vector-based retrieval | Implemented |
| Extractive RAG baseline | Implemented |
| T5-based answer generation | Implemented for evaluation |
| Base vs adapted T5 comparison | Evaluation pipeline implemented |
| Knowledge graph construction | In progress |
| Graph-based retrieval | Planned |
| Complete GraphRAG pipeline | Planned |

---

# 3. Dataset and Corpus Preparation

The project uses an academic PDF corpus containing research papers related to economics and other associated academic subjects.

The initial corpus inventory contains approximately **956 PDF records**. The downstream DAPT preparation records 955 accepted academic documents. The extraction and final corpus counts are maintained separately because a PDF being present in the inventory does not necessarily mean it is included in every downstream dataset.

Document-level metadata is preserved throughout the processing pipeline to maintain traceability between the original PDF, extracted text, chunks, and retrieved evidence.

### Corpus processing

The preprocessing workflow includes:

- PDF discovery and inventory generation.
- File validation and duplicate detection.
- Document metadata extraction.
- Full-text extraction.
- Text quality checks.
- Unicode normalization and text cleaning.
- Document-level manifests.

### PDF extraction

Two libraries are used for different purposes:

**PyMuPDF**
- Extracts first-page title information.
- Retrieves the total number of pages.

**Apache Tika**
- Performs complete PDF text extraction.
- Supplies the extracted text for subsequent processing.

The extracted text and document metadata are stored separately.

Current project locations include:

```text
data/
├── processed/
│   └── text/
│
├── metadata/
│   └── documents/
│
└── raw/
```

---

# 4. Text Cleaning and Normalization

PDF extraction can introduce formatting problems that make the text difficult to use directly for model training and retrieval.

The cleaning stage focuses on reducing these artifacts while retaining the original academic meaning.

The implemented processing includes:

- Unicode NFKC normalization.
- Whitespace and tab normalization.
- Page-number removal.
- Repeated header and footer removal.
- Watermark and conversion-artifact removal.
- Hyphenated line-break repair.
- Paragraph and line normalization.

Stopwords are preserved because the objective is to prepare natural academic language for language-model pretraining rather than traditional keyword-based text analysis.

The cleaned documents are used as input for corpus preparation and subsequent processing.

---

# 5. Domain-Adaptive Pretraining (DAPT)

One of the central parts of this project is adapting a pretrained language model to academic text.

The base model selected for the experiments is:

```text
google-t5/t5-small
```

DAPT exposes the model to the terminology, writing patterns, and linguistic structure of the target academic domain before evaluating its downstream capabilities.

### Training corpus

The prepared corpus contains:

| Dataset | Number of records |
|---|---:|
| Academic chunks | 38,115 |
| General-domain chunks | 18,869 |
| Mixed training chunks | 28,071 |
| Mixed validation chunks | 5,287 |
| Mixed test chunks | 5,526 |

The training dataset uses a **70:30 academic-to-general token mixture**.

The mixture is calculated using token counts rather than simply combining documents in a fixed ratio.

The purpose of retaining general-domain text is to expose the model to academic language without completely removing its broader language exposure.

### Training objective: Span Corruption

T5 uses a text-to-text learning framework.

For domain-adaptive pretraining, the project uses span corruption, where portions of the original input are replaced with sentinel tokens and the model learns to reconstruct the missing text.

Current configuration includes:

| Parameter | Configuration |
|---|---|
| Base model | T5-Small |
| Noise density | 15% |
| Mean noise span length | 3 tokens |
| Maximum sequence length | 512 |
| Training objective | Span corruption |

### DAPT experiments

Three adaptation strategies are being investigated:

1. Early actual-weight adaptation.
2. Late actual-weight adaptation.
3. QLoRA-based adaptation.

The initial experiments have produced the following validation results:

| Experiment | Validation Loss |
|---|---:|
| Early actual-weight DAPT | 2.276138 |
| QLoRA DAPT | 2.215708 |
| Late actual-weight DAPT | Pending |

The QLoRA experiment currently reports a lower validation loss than the early actual-weight experiment. However, the comparison is preliminary. The remaining experiment and further evaluation are required before selecting the final adapted model.

The objective is not just to minimize training loss, but to determine whether domain adaptation improves performance on actual academic information retrieval and question-answering tasks.

---

# 6. Document Chunking and Vector Indexing

Alongside the DAPT pipeline, a separate document-processing workflow prepares academic documents for semantic retrieval.

The retrieval pipeline uses:

```text
Embedding Model: BAAI/bge-small-en-v1.5
Embedding Dimension: 384
Vector Database: Qdrant
Distance Metric: Cosine Similarity
```

### Document chunking

Academic text is divided into smaller, overlapping chunks.

The current academic retrieval chunking configuration is:

| Parameter | Value |
|---|---:|
| Chunk size | 350 tokens |
| Chunk overlap | 50 tokens |
| Tokenizer | BGE tokenizer |

Paragraph boundaries are considered during chunk creation, and longer paragraphs are split into smaller token sequences.

Each chunk retains important metadata, including:

- Chunk ID
- Document ID
- Document title
- Original filename
- Total pages
- Chunk index
- Extracted text

This allows retrieved information to be traced back to its source document.

### Embedding generation

The BGE model converts each academic chunk into a 384-dimensional vector representation.

Embeddings are normalized and stored in a local Qdrant collection named:

```text
academic_papers
```

Deterministic UUIDs are generated from chunk IDs to maintain consistent point identification.

The Qdrant payload stores document metadata and the original chunk text alongside the vector.

---

# 7. Vector-Based Retrieval

The initial retrieval implementation uses semantic similarity rather than exact keyword matching.

The retrieval process follows:

```text
User Query
    |
    v
BGE Query Embedding
    |
    v
Qdrant Vector Search
    |
    v
Top-K Retrieved Chunks
    |
    v
Document Metadata + Source Text
```

The current retrieval configuration uses:

```text
Embedding Model: BAAI/bge-small-en-v1.5
Vector Database: Qdrant
Default Top-K: 3
Similarity: Cosine
```

The system retrieves the most semantically similar chunks and returns their document IDs, chunk IDs, titles, text, and similarity scores.

This provides the initial retrieval layer on which the subsequent RAG pipeline is built.

---

# 8. Initial Extractive RAG Implementation

An extractive RAG baseline has also been implemented.

Instead of immediately asking a generative model to write an answer, this approach identifies relevant sentences from the retrieved academic passages.

The workflow is:

```text
Research Question
       |
       v
Vector Retrieval
       |
       v
Top-3 Academic Chunks
       |
       v
Sentence Extraction
       |
       v
Sentence Embeddings
       |
       v
Semantic Relevance Scoring
       |
       v
Combined Score Calculation
       |
       v
Sentence Ranking & Filtering
       |
       v
Source-Grounded Extractive Answer
```

The sentence selection process considers both the original retrieval score and the semantic similarity between the question and candidate sentences.

The current implementation uses:

```text
Combined Score =
0.75 × Sentence Relevance
+
0.25 × Retrieval Score
```

Candidate sentences are filtered using relevance thresholds, ranked, and deduplicated.

A maximum of four selected sentences is used to construct the final extractive answer.

The system also retains source references, allowing the selected sentences to be traced back to their original documents and chunks.

This provides a useful baseline before introducing more complex graph-based retrieval and generative answer synthesis.

---

# 9. T5-Based Answer Generation and Evaluation

The project also includes an evaluation pipeline to compare the base T5-Small model with a domain-adapted checkpoint.

The current evaluation implementation uses:

```text
Base Model:
google-t5/t5-small

Trained Model:
Early actual-weight DAPT checkpoint

Evaluation Dataset:
10 manually curated question-answer pairs
```

The model receives a question and retrieved academic context and generates an answer using the T5 text-to-text framework.

The evaluation script measures different aspects of the system.

### Generation metrics

- Token-level F1.
- ROUGE-L.
- Answer generation latency.

### Retrieval metrics

- Recall@K.
- Precision@K.
- Mean Reciprocal Rank (MRR).

### RAG evaluation proxies

- Faithfulness proxy.
- Answer relevancy proxy.
- Context precision proxy.

These metrics are intended to provide a more complete picture than relying on answer generation alone.

The current evaluation implementation uses embedding-based proxies for some RAG quality measures. They should not be interpreted as equivalent to a fully validated human or LLM-judge evaluation.

The 10-question benchmark is used for downstream question-answering evaluation, while domain-learning evaluation is treated as a separate experiment.

The results will be updated as the remaining experiments and evaluation improvements are completed.

---

# 10. Knowledge Graph Construction

The next major development stage is to move beyond independent document chunks and represent the information contained in academic papers through explicit relationships.

The proposed knowledge graph will capture entities and relationships such as:

```text
              Research Paper
                    |
          +---------+---------+
          |         |         |
          v         v         v
        Topic     Method    Dataset
          |         |         |
          v         v         v
       Concept   Technique  Evidence
          |
          v
    Related Concepts
```

The objective is to represent relationships that may not be directly captured by vector similarity alone.

The graph will provide an additional source of context for retrieval, especially when a research question requires connecting multiple concepts or documents.

Knowledge graph construction and graph-based retrieval are currently part of the ongoing development.

---

# 11. Graph-Based RAG Architecture

The broader objective is to combine semantic retrieval with graph-based information retrieval.

The proposed architecture is:

```text
                 User Query
                      |
                      v
                Query Processing
                      |
             +--------+--------+
             |                 |
             v                 v
       Vector Retrieval   Graph Retrieval
             |                 |
             v                 v
       Relevant Chunks    Related Entities
             |                 |
             +--------+--------+
                      |
                      v
              Context Integration
                      |
                      v
              Answer Generation
                      |
                      v
               Grounded Answer
                      |
                      v
                  Evaluation
```

Vector retrieval will identify semantically relevant passages, while graph retrieval will help identify related concepts and relationships.

Combining these two approaches is intended to provide richer context for academic question answering.

The effectiveness of this architecture will be evaluated against simpler retrieval baselines rather than assumed in advance.

---

# 12. Evaluation Strategy

Evaluation is treated as a separate part of the research rather than something performed only after the entire system is complete.

The project will investigate performance at different stages:

| Evaluation Stage | Purpose |
|---|---|
| Corpus evaluation | Check extraction and preprocessing quality |
| DAPT evaluation | Examine domain adaptation behaviour |
| Domain-learning evaluation | Measure learning of domain-specific terminology and concepts |
| Retrieval evaluation | Measure the relevance of retrieved academic documents |
| Graph evaluation | Examine entity and relationship retrieval |
| RAG evaluation | Measure answer quality and grounding |
| Model comparison | Compare base and adapted model performance |

This separation helps identify whether an improvement comes from domain adaptation, document representation, retrieval, graph structure, or answer generation.

---

# 13. Project Structure

The current repository is organized around separate areas for data processing, model experiments, retrieval, and evaluation.

```text
academic_kg_rag/
│
├── configs/
│
├── data/
│   ├── raw/
│   ├── extracted/
│   ├── processed/
│   │   └── text/
│   ├── cleaned/
│   ├── metadata/
│   │   └── documents/
│   ├── chunks/
│   ├── dapt/
│   ├── qdrant/
│   ├── graphs/
│   └── manifests/
│
├── extra/
│
├── logs/
│
├── models/
│   └── t5_dapt_experiments/
│
├── notebooks/
│   ├── 01_Corpus_Analysis.ipynb
│   ├── 02_PDF_Extraction.ipynb
│   ├── 03_Text_Cleaning_Normalization.ipynb
│   ├── 04_DAPT_Corpus_Preparation.ipynb
│   ├── 05_Document_Splitting_Token_Mixing.ipynb
│   └── 06_T5_Small_DAPT_Three_Experiments.ipynb
│
├── results/
│   ├── training/
│   ├── evaluation/
│   └── t5_comparison/
│
├── src/
│   ├── retrieval/
│   │   ├── vector_store.py
│   │   ├── embed_chunks.py
│   │   ├── retrieve.py
│   │   └── generate_answer.py
│   │
│   └── qa_eval_10.json
│
├── tests/
│
├── .gitignore
├── README.md
├── requirements.txt
├── rag.py
└── output.png
```

The structure will be updated as graph construction, graph retrieval, and the final application components are added.

---

# 14. Technologies Used

| Area | Technologies |
|---|---|
| Programming | Python |
| Development | Jupyter Notebook, VS Code |
| PDF Processing | PyMuPDF, Apache Tika |
| Data Processing | Pandas, NumPy |
| Deep Learning | PyTorch |
| Language Models | Hugging Face Transformers, T5 |
| Domain Adaptation | DAPT, QLoRA |
| Tokenization | Hugging Face Tokenizers |
| Embeddings | Sentence Transformers, BGE |
| Vector Database | Qdrant |
| Evaluation | F1, ROUGE-L, Recall@K, MRR |
| Version Control | Git, GitHub |

Additional technologies will be documented as the implementation develops.

---

# 15. Reproducibility and Development Approach

The project follows a staged development process. Each stage produces outputs that can be inspected and reused by subsequent components.

The main processing sequence is:

```text
Corpus Analysis
      ↓
PDF Extraction
      ↓
Text Cleaning
      ↓
DAPT Preparation
      ↓
Document Splitting
      ↓
Domain Adaptation
      ↓
Embedding Generation
      ↓
Vector Retrieval
      ↓
RAG Evaluation
      ↓
Knowledge Graph
      ↓
Graph-Based Retrieval
      ↓
Final System Evaluation
```

The project keeps original documents, processed text, metadata, training datasets, model checkpoints, and evaluation results separate wherever possible.

For reproducibility, experiment configurations, dataset manifests, model checkpoints, and evaluation outputs should be maintained with their corresponding experiment identifiers.

Large datasets, local vector database files, and model checkpoints should not be committed directly to GitHub unless appropriate storage arrangements are in place.

---

# 16. Research Direction

The broader aim of this project is to investigate how domain adaptation and structured knowledge representation can improve retrieval and question answering over academic research documents.

The research brings together three complementary ideas:

```text
       Domain Adaptation
              +
         Knowledge Graphs
              +
     Retrieval-Augmented Generation
              |
              v
       Scalable Academic
        Graph-Based RAG
```

Domain adaptation addresses the language and terminology used in academic research. Vector retrieval helps locate relevant passages, while knowledge graphs are intended to capture relationships between concepts and documents.

The project will examine how these components work individually and together, using retrieval and question-answering experiments to understand their contributions.

---

# 17. Roadmap

### Corpus and preprocessing

- [x] Academic PDF corpus analysis
- [x] PDF extraction and metadata generation
- [x] Text cleaning and normalization
- [x] DAPT corpus preparation
- [x] Document splitting and token mixing

### Domain adaptation

- [x] T5-Small span-corruption setup
- [x] Early actual-weight DAPT experiment
- [x] QLoRA DAPT experiment
- [ ] Complete late actual-weight experiment
- [ ] Compare all DAPT experiments
- [ ] Finalize the domain-adapted model

### Retrieval and RAG

- [x] BGE embedding generation
- [x] Qdrant vector indexing
- [x] Semantic vector retrieval
- [x] Initial extractive RAG implementation
- [x] T5 answer-generation evaluation pipeline
- [ ] Improve answer-generation quality
- [ ] Complete comparative evaluation

### Knowledge graph and GraphRAG

- [ ] Entity and relationship extraction
- [ ] Knowledge graph construction
- [ ] Graph-based retrieval
- [ ] Hybrid vector and graph retrieval
- [ ] Graph-based context construction
- [ ] End-to-end GraphRAG implementation

### Finalization

- [ ] Comprehensive evaluation
- [ ] Error analysis and ablation experiments
- [ ] Reproducibility checks
- [ ] Final documentation
- [ ] GitHub repository cleanup

---

## Author

**Md Raja Istekhar**

Integrated M.Sc. in Quantitative Economics and Data Science  
Birla Institute of Technology, Mesra

Research interests: Domain Adaptation, Deep Learning, Knowledge Graphs, Information Retrieval, and Retrieval-Augmented Generation.
