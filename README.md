# Scalable Graph-Based RAG and Domain Adaptation System

This project is an end-to-end research system for building a **domain-adapted, graph-based Retrieval-Augmented Generation (RAG) pipeline** over an academic document corpus.

The idea is to start with a collection of academic PDFs, understand and prepare the corpus, adapt a pretrained language model to the academic domain, and then use the resulting representations to build a knowledge graph and a graph-based RAG system.

The project is being developed step by step, with each stage producing reusable outputs for the next stage.

---

## Project Overview

Academic documents contain technical terminology, structured sections, references, tables, and domain-specific language. A RAG system working with this type of data therefore needs more than simple document indexing.

The current pipeline is:

```text
Academic PDF Corpus
        ↓
Corpus Analysis
        ↓
PDF Text Extraction
        ↓
Text Cleaning & Normalization
        ↓
DAPT Corpus Preparation
        ↓
Document Splitting & Token Mixing
        ↓
T5-small Domain-Adaptive Pretraining
        ↓
Knowledge Graph Construction
        ↓
Graph-Based Retrieval
        ↓
RAG
        ↓
Evaluation
```

---

## Current Status

The corpus preparation and DAPT pipeline has been developed through a sequence of notebooks.

### Completed

- Corpus analysis and inventory
- PDF text extraction
- Text cleaning and normalization
- DAPT corpus preparation
- Document splitting and token mixing
- Initial T5-small DAPT experiments

### In Progress

- Completion of the remaining DAPT experiment
- Selection of the final domain-adapted model
- Knowledge graph construction
- Graph-based retrieval
- End-to-end RAG evaluation

---

## Dataset

The project starts with an academic PDF corpus.

The initial corpus inventory contains approximately **956 PDF records**. After processing and quality checks, **955 academic documents** are used in the final DAPT corpus.

Document-level metadata is maintained throughout the preprocessing pipeline so that processed data can be traced back to the original documents.

---

## Project Structure

```text
academic_kg_rag/
│
├── .venv/
├── configs/
│
├── data/
│   ├── raw/
│   ├── extracted/
│   ├── cleaned/
│   ├── chunks/
│   ├── dapt/
│   ├── graphs/
│   ├── manifests/
│   ├── metadata/
│   ├── processed/
│   └── logs/
│
├── notebooks/
│   ├── 01_corpus_analysis.ipynb
│   ├── 02_PDF_Extraction.ipynb
│   ├── 03_Text_Cleaning_Normalization.ipynb
│   ├── 04_DAPT_Corpus_Preparation.ipynb
│   ├── 05_Document_Splitting_Token_Mixing_ROOT_CAUSE_FIXED.ipynb
│   └── 06_T5_Small_DAPT_Three_Experiments.ipynb
│
└── README.md
```

The structure will evolve as the project moves into knowledge graph construction and RAG.

---

# Pipeline

## 1. Corpus Analysis

The first notebook performs an initial analysis of the academic PDF collection.

The purpose is to understand the corpus before performing expensive extraction and preprocessing.

For each document, information such as the following is recorded:

- Document ID
- Original filename
- Source path
- File size
- Document metadata
- Corpus statistics
- Duplicate or problematic files

This provides a reliable inventory for the downstream pipeline.

---

## 2. PDF Extraction

The second stage extracts text from the academic PDFs.

The extracted content is stored separately from the original PDF files so that the source documents remain unchanged.

The extracted text becomes the input for the cleaning and normalization stage.

---

## 3. Text Cleaning and Normalization

PDF extraction can introduce artifacts such as:

- Irregular whitespace
- Broken lines
- Formatting artifacts
- Extraction noise
- Inconsistent text representation

The cleaning stage normalizes the extracted text while preserving the academic content as much as possible.

The cleaned documents are then used for DAPT corpus preparation.

---

## 4. DAPT Corpus Preparation

The next stage prepares the academic corpus for **Domain-Adaptive Pretraining (DAPT)**.

The goal of DAPT is to expose a pretrained language model to the terminology, writing style, and linguistic patterns of the target academic domain.

This stage performs corpus preparation and quality checks and creates the manifests and datasets required for training.

---

## 5. Document Splitting and Token Mixing

The academic documents are split into manageable training chunks.

The final corpus contains:

- **38,115 academic chunks**
- **18,869 general-domain chunks**

The training corpus uses a **70:30 academic-to-general token mixture**.

The resulting datasets are divided into:

```text
Training    → 28,071 chunks
Validation  →  5,287 chunks
Test        →  5,526 chunks
```

During development, an issue was found where document splits were created before the correct text column was populated. The root cause was identified and fixed in the final version of the splitting notebook.

---

# 6. Domain-Adaptive Pretraining

The current model used for DAPT is:

```text
google-t5/t5-small
```

The training objective uses **span corruption**, where parts of the input text are masked and the model learns to reconstruct the missing spans.

The current configuration uses approximately **15% noise density**.

Multiple adaptation strategies are being evaluated:

1. Early actual-weight adaptation
2. Late actual-weight adaptation
3. QLoRA-based adaptation

Two experiments have already produced validation results:

| Experiment | Validation Loss |
|------------|----------------:|
| Early actual-weight adaptation | 2.276138 |
| QLoRA adaptation | 2.215708 |

The late actual-weight experiment still needs to be completed before selecting the final DAPT model.

Therefore, the current results are **not yet the final model comparison**.

---

# 7. Knowledge Graph

After domain adaptation, the project moves from unstructured academic text toward structured knowledge representation.

The goal is to extract important entities and relationships and represent them as a knowledge graph.

Conceptually:

```text
Document
   │
   ├── contains → Concept
   ├── discusses → Topic
   ├── mentions → Method
   ├── uses → Dataset
   └── relates_to → Other Concept
```

The graph is intended to provide structural information that ordinary vector similarity retrieval cannot directly capture.

---

# 8. Graph-Based RAG

The final system combines graph-based retrieval with Retrieval-Augmented Generation.

Instead of relying only on semantic similarity, the retrieval process can use relationships between entities and documents.

A simplified flow is:

```text
User Query
    ↓
Query Understanding
    ↓
Graph / Vector Retrieval
    ↓
Relevant Documents + Graph Context
    ↓
Context Construction
    ↓
Language Model
    ↓
Grounded Answer
```

The objective is to investigate whether combining graph structure with retrieval can provide richer and more relevant context for generation.

---

# 9. Evaluation

Evaluation will be performed at multiple stages rather than only measuring the final generated answer.

The project will evaluate areas such as:

- Corpus quality
- DAPT performance
- Retrieval quality
- Graph retrieval effectiveness
- RAG answer quality
- Grounding and factual consistency

This makes it possible to identify whether an improvement comes from preprocessing, domain adaptation, retrieval, graph structure, or generation.

---

# Technologies

The project primarily uses:

- Python
- Jupyter Notebook
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- T5
- Tokenizers
- Pandas
- NumPy
- PDF processing libraries
- Knowledge graph / graph-processing tools
- Vector retrieval components

The exact dependency list will be maintained as the implementation develops.

---

# Reproducibility

The project follows a sequential pipeline:

```text
01 → 02 → 03 → 04 → 05 → 06 → Graph → Retrieval → RAG → Evaluation
```

Each stage should be completed and its outputs verified before moving to the next stage.

Generated datasets, manifests, metadata, logs, and model artifacts are kept separate from the original PDF corpus wherever possible.

---

# Research Direction

The broader objective is to study how **domain adaptation and structured knowledge representation can improve RAG systems for academic information retrieval**.

The project combines three main ideas:

```text
Domain Adaptation
       +
Knowledge Graphs
       +
Retrieval-Augmented Generation
       =
Scalable Graph-Based RAG System
```

Rather than treating RAG only as a vector-search problem, the project explores how domain-specific language adaptation and graph structure can work together to improve retrieval and downstream generation.

---

# Roadmap

- [x] Corpus analysis and inventory
- [x] PDF extraction
- [x] Text cleaning and normalization
- [x] DAPT corpus preparation
- [x] Document splitting and token mixing
- [ ] Complete remaining DAPT experiment
- [ ] Select final domain-adapted model
- [ ] Knowledge graph construction
- [ ] Graph retrieval
- [ ] Hybrid / graph-based RAG
- [ ] End-to-end evaluation
- [ ] Final experiments and analysis
- [ ] Documentation and reproducibility

---

## Author

**Md Raja Istekhar**

Research project focused on domain adaptation, knowledge graphs, and scalable graph-based Retrieval-Augmented Generation for academic documents.
