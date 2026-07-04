# Dataset Links for Testing

This document provides links to real datasets for testing the document intelligence system.

## Document Datasets

### 1. PubLayNet
**Description:** 360K+ document images with layout annotations from scientific papers.

**Use Case:** Layout detection evaluation, OCR testing

**Links:**
- GitHub: https://github.com/ibm-aur-nlp/PubLayNet
- Direct Download: https://dax-cdn.cdn.appdomain.cloud/dax-publaynet/1.0.0/publaynet.tar.gz

**Size:** ~72GB (complete), samples available

---

### 2. DocVQA
**Description:** Document Visual Question Answering dataset with 50K+ questions on document images.

**Use Case:** Downstream QA evaluation, chunk retrieval testing

**Links:**
- Website: https://www.docvqa.org/datasets
- Dataset: https://www.docvqa.org/datasets/docvqa

**Size:** ~40GB

---

### 3. arXiv Papers (Free PDFs)
**Description:** Open-access academic papers in PDF format.

**Use Case:** Real-world PDF processing, hierarchical structure detection

**Links:**
- Browse: https://arxiv.org
- Bulk Access: https://www.kaggle.com/datasets/Cornell-University/arxiv

**Size:** Variable (individual PDFs)

**Sample Papers:**
- https://arxiv.org/pdf/1706.03762.pdf (Attention Is All You Need)
- https://arxiv.org/pdf/1810.04805.pdf (BERT)
- https://arxiv.org/pdf/2005.11401.pdf (RAG)

---

## Text Segmentation Datasets

### 4. Choi Corpus
**Description:** Standard topic segmentation benchmark with artificial and real documents.

**Use Case:** Boundary detection evaluation, WindowDiff/Pk metrics

**Links:**
- GitHub: https://github.com/lgalke/text-segmentation-datasets
- Direct: https://github.com/ajutamangdev/text-segmentation-datasets

**Format:** Plain text with boundary markers

---

### 5. WikiSection
**Description:** Wikipedia articles with section boundaries annotated.

**Use Case:** Topic segmentation evaluation, coherence testing

**Links:**
- GitHub: https://github.com/sebastianarnold/WikiSection
- Paper: https://aclanthology.org/W18-5405/

**Languages:** English, German

---

### 6. Wiki-727K
**Description:** Large-scale Wikipedia text segmentation dataset.

**Use Case:** Large-scale boundary detection testing

**Links:**
- GitHub: https://github.com/koomri/text-segmentation

---

## Educational Document Datasets

### 7. STEM PDFs from OpenStax
**Description:** Free educational textbooks in PDF format.

**Use Case:** Educational content processing (matches LMS use case)

**Links:**
- Website: https://openstax.org/subjects
- Direct Downloads: https://openstax.org/details/books/

**Subjects:** Biology, Chemistry, Physics, Mathematics, etc.

---

### 8. MIT OpenCourseWare PDFs
**Description:** Lecture notes and course materials.

**Use Case:** LMS document processing simulation

**Links:**
- Website: https://ocw.mit.edu
- Sample: https://ocw.mit.edu/courses/

---

## Quick Test Files

For quick testing, use these small datasets:

### Mini Test Set
```bash
# Download sample PDFs
wget https://arxiv.org/pdf/1706.03762.pdf -O test_attention.pdf
wget https://arxiv.org/pdf/1810.04805.pdf -O test_bert.pdf
```

### Choi Test Set
```bash
# Clone Choi corpus
git clone https://github.com/lgalke/text-segmentation-datasets
```

---

## Dataset Preparation Scripts

### Download arXiv Papers
```python
import requests

papers = [
    ("attention", "1706.03762"),
    ("bert", "1810.04805"),
    ("gpt3", "2005.14165"),
]

for name, arxiv_id in papers:
    url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    response = requests.get(url)
    with open(f"test_{name}.pdf", "wb") as f:
        f.write(response.content)
    print(f"Downloaded: test_{name}.pdf")
```

### Load Choi Corpus
```python
def load_choi_document(filepath):
    """Load a Choi-format document."""
    with open(filepath, 'r') as f:
        text = f.read()
    
    segments = text.split("==========")
    return [s.strip() for s in segments if s.strip()]
```

---

## Recommended Test Matrix

| Dataset | Size | Purpose | Priority |
|---------|------|---------|----------|
| arXiv sample (3 papers) | Small | Quick validation | High |
| Choi corpus | Medium | Boundary metrics | High |
| OpenStax textbook | Large | LMS simulation | Medium |
| PubLayNet sample | Medium | Layout detection | Medium |
| DocVQA | Large | QA evaluation | Low |

---

## Citation Information

If using these datasets for research, cite appropriately:

```bibtex
@inproceedings{publaynet2019,
  title={PubLayNet: largest dataset ever for document layout analysis},
  author={Zhong, Xu and Tang, Jianbin and Yepes, Antonio Jimeno},
  booktitle={ICDAR},
  year={2019}
}

@inproceedings{choi2000,
  title={Advances in domain independent linear text segmentation},
  author={Choi, Freddy YY},
  booktitle={NAACL},
  year={2000}
}
```
