# BAAI/bge-base-en-v1.5

*Last Updated: September 16, 2025*

## Overview
The `bge-base-en-v1.5` model is a state-of-the-art embedding model developed by the Beijing Academy of Artificial Intelligence (BAAI). It's specifically optimized for retrieval tasks and provides excellent performance for semantic search, question answering, and information retrieval applications. As of September 2025, it continues to maintain strong performance on the Massive Text Embedding Benchmark (MTEB) with a score of 63.55 across 56 tasks.

## Model Details
- **Model Type**: Retrieval-optimized Sentence Transformer
- **Dimensions**: 768
- **Base Model**: BERT-based architecture
- **Training Data**: Large-scale retrieval datasets using Retromae framework
- **Training Method**: Contrastive learning with hard negatives
- **Context Length**: 512 tokens
- **Languages**: English
- **License**: MIT License
- **Organization**: BAAI (Beijing Academy of Artificial Intelligence)
- **MTEB Score**: 63.55 (September 2025)

## Installation

```bash
pip install sentence-transformers
```

## Basic Usage

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the model
model = SentenceTransformer('BAAI/bge-base-en-v1.5')

# Single sentence embedding
sentence = "What is machine learning?"
embedding = model.encode(sentence)
print(f"Embedding shape: {embedding.shape}")
print(f"First 5 dimensions: {embedding[:5]}")

# Multiple sentences
sentences = [
    "What is artificial intelligence?",
    "How does machine learning work?",
    "Explain deep learning concepts",
    "What are neural networks?"
]
embeddings = model.encode(sentences)
print(f"Batch embeddings shape: {embeddings.shape}")
```

## Retrieval-Optimized Usage

```python
from sentence_transformers import SentenceTransformer, util
import torch

model = SentenceTransformer('BAAI/bge-base-en-v1.5')

# For retrieval tasks, it's recommended to add instruction prefixes
def encode_queries(queries):
    """Encode queries with instruction prefix for better retrieval performance"""
    instruction = "Represent this question for searching relevant passages:"
    queries_with_instruction = [f"{instruction} {query}" for query in queries]
    return model.encode(queries_with_instruction)

def encode_passages(passages):
    """Encode passages with instruction prefix for better retrieval performance"""
    instruction = "Represent this passage for searching relevant passages:"
    passages_with_instruction = [f"{instruction} {passage}" for passage in passages]
    return model.encode(passages_with_instruction)

# Example queries and passages
queries = [
    "What is machine learning?",
    "How do neural networks work?",
    "What is the difference between AI and ML?"
]

passages = [
    "Machine learning is a subset of artificial intelligence that focuses on algorithms that can learn from data.",
    "Neural networks are computing systems inspired by biological neural networks that constitute animal brains.",
    "Artificial intelligence is the broader concept of machines being able to carry out tasks in a smart way, while machine learning is a subset of AI.",
    "Deep learning is a subset of machine learning that uses neural networks with multiple layers.",
    "The weather is nice today and I'm going for a walk in the park."
]

# Encode with instructions
query_embeddings = encode_queries(queries)
passage_embeddings = encode_passages(passages)

# Compute similarities
similarities = util.cos_sim(query_embeddings, passage_embeddings)

# Find best matches
for i, query in enumerate(queries):
    print(f"Query: {query}")
    print("Best matching passages:")
    
    # Get top 3 most similar passages
    top_indices = torch.topk(similarities[i], k=3).indices
    
    for j, idx in enumerate(top_indices):
        score = similarities[i][idx].item()
        print(f"  {j+1}. Score: {score:.4f} - {passages[idx]}")
    print("-" * 50)
```

## Advanced Retrieval System

```python
from sentence_transformers import SentenceTransformer, util
import numpy as np
from typing import List, Dict, Tuple

class BGERetrievalSystem:
    def __init__(self, model_name: str = 'BAAI/bge-base-en-v1.5'):
        self.model = SentenceTransformer(model_name)
        self.passages = []
        self.passage_embeddings = None
        
    def add_passages(self, passages: List[str]):
        """Add passages to the retrieval system"""
        self.passages = passages
        # Encode with instruction prefix
        instruction = "Represent this passage for searching relevant passages:"
        passages_with_instruction = [f"{instruction} {passage}" for passage in passages]
        self.passage_embeddings = self.model.encode(passages_with_instruction)
        
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for relevant passages"""
        if self.passage_embeddings is None:
            raise ValueError("No passages added to the system")
            
        # Encode query with instruction prefix
        instruction = "Represent this question for searching relevant passages:"
        query_with_instruction = f"{instruction} {query}"
        query_embedding = self.model.encode([query_with_instruction])
        
        # Compute similarities
        similarities = util.cos_sim(query_embedding, self.passage_embeddings)[0]
        
        # Get top results
        top_indices = torch.topk(similarities, k=min(top_k, len(self.passages))).indices
        
        results = []
        for idx in top_indices:
            results.append({
                'passage': self.passages[idx],
                'score': similarities[idx].item(),
                'index': idx.item()
            })
            
        return results

# Example usage
retrieval_system = BGERetrievalSystem()

# Add knowledge base
knowledge_base = [
    "Machine learning is a subset of artificial intelligence that enables computers to learn without being explicitly programmed.",
    "Deep learning uses artificial neural networks with multiple layers to model and understand complex patterns in data.",
    "Natural language processing (NLP) is a field of AI that focuses on the interaction between computers and human language.",
    "Computer vision is a field of AI that trains computers to interpret and understand visual information from the world.",
    "Reinforcement learning is a type of machine learning where agents learn to make decisions through trial and error.",
    "Supervised learning uses labeled training data to learn a mapping from inputs to outputs.",
    "Unsupervised learning finds hidden patterns in data without labeled examples.",
    "The weather forecast predicts sunny skies with temperatures reaching 75°F today."
]

retrieval_system.add_passages(knowledge_base)

# Search queries
queries = [
    "What is machine learning?",
    "How does deep learning work?",
    "What is the difference between supervised and unsupervised learning?",
    "Tell me about computer vision"
]

for query in queries:
    print(f"Query: {query}")
    results = retrieval_system.search(query, top_k=3)
    
    for i, result in enumerate(results):
        print(f"  {i+1}. Score: {result['score']:.4f}")
        print(f"     {result['passage']}")
    print("-" * 60)
```

## Performance Benchmarking

```python
from sentence_transformers import SentenceTransformer, util
import time
import numpy as np

model = SentenceTransformer('BAAI/bge-base-en-v1.5')

# Benchmark encoding speed
sentences = [
    "What is artificial intelligence?",
    "How does machine learning work?",
    "Explain deep learning concepts",
    "What are neural networks?",
    "Describe natural language processing"
] * 20  # 100 sentences total

# Time encoding
start_time = time.time()
embeddings = model.encode(sentences, batch_size=32, show_progress_bar=True)
end_time = time.time()

print(f"Encoded {len(sentences)} sentences in {end_time - start_time:.2f} seconds")
print(f"Average time per sentence: {(end_time - start_time) / len(sentences):.4f} seconds")
print(f"Embeddings shape: {embeddings.shape}")

# Benchmark similarity computation
start_time = time.time()
similarities = util.cos_sim(embeddings, embeddings)
end_time = time.time()

print(f"Computed similarity matrix in {end_time - start_time:.2f} seconds")
print(f"Similarity matrix shape: {similarities.shape}")
```

## Performance Characteristics

- **Speed**: Medium (good balance of speed and accuracy)
- **Memory**: Medium memory footprint
- **Accuracy**: Excellent for retrieval tasks
- **Best for**: Semantic search, question answering, information retrieval

## Use Cases

1. **Semantic Search**: Finding relevant documents based on meaning
2. **Question Answering**: Retrieving relevant context for answering questions
3. **Information Retrieval**: Building search engines and recommendation systems
4. **Document Similarity**: Finding similar documents in large corpora
5. **RAG Systems**: Retrieval-Augmented Generation applications

## Comparison with Other Models (September 2025)

| Model | Dimensions | MTEB Score | Speed | Retrieval Accuracy | Use Case |
|-------|------------|------------|-------|-------------------|----------|
| bge-base-en-v1.5 | 768 | 63.55 | Medium | Excellent | Retrieval tasks |
| bge-large-en-v1.5 | 1024 | 64.23 | Slow | Better | High-quality retrieval |
| bge-small-en-v1.5 | 384 | 62.17 | Fast | Good | Fast retrieval |
| all-MiniLM-L6-v2 | 384 | 58.80 | Fast | Good | General purpose |
| e5-base-v2 | 768 | 62.25 | Medium | Good | Retrieval tasks |
| OpenAI text-embedding-ada-002 | 1536 | 61.0 | API | Good | General purpose |

## Tips and Best Practices

1. **Use instruction prefixes** for better retrieval performance
2. **Normalize embeddings** for cosine similarity calculations
3. **Use appropriate batch sizes** for your hardware
4. **Consider model size** vs. accuracy trade-offs
5. **Preprocess text** consistently for better results

## Instruction Prefixes

For optimal performance, use these instruction prefixes:

- **For queries**: "Represent this question for searching relevant passages:"
- **For passages**: "Represent this passage for searching relevant passages:"

## Limitations

- English-only model
- Larger than some general-purpose models
- May require more computational resources
- Limited context length (512 tokens)

## Resources

- [Hugging Face Model Card](https://huggingface.co/BAAI/bge-base-en-v1.5)
- [BAAI GitHub Repository](https://github.com/FlagOpen/FlagEmbedding)
- [Model Paper](https://arxiv.org/abs/2309.07597)
- [LangChain Integration](https://python.langchain.com/docs/integrations/providers/baai/)
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)

## Recent Updates (September 2025)

- Model continues to maintain state-of-the-art performance on MTEB
- Active development and community support
- Integration with major frameworks like LangChain
- Deployment options available through Baseten and other platforms
- Strong performance in retrieval tasks with 54.29 score
- Excellent clustering performance with 46.08 score
- High pair classification accuracy with 87.12 score

