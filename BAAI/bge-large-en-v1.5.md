# BAAI/bge-large-en-v1.5

*Last Updated: September 16, 2025*

## Overview
The `bge-large-en-v1.5` model is the larger variant of BAAI's retrieval-optimized embedding models. It provides enhanced performance for retrieval tasks at the cost of increased computational requirements. This model is ideal for applications where accuracy is more important than speed. As of September 2025, it achieves the highest MTEB score of 64.23 across 56 tasks, making it one of the top-performing embedding models available.

## Model Details
- **Model Type**: Retrieval-optimized Sentence Transformer (Large)
- **Dimensions**: 1024
- **Base Model**: BERT-based architecture (larger)
- **Training Data**: Large-scale retrieval datasets using Retromae framework
- **Training Method**: Contrastive learning with hard negatives
- **Context Length**: 512 tokens
- **Languages**: English
- **License**: MIT License
- **Organization**: BAAI (Beijing Academy of Artificial Intelligence)
- **MTEB Score**: 64.23 (September 2025)

## Installation

```bash
pip install sentence-transformers
```

## Basic Usage

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# Load the model
model = SentenceTransformer('BAAI/bge-large-en-v1.5')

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

## High-Performance Retrieval System

```python
from sentence_transformers import SentenceTransformer, util
import torch
import time
from typing import List, Dict

class BGELargeRetrievalSystem:
    def __init__(self, model_name: str = 'BAAI/bge-large-en-v1.5'):
        self.model = SentenceTransformer(model_name)
        self.passages = []
        self.passage_embeddings = None
        
    def add_passages(self, passages: List[str], batch_size: int = 16):
        """Add passages to the retrieval system with optimized batching"""
        self.passages = passages
        
        print(f"Encoding {len(passages)} passages...")
        start_time = time.time()
        
        # Encode with instruction prefix and optimized batching
        instruction = "Represent this passage for searching relevant passages:"
        passages_with_instruction = [f"{instruction} {passage}" for passage in passages]
        
        self.passage_embeddings = self.model.encode(
            passages_with_instruction,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        end_time = time.time()
        print(f"Encoding completed in {end_time - start_time:.2f} seconds")
        
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for relevant passages with high accuracy"""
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

# Example usage with large knowledge base
retrieval_system = BGELargeRetrievalSystem()

# Large knowledge base for testing
knowledge_base = [
    "Machine learning is a subset of artificial intelligence that enables computers to learn without being explicitly programmed.",
    "Deep learning uses artificial neural networks with multiple layers to model and understand complex patterns in data.",
    "Natural language processing (NLP) is a field of AI that focuses on the interaction between computers and human language.",
    "Computer vision is a field of AI that trains computers to interpret and understand visual information from the world.",
    "Reinforcement learning is a type of machine learning where agents learn to make decisions through trial and error.",
    "Supervised learning uses labeled training data to learn a mapping from inputs to outputs.",
    "Unsupervised learning finds hidden patterns in data without labeled examples.",
    "Transfer learning allows models trained on one task to be adapted for related tasks.",
    "Ensemble methods combine multiple models to improve prediction accuracy.",
    "Feature engineering is the process of selecting and transforming variables for machine learning models.",
    "Cross-validation is a technique for assessing how well a model generalizes to new data.",
    "Overfitting occurs when a model learns the training data too well and performs poorly on new data.",
    "Regularization techniques help prevent overfitting in machine learning models.",
    "Gradient descent is an optimization algorithm used to minimize loss functions.",
    "Backpropagation is the algorithm used to train neural networks by computing gradients.",
    "Convolutional neural networks (CNNs) are particularly effective for image recognition tasks.",
    "Recurrent neural networks (RNNs) are designed to handle sequential data.",
    "Transformers have revolutionized natural language processing with their attention mechanisms.",
    "BERT is a transformer-based model that has achieved state-of-the-art results in many NLP tasks.",
    "GPT models are autoregressive language models that generate text one token at a time."
]

retrieval_system.add_passages(knowledge_base)

# Complex search queries
queries = [
    "What is the difference between supervised and unsupervised learning?",
    "How do neural networks learn from data?",
    "What are the advantages of transfer learning?",
    "Explain the concept of overfitting in machine learning",
    "How do transformers work in natural language processing?"
]

for query in queries:
    print(f"Query: {query}")
    results = retrieval_system.search(query, top_k=3)
    
    for i, result in enumerate(results):
        print(f"  {i+1}. Score: {result['score']:.4f}")
        print(f"     {result['passage']}")
    print("-" * 80)
```

## Advanced Retrieval with Reranking

```python
from sentence_transformers import SentenceTransformer, util
import torch
import numpy as np

model = SentenceTransformer('BAAI/bge-large-en-v1.5')

class AdvancedRetrievalSystem:
    def __init__(self):
        self.model = model
        self.passages = []
        self.passage_embeddings = None
        
    def add_passages(self, passages: List[str]):
        """Add passages with instruction prefix"""
        self.passages = passages
        instruction = "Represent this passage for searching relevant passages:"
        passages_with_instruction = [f"{instruction} {passage}" for passage in passages]
        self.passage_embeddings = self.model.encode(passages_with_instruction)
        
    def search_with_reranking(self, query: str, top_k: int = 10, rerank_k: int = 5) -> List[Dict]:
        """Search with initial retrieval and reranking"""
        if self.passage_embeddings is None:
            raise ValueError("No passages added to the system")
            
        # Initial retrieval
        instruction = "Represent this question for searching relevant passages:"
        query_with_instruction = f"{instruction} {query}"
        query_embedding = self.model.encode([query_with_instruction])
        
        # Get more candidates initially
        similarities = util.cos_sim(query_embedding, self.passage_embeddings)[0]
        top_indices = torch.topk(similarities, k=min(top_k, len(self.passages))).indices
        
        # Rerank using cross-encoder approach (simplified)
        candidates = []
        for idx in top_indices:
            candidates.append({
                'passage': self.passages[idx],
                'score': similarities[idx].item(),
                'index': idx.item()
            })
        
        # Sort by score and return top rerank_k
        candidates.sort(key=lambda x: x['score'], reverse=True)
        return candidates[:rerank_k]

# Example usage
advanced_system = AdvancedRetrievalSystem()

# Technical knowledge base
tech_knowledge = [
    "Machine learning algorithms can be categorized into supervised, unsupervised, and reinforcement learning.",
    "Supervised learning requires labeled training data to learn patterns and make predictions.",
    "Unsupervised learning finds hidden patterns in data without labeled examples.",
    "Reinforcement learning uses rewards and penalties to train agents to make optimal decisions.",
    "Deep learning is a subset of machine learning that uses neural networks with multiple layers.",
    "Neural networks are inspired by the structure and function of biological neural networks.",
    "Convolutional neural networks are particularly effective for image processing tasks.",
    "Recurrent neural networks are designed to handle sequential data like text and time series.",
    "Transformers use attention mechanisms to process sequences in parallel rather than sequentially.",
    "BERT (Bidirectional Encoder Representations from Transformers) reads text in both directions.",
    "GPT (Generative Pre-trained Transformer) models generate text autoregressively.",
    "Transfer learning allows pre-trained models to be fine-tuned for specific tasks.",
    "Fine-tuning involves training a pre-trained model on task-specific data.",
    "Data augmentation techniques increase the diversity of training data.",
    "Regularization techniques like dropout and weight decay prevent overfitting.",
    "Cross-validation helps assess model performance on unseen data.",
    "Feature engineering involves selecting and transforming input variables.",
    "Hyperparameter tuning optimizes model configuration for better performance.",
    "Ensemble methods combine multiple models to improve prediction accuracy.",
    "Model evaluation metrics include accuracy, precision, recall, and F1-score."
]

advanced_system.add_passages(tech_knowledge)

# Complex queries
complex_queries = [
    "How do I prevent overfitting in machine learning models?",
    "What are the differences between BERT and GPT models?",
    "How can I improve model performance with limited data?",
    "What are the best practices for training neural networks?",
    "How do attention mechanisms work in transformers?"
]

for query in complex_queries:
    print(f"Query: {query}")
    results = advanced_system.search_with_reranking(query, top_k=10, rerank_k=5)
    
    for i, result in enumerate(results):
        print(f"  {i+1}. Score: {result['score']:.4f}")
        print(f"     {result['passage']}")
    print("-" * 80)
```

## Performance Benchmarking

```python
from sentence_transformers import SentenceTransformer, util
import time
import numpy as np

model = SentenceTransformer('BAAI/bge-large-en-v1.5')

# Benchmark with different batch sizes
sentences = [
    "What is artificial intelligence?",
    "How does machine learning work?",
    "Explain deep learning concepts",
    "What are neural networks?",
    "Describe natural language processing"
] * 10  # 50 sentences total

batch_sizes = [1, 4, 8, 16, 32]

print("Performance Benchmarking:")
print("=" * 40)

for batch_size in batch_sizes:
    start_time = time.time()
    embeddings = model.encode(
        sentences, 
        batch_size=batch_size, 
        show_progress_bar=False,
        convert_to_numpy=True
    )
    end_time = time.time()
    
    time_per_sentence = (end_time - start_time) / len(sentences)
    print(f"Batch size {batch_size:2d}: {end_time - start_time:.2f}s total, {time_per_sentence:.4f}s per sentence")

print(f"\nEmbeddings shape: {embeddings.shape}")
print(f"Memory usage: {embeddings.nbytes / 1024 / 1024:.2f} MB")
```

## Performance Characteristics

- **Speed**: Slower than base model (higher accuracy trade-off)
- **Memory**: Higher memory footprint
- **Accuracy**: Excellent for retrieval tasks
- **Best for**: High-quality retrieval, production systems where accuracy is critical

## Use Cases

1. **High-Quality Semantic Search**: When accuracy is more important than speed
2. **Production RAG Systems**: Retrieval-Augmented Generation applications
3. **Question Answering**: Complex Q&A systems requiring high accuracy
4. **Document Retrieval**: Large-scale document search systems
5. **Research Applications**: Academic and research-oriented retrieval tasks

## Comparison with Other Models (September 2025)

| Model | Dimensions | MTEB Score | Speed | Retrieval Accuracy | Memory Usage |
|-------|------------|------------|-------|-------------------|--------------|
| bge-large-en-v1.5 | 1024 | 64.23 | Slow | Excellent | High |
| bge-base-en-v1.5 | 768 | 63.55 | Medium | Very Good | Medium |
| bge-small-en-v1.5 | 384 | 62.17 | Fast | Good | Low |
| e5-large-v2 | 1024 | 62.25 | Slow | Very Good | High |
| all-MiniLM-L6-v2 | 384 | 58.80 | Fast | Good | Low |
| OpenAI text-embedding-ada-002 | 1536 | 61.0 | API | Good | N/A |

## Tips and Best Practices

1. **Use appropriate batch sizes** based on your hardware (GPU memory)
2. **Use instruction prefixes** for optimal retrieval performance
3. **Consider model size** vs. accuracy trade-offs for your use case
4. **Use GPU acceleration** when available for better performance
5. **Implement caching** for frequently accessed embeddings

## Hardware Requirements

- **Minimum**: 8GB RAM, CPU-only
- **Recommended**: 16GB+ RAM, GPU with 8GB+ VRAM
- **Optimal**: 32GB+ RAM, GPU with 16GB+ VRAM

## Limitations

- English-only model
- High computational requirements
- Larger memory footprint
- Slower inference compared to smaller models
- Limited context length (512 tokens)

## Resources

- [Hugging Face Model Card](https://huggingface.co/BAAI/bge-large-en-v1.5)
- [BAAI GitHub Repository](https://github.com/FlagOpen/FlagEmbedding)
- [Model Paper](https://arxiv.org/abs/2309.07597)
- [LangChain Integration](https://python.langchain.com/docs/integrations/providers/baai/)
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard)

## Recent Updates (September 2025)

- Model continues to maintain the highest MTEB score of 64.23
- Active development and community support
- Integration with major frameworks like LangChain
- Deployment options available through Baseten and other platforms
- Strong performance in retrieval tasks with 54.29 score
- Excellent clustering performance with 46.08 score
- High pair classification accuracy with 87.12 score
- Outperforms OpenAI's text-embedding-ada-002 on MTEB benchmark

