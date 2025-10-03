# OpenAI text-embedding-3-small

*Last Updated: September 16, 2025*

## Overview
The `text-embedding-3-small` model is OpenAI's improved embedding model, introduced in January 2024. It offers significant improvements over text-embedding-ada-002 with better benchmark results and a lower price per token. As of September 2025, it remains one of the most cost-effective and widely used embedding models for production applications, supporting variable dimensionality for optimization based on specific application needs.

## Model Details
- **Model Type**: OpenAI Embedding Model (Improved)
- **Dimensions**: Variable (256, 512, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 7680, 8192, 10240, 12288, 15360, 16384)
- **Default Dimensions**: 1536
- **Training Data**: Large-scale text datasets
- **Context Length**: 8,192 tokens
- **Languages**: English (primary), supports multiple languages
- **License**: Commercial (OpenAI API)
- **Organization**: OpenAI
- **Status**: Current and widely used (September 2025)
- **Release Date**: January 2024

## Installation

```bash
pip install openai
```

## Basic Usage

```python
import openai
import numpy as np

# Set your API key
openai.api_key = "your-api-key-here"

# Single text embedding
text = "This is an example sentence for embedding."
response = openai.Embedding.create(
    model="text-embedding-3-small",
    input=text
)

embedding = np.array(response['data'][0]['embedding'])
print(f"Embedding shape: {embedding.shape}")
print(f"First 5 dimensions: {embedding[:5]}")
```

## Batch Processing with Dimensions Control

```python
import openai
import numpy as np

openai.api_key = "your-api-key-here"

# Multiple texts
texts = [
    "What is machine learning?",
    "How does artificial intelligence work?",
    "Explain deep learning concepts",
    "What are neural networks?",
    "Describe natural language processing"
]

# Process with custom dimensions (optional)
response = openai.Embedding.create(
    model="text-embedding-3-small",
    input=texts,
    dimensions=512  # Optional: reduce dimensions for cost savings
)

embeddings = [item['embedding'] for item in response['data']]
embeddings = np.array(embeddings)
print(f"Batch embeddings shape: {embeddings.shape}")
```

## Advanced Usage with Error Handling

```python
import openai
import numpy as np
import time
from typing import List, Optional

class OpenAIEmbedding3SmallClient:
    def __init__(self, api_key: str):
        openai.api_key = api_key
        self.model = "text-embedding-3-small"
    
    def get_embedding(self, text: str, dimensions: Optional[int] = None, max_retries: int = 3) -> Optional[np.ndarray]:
        """Get embedding for a single text with retry logic"""
        for attempt in range(max_retries):
            try:
                params = {
                    "model": self.model,
                    "input": text
                }
                if dimensions:
                    params["dimensions"] = dimensions
                
                response = openai.Embedding.create(**params)
                return np.array(response['data'][0]['embedding'])
            
            except openai.error.RateLimitError:
                print(f"Rate limit exceeded. Waiting before retry {attempt + 1}...")
                time.sleep(2 ** attempt)  # Exponential backoff
            
            except openai.error.APIError as e:
                print(f"API error: {e}")
                if attempt == max_retries - 1:
                    return None
                time.sleep(1)
            
            except Exception as e:
                print(f"Unexpected error: {e}")
                return None
        
        return None
    
    def get_embeddings_batch(self, texts: List[str], dimensions: Optional[int] = None, max_retries: int = 3) -> List[Optional[np.ndarray]]:
        """Get embeddings for multiple texts with retry logic"""
        embeddings = []
        
        for text in texts:
            embedding = self.get_embedding(text, dimensions, max_retries)
            embeddings.append(embedding)
        
        return embeddings

# Example usage
client = OpenAIEmbedding3SmallClient("your-api-key-here")

texts = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with multiple layers",
    "Natural language processing focuses on human language understanding"
]

# Get embeddings with default dimensions (1536)
embeddings_default = client.get_embeddings_batch(texts)

# Get embeddings with reduced dimensions (512) for cost savings
embeddings_reduced = client.get_embeddings_batch(texts, dimensions=512)

for i, (text, emb_default, emb_reduced) in enumerate(zip(texts, embeddings_default, embeddings_reduced)):
    if emb_default is not None and emb_reduced is not None:
        print(f"Text {i+1}: {text}")
        print(f"Default dimensions: {emb_default.shape}")
        print(f"Reduced dimensions: {emb_reduced.shape}")
        print(f"First 5 dimensions (default): {emb_default[:5]}")
        print(f"First 5 dimensions (reduced): {emb_reduced[:5]}")
    print("-" * 50)
```

## Cost-Optimized Semantic Search

```python
import openai
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple

class CostOptimizedSearchEngine:
    def __init__(self, api_key: str, dimensions: int = 512):
        openai.api_key = api_key
        self.model = "text-embedding-3-small"
        self.dimensions = dimensions
        self.documents = []
        self.embeddings = None
    
    def add_documents(self, documents: List[str]):
        """Add documents to the search engine with cost optimization"""
        self.documents = documents
        
        # Get embeddings for all documents with reduced dimensions
        embeddings = []
        for doc in documents:
            response = openai.Embedding.create(
                model=self.model,
                input=doc,
                dimensions=self.dimensions
            )
            embedding = np.array(response['data'][0]['embedding'])
            embeddings.append(embedding)
        
        self.embeddings = np.array(embeddings)
        print(f"Added {len(documents)} documents to search engine")
        print(f"Using {self.dimensions} dimensions for cost optimization")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for similar documents"""
        if self.embeddings is None:
            raise ValueError("No documents added to search engine")
        
        # Get query embedding with same dimensions
        response = openai.Embedding.create(
            model=self.model,
            input=query,
            dimensions=self.dimensions
        )
        query_embedding = np.array(response['data'][0]['embedding']).reshape(1, -1)
        
        # Calculate similarities
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                'document': self.documents[idx],
                'similarity': similarities[idx],
                'index': idx
            })
        
        return results

# Example usage
search_engine = CostOptimizedSearchEngine("your-api-key-here", dimensions=512)

# Add documents
documents = [
    "Machine learning is a subset of artificial intelligence that enables computers to learn without being explicitly programmed.",
    "Deep learning uses artificial neural networks with multiple layers to model and understand complex patterns in data.",
    "Natural language processing (NLP) is a field of AI that focuses on the interaction between computers and human language.",
    "Computer vision is a field of AI that trains computers to interpret and understand visual information from the world.",
    "Reinforcement learning is a type of machine learning where agents learn to make decisions through trial and error.",
    "The weather is nice today and I'm going for a walk in the park."
]

search_engine.add_documents(documents)

# Search queries
queries = [
    "What is machine learning?",
    "How does deep learning work?",
    "Tell me about computer vision",
    "What is the weather like?"
]

for query in queries:
    print(f"Query: {query}")
    results = search_engine.search(query, top_k=3)
    
    for i, result in enumerate(results):
        print(f"  {i+1}. Similarity: {result['similarity']:.4f}")
        print(f"     {result['document']}")
    print("-" * 60)
```

## Performance Comparison

```python
import openai
import numpy as np
import time
from typing import List, Dict

class EmbeddingPerformanceComparison:
    def __init__(self, api_key: str):
        openai.api_key = api_key
        self.models = {
            "text-embedding-3-small": "text-embedding-3-small",
            "text-embedding-ada-002": "text-embedding-ada-002"
        }
    
    def benchmark_model(self, model_name: str, texts: List[str], dimensions: int = None) -> Dict:
        """Benchmark a specific model"""
        model = self.models[model_name]
        
        start_time = time.time()
        
        # Get embeddings
        params = {
            "model": model,
            "input": texts
        }
        if dimensions:
            params["dimensions"] = dimensions
        
        response = openai.Embedding.create(**params)
        
        end_time = time.time()
        
        embeddings = [item['embedding'] for item in response['data']]
        embedding_dim = len(embeddings[0])
        
        return {
            "model": model_name,
            "dimensions": embedding_dim,
            "time": end_time - start_time,
            "texts_processed": len(texts),
            "time_per_text": (end_time - start_time) / len(texts),
            "embeddings": embeddings
        }
    
    def compare_models(self, texts: List[str]) -> Dict:
        """Compare different models"""
        results = {}
        
        for model_name in self.models.keys():
            print(f"Benchmarking {model_name}...")
            results[model_name] = self.benchmark_model(model_name, texts)
        
        # Compare with reduced dimensions for text-embedding-3-small
        print("Benchmarking text-embedding-3-small with reduced dimensions...")
        results["text-embedding-3-small-512"] = self.benchmark_model(
            "text-embedding-3-small", texts, dimensions=512
        )
        
        return results

# Example usage
comparison = EmbeddingPerformanceComparison("your-api-key-here")

texts = [
    "Machine learning is fascinating",
    "Deep learning uses neural networks",
    "Natural language processing is important",
    "Computer vision enables image understanding",
    "Reinforcement learning is about decision making"
]

results = comparison.compare_models(texts)

print("\nPerformance Comparison:")
print("=" * 60)
for model_name, result in results.items():
    print(f"Model: {model_name}")
    print(f"  Dimensions: {result['dimensions']}")
    print(f"  Total time: {result['time']:.2f} seconds")
    print(f"  Time per text: {result['time_per_text']:.4f} seconds")
    print(f"  Texts processed: {result['texts_processed']}")
    print("-" * 40)
```

## Cost Analysis

```python
import openai
from typing import List, Dict

class CostAnalyzer:
    def __init__(self, api_key: str):
        openai.api_key = api_key
        self.pricing = {
            "text-embedding-3-small": 0.00002,  # $0.02 per 1M tokens
            "text-embedding-ada-002": 0.0001,   # $0.10 per 1M tokens
        }
    
    def estimate_cost(self, texts: List[str], model: str, dimensions: int = None) -> Dict:
        """Estimate cost for embedding texts"""
        # Rough token estimation (1 token ≈ 4 characters)
        total_chars = sum(len(text) for text in texts)
        estimated_tokens = total_chars / 4
        
        # Get actual pricing
        price_per_1k_tokens = self.pricing.get(model, 0.0001)
        
        # Calculate cost
        cost = (estimated_tokens / 1000) * price_per_1k_tokens
        
        return {
            "model": model,
            "texts_count": len(texts),
            "estimated_tokens": estimated_tokens,
            "price_per_1k_tokens": price_per_1k_tokens,
            "estimated_cost": cost,
            "dimensions": dimensions
        }
    
    def compare_costs(self, texts: List[str]) -> Dict:
        """Compare costs across different models and configurations"""
        results = {}
        
        # text-embedding-3-small (default dimensions)
        results["text-embedding-3-small-1536"] = self.estimate_cost(
            texts, "text-embedding-3-small"
        )
        
        # text-embedding-3-small (reduced dimensions)
        results["text-embedding-3-small-512"] = self.estimate_cost(
            texts, "text-embedding-3-small", dimensions=512
        )
        
        # text-embedding-ada-002
        results["text-embedding-ada-002"] = self.estimate_cost(
            texts, "text-embedding-ada-002"
        )
        
        return results

# Example usage
analyzer = CostAnalyzer("your-api-key-here")

texts = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with multiple layers",
    "Natural language processing focuses on human language understanding",
    "Computer vision enables machines to interpret visual information",
    "Reinforcement learning is a type of machine learning where agents learn to make decisions through trial and error"
]

costs = analyzer.compare_costs(texts)

print("Cost Comparison:")
print("=" * 50)
for config, result in costs.items():
    print(f"Configuration: {config}")
    print(f"  Texts: {result['texts_count']}")
    print(f"  Estimated tokens: {result['estimated_tokens']:.0f}")
    print(f"  Price per 1K tokens: ${result['price_per_1k_tokens']:.5f}")
    print(f"  Estimated cost: ${result['estimated_cost']:.6f}")
    print("-" * 30)
```

## Performance Characteristics (September 2025)

- **Speed**: Fast (API-based)
- **Memory**: Low (embeddings stored locally)
- **Accuracy**: Excellent for most NLP tasks, outperforms text-embedding-ada-002
- **Cost**: Highly cost-effective at $0.02 per 1M tokens
- **Best for**: Production applications, cost-sensitive deployments, large-scale applications
- **Dimensionality Flexibility**: Supports 15 different dimension sizes for optimization

## Use Cases

1. **Semantic Search**: Finding relevant documents based on meaning
2. **Question Answering**: Retrieving relevant context for answering questions
3. **Text Classification**: As features for machine learning models
4. **Document Similarity**: Finding similar documents in large corpora
5. **RAG Systems**: Retrieval-Augmented Generation applications

## API Limits and Pricing (September 2025)

- **Rate Limits**: Varies by tier
- **Token Limits**: 8,192 tokens per request
- **Pricing**: $0.02 per 1M tokens (highly competitive pricing)
- **Batch Size**: Up to 2048 inputs per request
- **Custom Dimensions**: 256, 512, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 7680, 8192, 10240, 12288, 15360, 16384
- **Cost Advantage**: 5x cheaper than text-embedding-ada-002

## Tips and Best Practices

1. **Use reduced dimensions** for cost savings when appropriate
2. **Batch process** to reduce API calls and costs
3. **Implement caching** for frequently accessed embeddings
4. **Handle rate limits** with exponential backoff
5. **Monitor usage** to stay within API limits

## Advantages over text-embedding-ada-002

1. **Lower cost**: 5x cheaper per token
2. **Custom dimensions**: Can reduce dimensions for specific use cases
3. **Better performance**: Improved accuracy on many tasks
4. **Latest technology**: Uses OpenAI's most recent training techniques

## Limitations

- **API dependency**: Requires internet connection
- **Cost**: Still pay-per-use pricing model
- **Rate limits**: May be throttled under heavy usage
- **Privacy**: Text sent to OpenAI servers
- **Latency**: Network round-trip time

## Resources

- [OpenAI Embeddings Documentation](https://platform.openai.com/docs/guides/embeddings)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference/embeddings)
- [OpenAI Pricing](https://openai.com/pricing)

## Recent Updates and Status (September 2025)

- **Model Status**: Current and widely adopted in production systems
- **Performance**: Continues to outperform text-embedding-ada-002 in benchmarks
- **Cost Efficiency**: Remains one of the most cost-effective embedding models available
- **Dimensionality Flexibility**: Supports 15 different dimension sizes for various optimization needs
- **Production Usage**: Extensively used in semantic search, RAG systems, and large-scale applications
- **API Management**: Enhanced with improved API key permissions and usage tracking
- **Integration**: Available through Azure OpenAI Service with enterprise-level security features

