# OpenAI text-embedding-ada-002

*Last Updated: September 16, 2025*

## Overview
The `text-embedding-ada-002` model is OpenAI's embedding model that unified capabilities of previous models into a single, efficient model. While it has been surpassed by the text-embedding-3 series in performance, it remains a cost-effective option for various embedding tasks. As of September 2025, it continues to be widely used in production applications, though newer models offer better performance and cost efficiency.

## Model Details
- **Model Type**: OpenAI Embedding Model
- **Dimensions**: 1536
- **Training Data**: Large-scale text datasets
- **Context Length**: 8,192 tokens
- **Languages**: English (primary), supports multiple languages
- **License**: Commercial (OpenAI API)
- **Organization**: OpenAI
- **Status**: Still available, surpassed by text-embedding-3 series (September 2025)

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
    model="text-embedding-ada-002",
    input=text
)

embedding = np.array(response['data'][0]['embedding'])
print(f"Embedding shape: {embedding.shape}")
print(f"First 5 dimensions: {embedding[:5]}")
```

## Batch Processing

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

# Process in batches (OpenAI supports up to 2048 inputs per request)
batch_size = 100
embeddings = []

for i in range(0, len(texts), batch_size):
    batch = texts[i:i + batch_size]
    
    response = openai.Embedding.create(
        model="text-embedding-ada-002",
        input=batch
    )
    
    batch_embeddings = [item['embedding'] for item in response['data']]
    embeddings.extend(batch_embeddings)

embeddings = np.array(embeddings)
print(f"Batch embeddings shape: {embeddings.shape}")
```

## Advanced Usage with Error Handling

```python
import openai
import numpy as np
import time
from typing import List, Optional

class OpenAIEmbeddingClient:
    def __init__(self, api_key: str):
        openai.api_key = api_key
        self.model = "text-embedding-ada-002"
    
    def get_embedding(self, text: str, max_retries: int = 3) -> Optional[np.ndarray]:
        """Get embedding for a single text with retry logic"""
        for attempt in range(max_retries):
            try:
                response = openai.Embedding.create(
                    model=self.model,
                    input=text
                )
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
    
    def get_embeddings_batch(self, texts: List[str], max_retries: int = 3) -> List[Optional[np.ndarray]]:
        """Get embeddings for multiple texts with retry logic"""
        embeddings = []
        
        for text in texts:
            embedding = self.get_embedding(text, max_retries)
            embeddings.append(embedding)
        
        return embeddings

# Example usage
client = OpenAIEmbeddingClient("your-api-key-here")

texts = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with multiple layers",
    "Natural language processing focuses on human language understanding"
]

embeddings = client.get_embeddings_batch(texts)

for i, (text, embedding) in enumerate(zip(texts, embeddings)):
    if embedding is not None:
        print(f"Text {i+1}: {text}")
        print(f"Embedding shape: {embedding.shape}")
        print(f"First 5 dimensions: {embedding[:5]}")
    else:
        print(f"Failed to get embedding for text {i+1}")
    print("-" * 50)
```

## Semantic Search Implementation

```python
import openai
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple

class SemanticSearchEngine:
    def __init__(self, api_key: str):
        openai.api_key = api_key
        self.model = "text-embedding-ada-002"
        self.documents = []
        self.embeddings = None
    
    def add_documents(self, documents: List[str]):
        """Add documents to the search engine"""
        self.documents = documents
        
        # Get embeddings for all documents
        embeddings = []
        for doc in documents:
            response = openai.Embedding.create(
                model=self.model,
                input=doc
            )
            embedding = np.array(response['data'][0]['embedding'])
            embeddings.append(embedding)
        
        self.embeddings = np.array(embeddings)
        print(f"Added {len(documents)} documents to search engine")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search for similar documents"""
        if self.embeddings is None:
            raise ValueError("No documents added to search engine")
        
        # Get query embedding
        response = openai.Embedding.create(
            model=self.model,
            input=query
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
search_engine = SemanticSearchEngine("your-api-key-here")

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

## Cost Optimization

```python
import openai
import numpy as np
from typing import List, Dict
import json

class CostOptimizedEmbeddingClient:
    def __init__(self, api_key: str):
        openai.api_key = api_key
        self.model = "text-embedding-ada-002"
        self.embedding_cache = {}  # Simple in-memory cache
    
    def get_embedding_cached(self, text: str) -> np.ndarray:
        """Get embedding with caching to reduce API calls"""
        # Simple hash-based caching
        text_hash = hash(text)
        
        if text_hash in self.embedding_cache:
            print(f"Cache hit for: {text[:50]}...")
            return self.embedding_cache[text_hash]
        
        # Get embedding from API
        response = openai.Embedding.create(
            model=self.model,
            input=text
        )
        
        embedding = np.array(response['data'][0]['embedding'])
        
        # Cache the result
        self.embedding_cache[text_hash] = embedding
        print(f"API call for: {text[:50]}...")
        
        return embedding
    
    def get_embeddings_batch_optimized(self, texts: List[str]) -> List[np.ndarray]:
        """Get embeddings with batch optimization and caching"""
        embeddings = []
        texts_to_fetch = []
        text_indices = []
        
        # Check cache first
        for i, text in enumerate(texts):
            text_hash = hash(text)
            if text_hash in self.embedding_cache:
                embeddings.append(self.embedding_cache[text_hash])
            else:
                texts_to_fetch.append(text)
                text_indices.append(i)
                embeddings.append(None)  # Placeholder
        
        # Fetch missing embeddings in batches
        if texts_to_fetch:
            batch_size = 100  # OpenAI's recommended batch size
            for i in range(0, len(texts_to_fetch), batch_size):
                batch = texts_to_fetch[i:i + batch_size]
                batch_indices = text_indices[i:i + batch_size]
                
                response = openai.Embedding.create(
                    model=self.model,
                    input=batch
                )
                
                for j, item in enumerate(response['data']):
                    embedding = np.array(item['embedding'])
                    original_index = batch_indices[j]
                    embeddings[original_index] = embedding
                    
                    # Cache the result
                    text_hash = hash(batch[j])
                    self.embedding_cache[text_hash] = embedding
        
        return embeddings
    
    def save_cache(self, filename: str):
        """Save cache to file"""
        cache_data = {}
        for text_hash, embedding in self.embedding_cache.items():
            cache_data[str(text_hash)] = embedding.tolist()
        
        with open(filename, 'w') as f:
            json.dump(cache_data, f)
        print(f"Cache saved to {filename}")
    
    def load_cache(self, filename: str):
        """Load cache from file"""
        try:
            with open(filename, 'r') as f:
                cache_data = json.load(f)
            
            for text_hash_str, embedding_list in cache_data.items():
                self.embedding_cache[int(text_hash_str)] = np.array(embedding_list)
            
            print(f"Cache loaded from {filename}")
        except FileNotFoundError:
            print(f"Cache file {filename} not found")

# Example usage
client = CostOptimizedEmbeddingClient("your-api-key-here")

texts = [
    "Machine learning is fascinating",
    "Deep learning uses neural networks",
    "Natural language processing is important",
    "Machine learning is fascinating",  # Duplicate - will use cache
    "Computer vision enables image understanding"
]

embeddings = client.get_embeddings_batch_optimized(texts)

for i, (text, embedding) in enumerate(zip(texts, embeddings)):
    print(f"Text {i+1}: {text}")
    print(f"Embedding shape: {embedding.shape}")
    print("-" * 30)

# Save cache for future use
client.save_cache("embedding_cache.json")
```

## Performance Characteristics (September 2025)

- **Speed**: Fast (API-based)
- **Memory**: Low (embeddings stored locally)
- **Accuracy**: Good for most NLP tasks, surpassed by text-embedding-3 series
- **Best for**: Cost-effective production applications, legacy systems
- **Comparison**: Outperformed by text-embedding-3-small and text-embedding-3-large

## Use Cases

1. **Semantic Search**: Finding relevant documents based on meaning
2. **Question Answering**: Retrieving relevant context for answering questions
3. **Text Classification**: As features for machine learning models
4. **Document Similarity**: Finding similar documents in large corpora
5. **RAG Systems**: Retrieval-Augmented Generation applications

## API Limits and Pricing (September 2025)

- **Rate Limits**: Varies by tier
- **Token Limits**: 8,192 tokens per request
- **Pricing**: $0.0001 per 1K tokens (still competitive pricing)
- **Batch Size**: Up to 2048 inputs per request
- **Cost Comparison**: More expensive than text-embedding-3-small ($0.02 per million tokens)

## Tips and Best Practices

1. **Use batch processing** to reduce API calls and costs
2. **Implement caching** for frequently accessed embeddings
3. **Handle rate limits** with exponential backoff
4. **Monitor usage** to stay within API limits
5. **Use appropriate text preprocessing** for better results

## Limitations

- **API dependency**: Requires internet connection
- **Cost**: Pay-per-use pricing model
- **Rate limits**: May be throttled under heavy usage
- **Privacy**: Text sent to OpenAI servers
- **Latency**: Network round-trip time

## Resources

- [OpenAI Embeddings Documentation](https://platform.openai.com/docs/guides/embeddings)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference/embeddings)
- [OpenAI Pricing](https://openai.com/pricing)

## Recent Updates and Status (September 2025)

- **Model Status**: Still available and widely used, though surpassed by newer text-embedding-3 series
- **Performance**: Outperformed by text-embedding-3-small and text-embedding-3-large in benchmarks
- **Cost Efficiency**: Newer models offer better performance at lower costs
- **Legacy Support**: Continues to be supported for existing applications
- **Migration Recommendation**: Consider upgrading to text-embedding-3-small for better performance and cost efficiency
- **Production Usage**: Still widely used in production systems due to stability and familiarity

