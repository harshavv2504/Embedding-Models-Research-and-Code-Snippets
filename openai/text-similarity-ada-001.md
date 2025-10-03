# OpenAI text-similarity-ada-001 (Legacy)

*Last Updated: September 16, 2025*

## Overview
The `text-similarity-ada-001` model is a legacy OpenAI embedding model. As of September 2025, this model is considered deprecated and has been superseded by newer, more efficient models like `text-embedding-3-small` and `text-embedding-3-large`. While it may still be available for legacy applications, it is not recommended for new projects and should be migrated to newer models.

## Model Details
- **Model Type**: Legacy OpenAI Embedding Model (Deprecated)
- **Dimensions**: 1024
- **Training Data**: Large-scale text datasets
- **Context Length**: Limited (older model)
- **Languages**: English (primary)
- **License**: Commercial (OpenAI API)
- **Organization**: OpenAI
- **Status**: Deprecated - Not recommended for new projects (September 2025)
- **Recommendation**: Use `text-embedding-3-small` (5x cheaper) or `text-embedding-3-large` (higher accuracy) instead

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
    model="text-similarity-ada-001",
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

# Process in batches
batch_size = 100
embeddings = []

for i in range(0, len(texts), batch_size):
    batch = texts[i:i + batch_size]
    
    response = openai.Embedding.create(
        model="text-similarity-ada-001",
        input=batch
    )
    
    batch_embeddings = [item['embedding'] for item in response['data']]
    embeddings.extend(batch_embeddings)

embeddings = np.array(embeddings)
print(f"Batch embeddings shape: {embeddings.shape}")
```

## Legacy Model Comparison

```python
import openai
import numpy as np
import time
from typing import List, Dict

class LegacyModelComparison:
    def __init__(self, api_key: str):
        openai.api_key = api_key
        self.models = {
            "text-similarity-ada-001": "text-similarity-ada-001",
            "text-embedding-ada-002": "text-embedding-ada-002",
            "text-embedding-3-small": "text-embedding-3-small"
        }
    
    def benchmark_model(self, model_name: str, texts: List[str]) -> Dict:
        """Benchmark a specific model"""
        model = self.models[model_name]
        
        start_time = time.time()
        
        # Get embeddings
        response = openai.Embedding.create(
            model=model,
            input=texts
        )
        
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
        """Compare legacy and current models"""
        results = {}
        
        for model_name in self.models.keys():
            print(f"Benchmarking {model_name}...")
            results[model_name] = self.benchmark_model(model_name, texts)
        
        return results

# Example usage
comparison = LegacyModelComparison("your-api-key-here")

texts = [
    "Machine learning is fascinating",
    "Deep learning uses neural networks",
    "Natural language processing is important",
    "Computer vision enables image understanding",
    "Reinforcement learning is about decision making"
]

results = comparison.compare_models(texts)

print("\nModel Comparison:")
print("=" * 60)
for model_name, result in results.items():
    print(f"Model: {model_name}")
    print(f"  Dimensions: {result['dimensions']}")
    print(f"  Total time: {result['time']:.2f} seconds")
    print(f"  Time per text: {result['time_per_text']:.4f} seconds")
    print(f"  Texts processed: {result['texts_processed']}")
    print("-" * 40)
```

## Migration Guide

```python
import openai
import numpy as np
from typing import List, Dict

class ModelMigrationHelper:
    def __init__(self, api_key: str):
        openai.api_key = api_key
        self.legacy_model = "text-similarity-ada-001"
        self.recommended_model = "text-embedding-3-small"
    
    def compare_embeddings(self, texts: List[str]) -> Dict:
        """Compare embeddings from legacy and recommended models"""
        results = {}
        
        # Get embeddings from legacy model
        print("Getting embeddings from legacy model...")
        legacy_response = openai.Embedding.create(
            model=self.legacy_model,
            input=texts
        )
        legacy_embeddings = [item['embedding'] for item in legacy_response['data']]
        
        # Get embeddings from recommended model
        print("Getting embeddings from recommended model...")
        recommended_response = openai.Embedding.create(
            model=self.recommended_model,
            input=texts
        )
        recommended_embeddings = [item['embedding'] for item in recommended_response['data']]
        
        # Calculate similarities
        from sklearn.metrics.pairwise import cosine_similarity
        
        similarities = []
        for i in range(len(texts)):
            legacy_emb = np.array(legacy_embeddings[i]).reshape(1, -1)
            recommended_emb = np.array(recommended_embeddings[i]).reshape(1, -1)
            
            # Calculate cosine similarity
            similarity = cosine_similarity(legacy_emb, recommended_emb)[0][0]
            similarities.append(similarity)
        
        results = {
            "legacy_embeddings": legacy_embeddings,
            "recommended_embeddings": recommended_embeddings,
            "similarities": similarities,
            "average_similarity": np.mean(similarities)
        }
        
        return results
    
    def migration_recommendations(self) -> List[str]:
        """Get migration recommendations"""
        return [
            "Replace text-similarity-ada-001 with text-embedding-3-small for better performance and lower cost",
            "Update your code to use the new model name",
            "Consider using custom dimensions with text-embedding-3-small for cost optimization",
            "Test your application with the new model to ensure compatibility",
            "Update your documentation and API calls"
        ]

# Example usage
migration_helper = ModelMigrationHelper("your-api-key-here")

texts = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with multiple layers",
    "Natural language processing focuses on human language understanding"
]

# Compare embeddings
comparison_results = migration_helper.compare_embeddings(texts)

print("Embedding Comparison Results:")
print("=" * 40)
for i, (text, similarity) in enumerate(zip(texts, comparison_results['similarities'])):
    print(f"Text {i+1}: {text}")
    print(f"Similarity: {similarity:.4f}")
    print("-" * 30)

print(f"Average similarity: {comparison_results['average_similarity']:.4f}")

# Get migration recommendations
recommendations = migration_helper.migration_recommendations()
print("\nMigration Recommendations:")
print("=" * 30)
for i, rec in enumerate(recommendations, 1):
    print(f"{i}. {rec}")
```

## Performance Characteristics

- **Speed**: Fast (API-based)
- **Memory**: Medium (1024 dimensions)
- **Accuracy**: Good (but superseded by newer models)
- **Cost**: Higher than newer models
- **Best for**: Legacy applications, backward compatibility

## Use Cases

1. **Legacy Applications**: Existing systems that haven't been migrated
2. **Backward Compatibility**: Maintaining compatibility with old code
3. **Comparison Studies**: Research comparing different embedding models
4. **Migration Testing**: Testing new models against legacy implementations

## API Limits and Pricing

- **Rate Limits**: Varies by tier
- **Token Limits**: 8192 tokens per request
- **Pricing**: $0.0001 per 1K tokens (as of 2024)
- **Batch Size**: Up to 2048 inputs per request

## Migration Recommendations

1. **Replace with text-embedding-3-small**: Better performance and lower cost
2. **Update API calls**: Change model name in your code
3. **Test compatibility**: Ensure your application works with the new model
4. **Consider custom dimensions**: Use reduced dimensions for cost savings
5. **Update documentation**: Reflect the new model in your docs

## Limitations

- **Legacy model**: Superseded by newer, better models
- **Higher cost**: More expensive than newer alternatives
- **Lower accuracy**: Not as good as current models
- **No new features**: Won't receive updates or improvements
- **Deprecated**: May be removed in future API versions

## Resources

- [OpenAI Embeddings Documentation](https://platform.openai.com/docs/guides/embeddings)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference/embeddings)
- [OpenAI Pricing](https://openai.com/pricing)
- [Migration Guide](https://platform.openai.com/docs/guides/embeddings/migration-guide)

