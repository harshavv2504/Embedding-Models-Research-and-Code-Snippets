# OpenAI text-similarity-davinci-001 (Legacy)

*Last Updated: September 16, 2025*

## Overview
The `text-similarity-davinci-001` model is a legacy OpenAI embedding model. It's part of the older generation of OpenAI embedding models and has been superseded by newer, more efficient models.

## Model Details
- **Model Type**: Legacy OpenAI Embedding Model
- **Dimensions**: 1024
- **Training Data**: Large-scale text datasets
- **Languages**: English (primary)
- **License**: Commercial (OpenAI API)
- **Organization**: OpenAI
- **Status**: Legacy (deprecated)
- **Recommendation**: Use `text-embedding-3-small` or `text-embedding-ada-002` instead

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
    model="text-similarity-davinci-001",
    input=text
)

embedding = np.array(response['data'][0]['embedding'])
print(f"Embedding shape: {embedding.shape}")
print(f"First 5 dimensions: {embedding[:5]}")
```

## Legacy Model Information

```python
import openai
import numpy as np

openai.api_key = "your-api-key-here"

# Note: This model is legacy and not recommended for new projects
# The following code is for educational purposes only

def demonstrate_legacy_model():
    """Demonstrate usage of legacy model"""
    texts = [
        "Machine learning is a subset of artificial intelligence",
        "Deep learning uses neural networks with multiple layers",
        "Natural language processing focuses on human language understanding"
    ]
    
    print("Legacy Model Demonstration:")
    print("=" * 40)
    print("WARNING: This model is deprecated. Use text-embedding-3-small instead.")
    print()
    
    for i, text in enumerate(texts):
        try:
            response = openai.Embedding.create(
                model="text-similarity-davinci-001",
                input=text
            )
            
            embedding = np.array(response['data'][0]['embedding'])
            print(f"Text {i+1}: {text}")
            print(f"Embedding shape: {embedding.shape}")
            print(f"First 5 dimensions: {embedding[:5]}")
            print("-" * 30)
            
        except Exception as e:
            print(f"Error processing text {i+1}: {e}")

# Run demonstration
demonstrate_legacy_model()
```

## Migration Recommendations

```python
def get_migration_recommendations():
    """Get recommendations for migrating from legacy models"""
    return {
        "current_model": "text-similarity-davinci-001",
        "recommended_replacement": "text-embedding-3-small",
        "reasons": [
            "Better performance and accuracy",
            "Lower cost per token",
            "More recent training data",
            "Better support and documentation",
            "Custom dimensions support"
        ],
        "migration_steps": [
            "1. Update your API calls to use 'text-embedding-3-small'",
            "2. Test your application with the new model",
            "3. Consider using custom dimensions for cost optimization",
            "4. Update your documentation and code comments",
            "5. Monitor performance and costs after migration"
        ],
        "cost_comparison": {
            "text-similarity-davinci-001": "$0.0001 per 1K tokens",
            "text-embedding-3-small": "$0.00002 per 1K tokens",
            "savings": "80% cost reduction"
        }
    }

# Display migration recommendations
recommendations = get_migration_recommendations()

print("Migration Recommendations:")
print("=" * 40)
print(f"Current Model: {recommendations['current_model']}")
print(f"Recommended Replacement: {recommendations['recommended_replacement']}")
print()

print("Reasons to Migrate:")
for reason in recommendations['reasons']:
    print(f"  • {reason}")
print()

print("Migration Steps:")
for step in recommendations['migration_steps']:
    print(f"  {step}")
print()

print("Cost Comparison:")
cost_info = recommendations['cost_comparison']
print(f"  {cost_info['text-similarity-davinci-001']}")
print(f"  {cost_info['text-embedding-3-small']}")
print(f"  Savings: {cost_info['savings']}")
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

