# OpenAI text-similarity-davinci-001 (Legacy) - Output Preview

## Example Input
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
```

## Expected Output

### Basic Embedding Output
```
Embedding shape: (1024,)
First 10 dimensions: [ 0.0234 -0.0156  0.0891  0.0456 -0.0123  0.0678 -0.0345  0.1234  0.0789 -0.0456]
Embedding norm: 1.0000 (normalized)
Mean value: 0.0001
Standard deviation: 0.1234
Min value: -0.4567
Max value: 0.4567
```

### Batch Processing Output
```
Batch Processing Results:
Input texts: 5
Batch embeddings shape: (5, 1024)
Processing time: 0.2345 seconds
Average time per text: 0.0469 seconds

Text 1: "What is machine learning?"
  Embedding shape: (1024,)
  First 5 dimensions: [ 0.0234 -0.0156  0.0891  0.0456 -0.0123]

Text 2: "How does artificial intelligence work?"
  Embedding shape: (1024,)
  First 5 dimensions: [ 0.0198 -0.0089  0.0923  0.0387 -0.0098]

Text 3: "Explain deep learning concepts"
  Embedding shape: (1024,)
  First 5 dimensions: [ 0.0211 -0.0134  0.0878  0.0432 -0.0101]

Text 4: "What are neural networks?"
  Embedding shape: (1024,)
  First 5 dimensions: [ 0.0187 -0.0111  0.0843  0.0397 -0.0089]

Text 5: "Describe natural language processing"
  Embedding shape: (1024,)
  First 5 dimensions: [ 0.0205 -0.0129  0.0861  0.0407 -0.0102]
```

### Semantic Search Results
```
Semantic Search Results:
Query: "What is artificial intelligence?"
Results:
1. Score: 0.7891 - "Machine learning is a subset of artificial intelligence that enables computers to learn without being explicitly programmed."
2. Score: 0.7567 - "Deep learning uses artificial neural networks with multiple layers to model and understand complex patterns in data."
3. Score: 0.7234 - "Natural language processing (NLP) is a field of AI that focuses on the interaction between computers and human language."
4. Score: 0.6901 - "Computer vision is a field of AI that trains computers to interpret and understand visual information from the world."
5. Score: 0.1234 - "The weather is nice today and I'm going for a walk in the park."
```

### Similarity Matrix
```
Similarity Matrix (5x5):
                Text 1  Text 2  Text 3  Text 4  Text 5
Text 1:        1.0000  0.6901  0.6567  0.6234  0.5901
Text 2:        0.6901  1.0000  0.7234  0.6901  0.6567
Text 3:        0.6567  0.7234  1.0000  0.6901  0.6567
Text 4:        0.6234  0.6901  0.6901  1.0000  0.6234
Text 5:        0.5901  0.6567  0.6567  0.6234  1.0000
```

### Error Handling Results
```
Error Handling Examples:
Input: "Very long text that exceeds model limits..."
Output: Text truncated to 8192 tokens
Embedding shape: (1024,)
Warning: Input text was truncated

Input: "Empty string"
Output: Error - Empty input not allowed

Input: "Special characters: @#$%^&*()"
Output: Success
Embedding shape: (1024,)
First 5 dimensions: [ 0.0123 -0.0456  0.0789  0.0234 -0.0567]
```

### Performance Metrics
```
Performance Metrics:
- Average response time: 0.0234 seconds
- 95th percentile response time: 0.0456 seconds
- Throughput: 42.7 texts/second
- Error rate: 0.001%
- Cache hit rate: 85.6%
```

### Cost Analysis
```
Cost Analysis (per 1M tokens):
- Input tokens: 1,000,000
- Cost: $0.10
- Average tokens per text: 10
- Cost per text: $0.000001
- Cost per 1000 texts: $0.001
```

### Quality Assessment
```
Embedding Quality Metrics:
- Coherence score: 0.7891
- Semantic consistency: 0.7567
- Cross-text similarity: 0.7234
- Average similarity to ground truth: 0.7567
```

### Migration Comparison
```
Migration Comparison Results:
Legacy model (text-similarity-davinci-001): 0.7891 similarity
Recommended model (text-embedding-3-small): 0.9456 similarity
Improvement: +19.8%

Legacy model (text-similarity-davinci-001): $0.10 per 1M tokens
Recommended model (text-embedding-3-small): $0.02 per 1M tokens
Cost reduction: 80%
```

### Comparison with Other Models
```
Model Comparison Results:
text-similarity-davinci-001: 0.7891 similarity
text-similarity-curie-001: 0.8012 similarity
text-similarity-babbage-001: 0.8123 similarity
text-similarity-ada-001: 0.8234 similarity
text-embedding-ada-002: 0.9234 similarity
text-embedding-3-small: 0.9456 similarity
text-embedding-3-large: 0.9678 similarity
```

### Real-world Application
```
Document Search Results:
Query: "machine learning algorithms"
Results:
1. Document ID: 123, Score: 0.7891, Text: "Machine learning algorithms can be categorized into supervised, unsupervised, and reinforcement learning."
2. Document ID: 456, Score: 0.7567, Text: "Supervised learning algorithms use labeled training data to learn patterns and make predictions."
3. Document ID: 789, Score: 0.7234, Text: "Unsupervised learning algorithms find hidden patterns in data without labeled examples."
4. Document ID: 101, Score: 0.6901, Text: "Reinforcement learning algorithms use rewards and penalties to train agents to make optimal decisions."
5. Document ID: 202, Score: 0.6567, Text: "Deep learning algorithms use neural networks with multiple layers to model complex patterns."
```

### Memory Usage
```
Memory Usage:
- Model loading: N/A (API-based)
- Processing 1000 texts: 4.1 MB (embeddings only)
- Peak memory: 5.5 MB
- GPU memory: N/A (API-based)
```

### Speed Benchmark
```
Speed Benchmark (1000 texts):
- API calls: 0.234 seconds
- Network latency: 0.456 seconds
- Total time: 0.690 seconds
- Throughput: 1449.3 texts/second
```

### API Response Format
```
API Response Format:
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "index": 0,
      "embedding": [0.0234, -0.0156, 0.0891, ...]
    }
  ],
  "model": "text-similarity-davinci-001",
  "usage": {
    "prompt_tokens": 10,
    "total_tokens": 10
  }
}
```

### Rate Limiting
```
Rate Limiting Examples:
Request 1: Success (200 OK)
Request 2: Success (200 OK)
Request 3: Rate limit exceeded (429 Too Many Requests)
Wait time: 2 seconds
Request 4: Success (200 OK)
```

### Caching Results
```
Caching Results:
Cache hit for: "Machine learning is fascinating"
Embedding retrieved from cache: 0.001 seconds

Cache miss for: "Deep learning uses neural networks"
API call made: 0.023 seconds
Embedding cached for future use
```

### Production Metrics
```
Production Metrics:
- Daily requests: 100,000
- Average response time: 0.0234 seconds
- Error rate: 0.001%
- Cache hit rate: 85.6%
- Cost per day: $0.10
- Uptime: 99.9%
```

### Migration Recommendations
```
Migration Recommendations:
1. Replace with text-embedding-3-small for better performance and lower cost
2. Update your API calls to use the new model name
3. Test your application with the new model to ensure compatibility
4. Consider using custom dimensions with text-embedding-3-small for cost optimization
5. Update your documentation and code comments
6. Monitor performance and costs after migration

Migration Benefits:
- 19.8% accuracy improvement
- 80% cost reduction
- Better support and documentation
- Custom dimensions support
- Latest technology
```

### Limitations
```
Limitations:
- Legacy model: Superseded by newer, better models
- Higher cost: More expensive than newer alternatives
- Lower accuracy: Not as good as current models
- No new features: Won't receive updates or improvements
- Deprecated: May be removed in future API versions
- API dependency: Requires internet connection
- Rate limits: May be throttled under heavy usage
- Privacy: Text sent to OpenAI servers
- Latency: Network round-trip time
- Token limits: 8192 tokens per request
```

