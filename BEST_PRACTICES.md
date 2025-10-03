# Embedding Models Best Practices

## Overview
This document provides best practices for using embedding models effectively, covering everything from model selection to deployment and maintenance.

## Model Selection Best Practices

### 1. Start Simple, Scale Up

```python
# Start with a simple, fast model
from sentence_transformers import SentenceTransformer

# Good starting point
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Test on your data first
test_texts = ["Your sample text 1", "Your sample text 2"]
embeddings = model.encode(test_texts)

# If accuracy is insufficient, consider upgrading
# model = SentenceTransformer('BAAI/bge-base-en-v1.5')
```

### 2. Choose Based on Use Case

```python
# For general purpose
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# For retrieval tasks
model = SentenceTransformer('BAAI/bge-base-en-v1.5')

# For multilingual
model = SentenceTransformer('sentence-transformers/distiluse-base-multilingual-cased-v2')

# For high accuracy (if cost allows)
import openai
openai.api_key = "your-key"
# Use text-embedding-3-small or text-embedding-3-large
```

### 3. Consider Cost vs. Performance Trade-offs

```python
# Cost-effective approach
def get_embeddings_cost_effective(texts):
    # Use free model for development
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    return model.encode(texts)

# High-performance approach
def get_embeddings_high_performance(texts):
    # Use paid model for production
    response = openai.Embedding.create(
        model="text-embedding-3-small",
        input=texts
    )
    return [item['embedding'] for item in response['data']]
```

## Performance Optimization

### 1. Batch Processing

```python
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Good: Batch processing
def process_texts_batch(texts, batch_size=32):
    embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_embeddings = model.encode(batch, show_progress_bar=True)
        embeddings.extend(batch_embeddings)
    return np.array(embeddings)

# Avoid: Processing one by one
def process_texts_individual(texts):
    embeddings = []
    for text in texts:
        embedding = model.encode([text])  # Inefficient
        embeddings.append(embedding[0])
    return np.array(embeddings)
```

### 2. Caching Strategies

```python
import hashlib
import pickle
import os
from typing import List, Optional

class EmbeddingCache:
    def __init__(self, cache_dir: str = "embedding_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def _get_cache_path(self, text: str) -> str:
        text_hash = hashlib.md5(text.encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{text_hash}.pkl")
    
    def get(self, text: str) -> Optional[np.ndarray]:
        cache_path = self._get_cache_path(text)
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        return None
    
    def set(self, text: str, embedding: np.ndarray):
        cache_path = self._get_cache_path(text)
        with open(cache_path, 'wb') as f:
            pickle.dump(embedding, f)

# Usage
cache = EmbeddingCache()
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def get_embedding_cached(text: str) -> np.ndarray:
    # Check cache first
    cached_embedding = cache.get(text)
    if cached_embedding is not None:
        return cached_embedding
    
    # Generate and cache
    embedding = model.encode([text])[0]
    cache.set(text, embedding)
    return embedding
```

### 3. GPU Acceleration

```python
import torch
from sentence_transformers import SentenceTransformer

# Check if GPU is available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Load model on GPU
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
model = model.to(device)

# Process texts
texts = ["Sample text 1", "Sample text 2"]
embeddings = model.encode(texts, device=device)
```

## Error Handling and Robustness

### 1. API Error Handling

```python
import openai
import time
from typing import List, Optional
import numpy as np

class RobustEmbeddingClient:
    def __init__(self, api_key: str, max_retries: int = 3):
        openai.api_key = api_key
        self.max_retries = max_retries
    
    def get_embedding_with_retry(self, text: str) -> Optional[np.ndarray]:
        for attempt in range(self.max_retries):
            try:
                response = openai.Embedding.create(
                    model="text-embedding-3-small",
                    input=text
                )
                return np.array(response['data'][0]['embedding'])
            
            except openai.error.RateLimitError:
                wait_time = 2 ** attempt
                print(f"Rate limit exceeded. Waiting {wait_time} seconds...")
                time.sleep(wait_time)
            
            except openai.error.APIError as e:
                print(f"API error: {e}")
                if attempt == self.max_retries - 1:
                    return None
                time.sleep(1)
            
            except Exception as e:
                print(f"Unexpected error: {e}")
                return None
        
        return None
```

### 2. Fallback Strategies

```python
from sentence_transformers import SentenceTransformer
import openai
from typing import List, Optional
import numpy as np

class EmbeddingService:
    def __init__(self, api_key: str = None):
        self.api_key = api_key
        self.fallback_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    
    def get_embedding(self, text: str) -> np.ndarray:
        # Try OpenAI API first
        if self.api_key:
            try:
                openai.api_key = self.api_key
                response = openai.Embedding.create(
                    model="text-embedding-3-small",
                    input=text
                )
                return np.array(response['data'][0]['embedding'])
            except Exception as e:
                print(f"OpenAI API failed: {e}. Using fallback model.")
        
        # Fallback to local model
        return self.fallback_model.encode([text])[0]
```

## Text Preprocessing Best Practices

### 1. Consistent Preprocessing

```python
import re
import string
from typing import List

def preprocess_text(text: str) -> str:
    """Standard text preprocessing for embeddings"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove special characters (optional)
    # text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    
    return text

def preprocess_texts(texts: List[str]) -> List[str]:
    """Preprocess a list of texts consistently"""
    return [preprocess_text(text) for text in texts]

# Usage
texts = ["Hello, World!", "How are you?", "I'm fine, thank you!"]
processed_texts = preprocess_texts(texts)
```

### 2. Handle Different Text Types

```python
def preprocess_for_embeddings(text: str, text_type: str = "general") -> str:
    """Preprocess text based on type"""
    if text_type == "code":
        # For code, preserve structure
        return text.strip()
    
    elif text_type == "document":
        # For documents, clean but preserve meaning
        text = re.sub(r'\n+', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    elif text_type == "query":
        # For queries, minimal preprocessing
        return text.strip()
    
    else:  # general
        return preprocess_text(text)
```

## Quality Assurance

### 1. Embedding Quality Testing

```python
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def test_embedding_quality(model, test_pairs):
    """Test embedding quality with known similar/dissimilar pairs"""
    similarities = []
    
    for text1, text2, expected_similarity in test_pairs:
        emb1 = model.encode([text1])[0]
        emb2 = model.encode([text2])[0]
        
        similarity = cosine_similarity([emb1], [emb2])[0][0]
        similarities.append((similarity, expected_similarity))
    
    return similarities

# Test data
test_pairs = [
    ("cat", "dog", 0.7),  # Similar
    ("cat", "car", 0.3),  # Dissimilar
    ("king", "queen", 0.8),  # Very similar
    ("king", "mountain", 0.2),  # Very dissimilar
]

# Test model
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
results = test_embedding_quality(model, test_pairs)

for (actual, expected) in results:
    print(f"Actual: {actual:.3f}, Expected: {expected:.3f}")
```

### 2. A/B Testing Framework

```python
import random
from typing import List, Dict, Any

class EmbeddingABTest:
    def __init__(self, model_a, model_b, test_ratio: float = 0.1):
        self.model_a = model_a
        self.model_b = model_b
        self.test_ratio = test_ratio
        self.results = {"model_a": [], "model_b": []}
    
    def get_embedding(self, text: str) -> np.ndarray:
        """Get embedding from A or B model based on test ratio"""
        if random.random() < self.test_ratio:
            embedding = self.model_b.encode([text])[0]
            self.results["model_b"].append(text)
            return embedding
        else:
            embedding = self.model_a.encode([text])[0]
            self.results["model_a"].append(text)
            return embedding
    
    def get_results(self) -> Dict[str, int]:
        """Get A/B test results"""
        return {
            "model_a_count": len(self.results["model_a"]),
            "model_b_count": len(self.results["model_b"])
        }
```

## Monitoring and Maintenance

### 1. Performance Monitoring

```python
import time
import logging
from typing import List, Dict
import numpy as np

class EmbeddingMonitor:
    def __init__(self):
        self.metrics = {
            "total_requests": 0,
            "total_time": 0,
            "errors": 0,
            "cache_hits": 0
        }
    
    def log_request(self, start_time: float, success: bool, cache_hit: bool = False):
        """Log a request for monitoring"""
        duration = time.time() - start_time
        
        self.metrics["total_requests"] += 1
        self.metrics["total_time"] += duration
        
        if not success:
            self.metrics["errors"] += 1
        
        if cache_hit:
            self.metrics["cache_hits"] += 1
    
    def get_stats(self) -> Dict[str, float]:
        """Get performance statistics"""
        if self.metrics["total_requests"] == 0:
            return {}
        
        return {
            "avg_time_per_request": self.metrics["total_time"] / self.metrics["total_requests"],
            "error_rate": self.metrics["errors"] / self.metrics["total_requests"],
            "cache_hit_rate": self.metrics["cache_hits"] / self.metrics["total_requests"]
        }

# Usage
monitor = EmbeddingMonitor()

def get_embedding_monitored(text: str) -> np.ndarray:
    start_time = time.time()
    try:
        embedding = model.encode([text])[0]
        monitor.log_request(start_time, success=True)
        return embedding
    except Exception as e:
        monitor.log_request(start_time, success=False)
        raise e
```

### 2. Model Updates and Versioning

```python
import json
import os
from datetime import datetime

class ModelVersionManager:
    def __init__(self, config_file: str = "model_config.json"):
        self.config_file = config_file
        self.load_config()
    
    def load_config(self):
        """Load model configuration"""
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r') as f:
                self.config = json.load(f)
        else:
            self.config = {
                "current_model": "sentence-transformers/all-MiniLM-L6-v2",
                "version_history": [],
                "last_updated": None
            }
    
    def save_config(self):
        """Save model configuration"""
        with open(self.config_file, 'w') as f:
            json.dump(self.config, f, indent=2)
    
    def update_model(self, new_model: str, reason: str = ""):
        """Update to a new model version"""
        old_model = self.config["current_model"]
        
        # Record the change
        self.config["version_history"].append({
            "old_model": old_model,
            "new_model": new_model,
            "reason": reason,
            "timestamp": datetime.now().isoformat()
        })
        
        self.config["current_model"] = new_model
        self.config["last_updated"] = datetime.now().isoformat()
        
        self.save_config()
        print(f"Model updated from {old_model} to {new_model}")
```

## Security Best Practices

### 1. API Key Management

```python
import os
from typing import Optional

class SecureAPIClient:
    def __init__(self):
        self.api_key = self._get_api_key()
    
    def _get_api_key(self) -> Optional[str]:
        """Safely get API key from environment"""
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            print("Warning: OPENAI_API_KEY not found in environment variables")
        return api_key
    
    def get_embedding(self, text: str) -> Optional[np.ndarray]:
        """Get embedding with secure API key handling"""
        if not self.api_key:
            print("No API key available")
            return None
        
        try:
            import openai
            openai.api_key = self.api_key
            response = openai.Embedding.create(
                model="text-embedding-3-small",
                input=text
            )
            return np.array(response['data'][0]['embedding'])
        except Exception as e:
            print(f"API error: {e}")
            return None
```

### 2. Data Privacy

```python
def sanitize_text(text: str) -> str:
    """Remove potentially sensitive information"""
    # Remove email addresses
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', '[EMAIL]', text)
    
    # Remove phone numbers
    text = re.sub(r'\b\d{3}-\d{3}-\d{4}\b', '[PHONE]', text)
    
    # Remove credit card numbers (basic pattern)
    text = re.sub(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b', '[CARD]', text)
    
    return text

# Usage
sensitive_text = "Contact me at john@example.com or call 555-123-4567"
sanitized_text = sanitize_text(sensitive_text)
print(sanitized_text)  # "Contact me at [EMAIL] or call [PHONE]"
```

## Conclusion

Following these best practices will help you:

1. **Choose the right model** for your use case
2. **Optimize performance** and reduce costs
3. **Handle errors gracefully** and maintain reliability
4. **Ensure quality** through testing and monitoring
5. **Maintain security** and privacy
6. **Scale effectively** as your needs grow

Remember to:
- Start simple and scale up as needed
- Test models on your specific data
- Monitor performance and costs
- Keep models and dependencies updated
- Implement proper error handling and fallbacks
- Follow security best practices

