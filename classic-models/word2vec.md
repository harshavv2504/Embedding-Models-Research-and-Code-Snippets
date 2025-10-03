# Word2Vec

*Last Updated: September 16, 2025*

## Overview
Word2Vec is a classic word embedding model developed by Google. It learns dense vector representations of words by predicting words in their local context. Word2Vec comes in two architectures: Continuous Bag of Words (CBOW) and Skip-gram. As of September 2025, Word2Vec remains a foundational model in NLP, though recent studies have compared its performance against modern Large Language Models (LLMs), showing that while LLMs cluster semantically related words more tightly, Word2Vec still effectively captures certain semantic relationships and serves as an important baseline for word representation tasks.

## Model Details
- **Model Type**: Word-level embeddings (static)
- **Dimensions**: 300 (standard)
- **Training Method**: CBOW or Skip-gram
- **Training Data**: Google News, Wikipedia, custom corpora
- **Languages**: Primarily English, multilingual versions available
- **License**: Apache 2.0
- **Organization**: Google
- **Status**: Foundational model, still widely used as baseline (September 2025)

## Installation

```bash
# Using gensim (recommended)
pip install gensim

# For training custom models
pip install gensim[word2vec]
```

## Basic Usage with Gensim

```python
import gensim.downloader as api
import numpy as np

# Load pre-trained Word2Vec model
model = api.load("word2vec-google-news-300")

# Get word embedding
word = "computer"
embedding = model[word]
print(f"Word: {word}")
print(f"Embedding shape: {embedding.shape}")
print(f"First 5 dimensions: {embedding[:5]}")

# Check if word exists in vocabulary
if word in model:
    print(f"Word '{word}' found in vocabulary")
else:
    print(f"Word '{word}' not found in vocabulary")
```

## Word Similarity and Analogies

```python
import gensim.downloader as api

model = api.load("word2vec-google-news-300")

# Find most similar words
word = "king"
similar_words = model.most_similar(word, topn=5)
print(f"Words similar to '{word}':")
for word_sim, score in similar_words:
    print(f"  {word_sim}: {score:.4f}")

# Word analogies
print("\nWord Analogies:")
analogies = [
    ("king", "queen", "man"),  # king - man + woman = queen
    ("paris", "france", "london"),  # paris - france + england = london
    ("good", "better", "bad"),  # good - better + worse = bad
    ("walking", "walked", "running"),  # walking - walk + run = running
]

for word1, word2, word3 in analogies:
    try:
        result = model.most_similar(positive=[word2, word3], negative=[word1], topn=1)
        predicted_word = result[0][0]
        similarity = result[0][1]
        print(f"{word1} - {word2} + {word3} = {predicted_word} (similarity: {similarity:.4f})")
    except KeyError as e:
        print(f"Word not found in vocabulary: {e}")
```

## Advanced Word Operations

```python
import gensim.downloader as api
import numpy as np

model = api.load("word2vec-google-news-300")

# Word arithmetic
def word_arithmetic(model, positive_words, negative_words, topn=5):
    """Perform word arithmetic operations"""
    try:
        results = model.most_similar(positive=positive_words, negative=negative_words, topn=topn)
        return results
    except KeyError as e:
        print(f"Word not found: {e}")
        return []

# Examples
print("Word Arithmetic Examples:")
print("=" * 40)

# king - man + woman = ?
result = word_arithmetic(model, ["king", "woman"], ["man"])
if result:
    print("king - man + woman = ?")
    for word, score in result:
        print(f"  {word}: {score:.4f}")

# paris - france + italy = ?
result = word_arithmetic(model, ["paris", "italy"], ["france"])
if result:
    print("\nparis - france + italy = ?")
    for word, score in result:
        print(f"  {word}: {score:.4f}")

# Calculate similarity between words
def calculate_similarity(model, word1, word2):
    """Calculate cosine similarity between two words"""
    try:
        return model.similarity(word1, word2)
    except KeyError as e:
        print(f"Word not found: {e}")
        return None

# Similarity examples
similarity_pairs = [
    ("cat", "dog"),
    ("car", "automobile"),
    ("happy", "sad"),
    ("computer", "laptop"),
    ("ocean", "mountain"),
    ("king", "queen"),
    ("man", "woman")
]

print("\nWord Similarities:")
print("=" * 30)
for word1, word2 in similarity_pairs:
    sim = calculate_similarity(model, word1, word2)
    if sim is not None:
        print(f"{word1} - {word2}: {sim:.4f}")
```

## Training Custom Word2Vec Model

```python
from gensim.models import Word2Vec
from gensim.models.word2vec import LineSentence
import nltk
from nltk.corpus import brown
import re

# Download required NLTK data
nltk.download('brown')

def preprocess_text(text):
    """Simple text preprocessing"""
    # Convert to lowercase and remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    return text.split()

# Prepare training data
print("Preparing training data...")
sentences = []
for sentence in brown.sents():
    processed_sentence = preprocess_text(' '.join(sentence))
    if len(processed_sentence) > 1:  # Skip single word sentences
        sentences.append(processed_sentence)

print(f"Number of sentences: {len(sentences)}")
print(f"Sample sentence: {sentences[0]}")

# Train Word2Vec model
print("\nTraining Word2Vec model...")
model = Word2Vec(
    sentences=sentences,
    vector_size=100,        # Embedding dimension
    window=5,               # Context window size
    min_count=5,            # Minimum word frequency
    workers=4,              # Number of worker threads
    sg=1,                   # Skip-gram (1) or CBOW (0)
    epochs=10               # Number of training epochs
)

# Save the model
model.save("custom_word2vec.model")
print("Model saved as 'custom_word2vec.model'")

# Test the trained model
print("\nTesting trained model:")
test_words = ["computer", "machine", "learning", "artificial", "intelligence"]

for word in test_words:
    if word in model.wv:
        similar_words = model.wv.most_similar(word, topn=3)
        print(f"Words similar to '{word}':")
        for sim_word, score in similar_words:
            print(f"  {sim_word}: {score:.4f}")
    else:
        print(f"'{word}' not found in vocabulary")
    print()
```

## Document Embedding from Word Embeddings

```python
import gensim.downloader as api
import numpy as np
from collections import Counter
import re

model = api.load("word2vec-google-news-300")

def preprocess_text(text):
    """Simple text preprocessing"""
    # Convert to lowercase and remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    return text.split()

def get_document_embedding(model, text, method='average'):
    """Get document embedding from word embeddings"""
    words = preprocess_text(text)
    
    # Filter words that exist in the model
    valid_words = [word for word in words if word in model]
    
    if not valid_words:
        return None
    
    if method == 'average':
        # Average of word embeddings
        embeddings = [model[word] for word in valid_words]
        return np.mean(embeddings, axis=0)
    
    elif method == 'weighted_average':
        # Weighted average by word frequency
        word_counts = Counter(valid_words)
        total_words = len(valid_words)
        
        weighted_embedding = np.zeros(model.vector_size)
        for word, count in word_counts.items():
            weight = count / total_words
            weighted_embedding += weight * model[word]
        
        return weighted_embedding
    
    elif method == 'sum':
        # Sum of word embeddings
        embeddings = [model[word] for word in valid_words]
        return np.sum(embeddings, axis=0)

# Example documents
documents = [
    "Machine learning is a subset of artificial intelligence",
    "Deep learning uses neural networks with multiple layers",
    "Natural language processing focuses on human language understanding",
    "Computer vision enables machines to interpret visual information",
    "The weather is nice today and I'm going for a walk"
]

# Get document embeddings
print("Document Embeddings:")
print("=" * 50)

for i, doc in enumerate(documents):
    embedding = get_document_embedding(model, doc, method='average')
    if embedding is not None:
        print(f"Document {i+1}: {doc}")
        print(f"Embedding shape: {embedding.shape}")
        print(f"First 5 dimensions: {embedding[:5]}")
        print("-" * 30)

# Calculate document similarities
print("\nDocument Similarities:")
print("=" * 30)

doc_embeddings = []
for doc in documents:
    embedding = get_document_embedding(model, doc, method='average')
    if embedding is not None:
        doc_embeddings.append(embedding)

if len(doc_embeddings) > 1:
    from sklearn.metrics.pairwise import cosine_similarity
    similarity_matrix = cosine_similarity(doc_embeddings)
    
    for i in range(len(documents)):
        for j in range(i+1, len(documents)):
            sim = similarity_matrix[i][j]
            print(f"Doc {i+1} - Doc {j+1}: {sim:.4f}")
            print(f"  '{documents[i][:30]}...'")
            print(f"  '{documents[j][:30]}...'")
            print()
```

## Vocabulary Analysis

```python
import gensim.downloader as api
import numpy as np

model = api.load("word2vec-google-news-300")

# Vocabulary statistics
print("Word2Vec Model Statistics:")
print("=" * 30)
print(f"Vocabulary size: {len(model.key_to_index)}")
print(f"Vector dimensions: {model.vector_size}")
print(f"Model name: {model.name}")

# Find words with highest/lowest norms
def analyze_word_norms(model, topn=10):
    """Analyze word vector norms"""
    word_norms = []
    
    for word in model.key_to_index:
        vector = model[word]
        norm = np.linalg.norm(vector)
        word_norms.append((word, norm))
    
    # Sort by norm
    word_norms.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\nTop {topn} words with highest norms:")
    for word, norm in word_norms[:topn]:
        print(f"  {word}: {norm:.4f}")
    
    print(f"\nTop {topn} words with lowest norms:")
    for word, norm in word_norms[-topn:]:
        print(f"  {word}: {norm:.4f}")

analyze_word_norms(model)

# Find rare and common words
def find_rare_common_words(model, topn=20):
    """Find words that might be rare or common based on vector properties"""
    
    # Words with very small norms (might be rare)
    small_norm_words = []
    # Words with very large norms (might be common/important)
    large_norm_words = []
    
    for word in model.key_to_index:
        vector = model[word]
        norm = np.linalg.norm(vector)
        
        if norm < 0.5:  # Threshold for small norm
            small_norm_words.append((word, norm))
        elif norm > 2.0:  # Threshold for large norm
            large_norm_words.append((word, norm))
    
    small_norm_words.sort(key=lambda x: x[1])
    large_norm_words.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\nWords with small norms (possibly rare):")
    for word, norm in small_norm_words[:topn]:
        print(f"  {word}: {norm:.4f}")
    
    print(f"\nWords with large norms (possibly common/important):")
    for word, norm in large_norm_words[:topn]:
        print(f"  {word}: {norm:.4f}")

find_rare_common_words(model)
```

## Performance Characteristics (September 2025)

- **Speed**: Fast (pre-trained vectors)
- **Memory**: Low memory footprint
- **Accuracy**: Good for word-level tasks, effective for capturing semantic relationships
- **Best for**: Word similarity, analogies, word-level NLP tasks
- **Comparison with LLMs**: While LLMs provide more dynamic representations, Word2Vec remains effective for certain semantic relationships and serves as an important baseline

## Use Cases

1. **Word Similarity**: Finding semantically similar words
2. **Word Analogies**: Solving analogy problems
3. **Text Classification**: As features for machine learning models
4. **Information Retrieval**: Document similarity based on word embeddings
5. **NLP Research**: Baseline for word representation tasks

## Available Pre-trained Models

| Model | Dimensions | Vocabulary | Training Data |
|-------|------------|------------|---------------|
| word2vec-google-news-300 | 300 | 3M | Google News |
| word2vec-ruscorpora-300 | 300 | 200K | Russian National Corpus |
| word2vec-wiki-news-300 | 300 | 1M | Wikipedia + News |
| word2vec-google-news-100 | 100 | 3M | Google News |
| word2vec-google-news-50 | 50 | 3M | Google News |

## Tips and Best Practices

1. **Choose appropriate model size** based on your task and computational resources
2. **Handle out-of-vocabulary words** by using word segmentation or fallback strategies
3. **Use document-level aggregation** (average, weighted average) for sentence/document embeddings
4. **Consider domain-specific models** for specialized applications
5. **Preprocess text consistently** (lowercase, remove special characters)

## Limitations

- **Word-level only**: Cannot handle subword information
- **Out-of-vocabulary words**: No representation for unseen words
- **Context-insensitive**: Same word always has the same embedding
- **Limited to training vocabulary**: Cannot represent new words
- **No sentence-level understanding**: Requires aggregation for longer texts

## Resources

- [Word2Vec Paper](https://arxiv.org/abs/1301.3781)
- [Gensim Documentation](https://radimrehurek.com/gensim/models/word2vec.html)
- [Word2Vec Tutorial](https://radimrehurek.com/gensim/auto_examples/tutorials/run_word2vec.html)
- [Google Code Archive](https://code.google.com/archive/p/word2vec/)

## Recent Research and Updates (September 2025)

- **Comparison with LLMs**: Recent studies have revisited Word2Vec's performance in the era of Large Language Models, showing that while LLMs cluster semantically related words more tightly and yield higher average accuracy on analogy tasks, Word2Vec still effectively captures certain semantic relationships
- **Performance on Unbalanced Data**: Research indicates that Word2Vec, like other classic models, performs adequately on balanced datasets but may show degraded performance on unbalanced data
- **Continued Relevance**: Despite the rise of contextual embeddings, Word2Vec continues to be used as a baseline and remains effective for word-level tasks where context is less critical
- **Research Applications**: Still widely used in academic research and as a comparison baseline for new embedding methods
- **Foundational Impact**: Word2Vec's influence on the field of NLP remains significant, with its concepts still relevant in modern embedding approaches

