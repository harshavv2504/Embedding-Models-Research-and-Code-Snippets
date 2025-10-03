# FastText

*Last Updated: September 16, 2025*

## Overview
FastText is a word embedding model developed by Facebook AI Research. It extends Word2Vec by incorporating subword information, making it particularly effective for handling out-of-vocabulary (OOV) words and morphologically rich languages. As of September 2025, FastText remains relevant, especially for morphologically rich languages and scenarios requiring robust handling of rare and out-of-vocabulary words, though recent studies show that while it performs well in specific scenarios, Large Language Models (LLMs) often surpass it in tasks requiring deep contextual understanding.

## Model Details
- **Model Type**: Word-level embeddings with subword information
- **Dimensions**: 300 (standard)
- **Training Method**: Skip-gram with subword information
- **Training Data**: Common Crawl, Wikipedia
- **Languages**: 157 languages supported
- **License**: MIT License
- **Organization**: Facebook AI Research (Meta AI)
- **Status**: Still widely used, especially for multilingual and OOV tasks (September 2025)

## Installation

```bash
# Using gensim (recommended for Python)
pip install gensim

# Using fasttext library
pip install fasttext

# For training custom models
pip install fasttext-wheel
```

## Basic Usage with Gensim

```python
import gensim.downloader as api
import numpy as np

# Load pre-trained FastText model
model = api.load("fasttext-wiki-news-subwords-300")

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

## Handling Out-of-Vocabulary Words

```python
import gensim.downloader as api

model = api.load("fasttext-wiki-news-subwords-300")

# Test with OOV words
oov_words = [
    "unprecedented",  # Might be OOV in some models
    "covid-19",      # New word
    "zoom",          # Company name
    "tiktok",        # Social media platform
    "blockchain"     # Technical term
]

print("Out-of-Vocabulary Word Handling:")
print("=" * 40)

for word in oov_words:
    try:
        embedding = model[word]
        print(f"'{word}': Found in vocabulary")
        print(f"  Embedding shape: {embedding.shape}")
    except KeyError:
        print(f"'{word}': Not found in vocabulary")
        # FastText can still generate embeddings for OOV words
        try:
            embedding = model.get_vector(word)
            print(f"  Generated embedding shape: {embedding.shape}")
        except:
            print(f"  Could not generate embedding")

# Test with misspelled words
misspelled_words = [
    "computr",    # computer
    "machne",     # machine
    "learnng",    # learning
    "artifical",  # artificial
    "inteligence" # intelligence
]

print("\nMisspelled Word Handling:")
print("=" * 30)

for word in misspelled_words:
    try:
        embedding = model.get_vector(word)
        print(f"'{word}': Generated embedding")
    except:
        print(f"'{word}': Could not generate embedding")
```

## Word Similarity and Analogies

```python
import gensim.downloader as api

model = api.load("fasttext-wiki-news-subwords-300")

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

## Subword Analysis

```python
import gensim.downloader as api
import numpy as np

model = api.load("fasttext-wiki-news-subwords-300")

def analyze_subwords(model, word, topn=10):
    """Analyze subwords for a given word"""
    try:
        # Get the word vector
        word_vector = model[word]
        
        # Find similar words (which might share subwords)
        similar_words = model.most_similar(word, topn=topn)
        
        print(f"Analysis for word: '{word}'")
        print(f"Vector shape: {word_vector.shape}")
        print(f"Vector norm: {np.linalg.norm(word_vector):.4f}")
        
        print(f"\nMost similar words:")
        for sim_word, score in similar_words:
            print(f"  {sim_word}: {score:.4f}")
        
        return similar_words
        
    except KeyError:
        print(f"Word '{word}' not found in vocabulary")
        return []

# Analyze different types of words
words_to_analyze = [
    "programming",
    "machine",
    "learning",
    "artificial",
    "intelligence"
]

for word in words_to_analyze:
    analyze_subwords(model, word)
    print("-" * 50)
```

## Document Embedding from Word Embeddings

```python
import gensim.downloader as api
import numpy as np
from collections import Counter
import re

model = api.load("fasttext-wiki-news-subwords-300")

def preprocess_text(text):
    """Simple text preprocessing"""
    # Convert to lowercase and remove special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    return text.split()

def get_document_embedding(model, text, method='average'):
    """Get document embedding from word embeddings"""
    words = preprocess_text(text)
    
    # Get embeddings for all words (including OOV)
    embeddings = []
    for word in words:
        try:
            embedding = model[word]
            embeddings.append(embedding)
        except KeyError:
            # Try to get vector for OOV word
            try:
                embedding = model.get_vector(word)
                embeddings.append(embedding)
            except:
                # Skip words that can't be embedded
                continue
    
    if not embeddings:
        return None
    
    if method == 'average':
        # Average of word embeddings
        return np.mean(embeddings, axis=0)
    
    elif method == 'weighted_average':
        # Weighted average by word frequency
        word_counts = Counter(words)
        total_words = len(words)
        
        weighted_embedding = np.zeros(model.vector_size)
        for word, count in word_counts.items():
            try:
                embedding = model[word]
            except KeyError:
                try:
                    embedding = model.get_vector(word)
                except:
                    continue
            
            weight = count / total_words
            weighted_embedding += weight * embedding
        
        return weighted_embedding
    
    elif method == 'sum':
        # Sum of word embeddings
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

## Multilingual Support

```python
import gensim.downloader as api

# Load multilingual FastText model
model = api.load("fasttext-wiki-news-subwords-300")

# Test with words from different languages
multilingual_words = [
    "hello",      # English
    "hola",       # Spanish
    "bonjour",    # French
    "hallo",      # German
    "ciao",       # Italian
    "привет",     # Russian (if supported)
    "你好",       # Chinese (if supported)
]

print("Multilingual Word Embeddings:")
print("=" * 40)

for word in multilingual_words:
    try:
        embedding = model[word]
        print(f"'{word}': Found, embedding shape: {embedding.shape}")
    except KeyError:
        try:
            embedding = model.get_vector(word)
            print(f"'{word}': Generated, embedding shape: {embedding.shape}")
        except:
            print(f"'{word}': Not supported")

# Cross-lingual similarity
print("\nCross-lingual Similarities:")
print("=" * 30)

english_words = ["hello", "good", "water", "house", "car"]
spanish_words = ["hola", "bueno", "agua", "casa", "coche"]

for eng_word, esp_word in zip(english_words, spanish_words):
    try:
        eng_embedding = model[eng_word]
        esp_embedding = model[esp_word]
        
        # Calculate cosine similarity
        similarity = np.dot(eng_embedding, esp_embedding) / (
            np.linalg.norm(eng_embedding) * np.linalg.norm(esp_embedding)
        )
        
        print(f"{eng_word} - {esp_word}: {similarity:.4f}")
    except KeyError:
        print(f"Could not compute similarity for {eng_word} - {esp_word}")
```

## Performance Characteristics (September 2025)

- **Speed**: Fast (pre-trained vectors)
- **Memory**: Medium memory footprint
- **Accuracy**: Good for word-level tasks, excellent for OOV words, robust performance on unbalanced data
- **Best for**: Multilingual tasks, OOV word handling, morphologically rich languages
- **Comparison with LLMs**: While LLMs provide more dynamic representations, FastText remains valuable for specific scenarios, especially when handling rare words and morphologically rich languages

## Use Cases

1. **Multilingual NLP**: Cross-lingual word similarity and translation
2. **OOV Word Handling**: Embeddings for unseen or misspelled words
3. **Morphologically Rich Languages**: Better handling of word variations
4. **Text Classification**: As features for machine learning models
5. **Information Retrieval**: Document similarity with better word coverage

## Available Pre-trained Models

| Model | Dimensions | Vocabulary | Languages | Training Data |
|-------|------------|------------|-----------|---------------|
| fasttext-wiki-news-subwords-300 | 300 | 1M | English | Wikipedia + News |
| fasttext-cc-id-300 | 300 | 2M | Indonesian | Common Crawl |
| fasttext-cc-ja-300 | 300 | 2M | Japanese | Common Crawl |
| fasttext-cc-ko-300 | 300 | 2M | Korean | Common Crawl |
| fasttext-cc-zh-300 | 300 | 2M | Chinese | Common Crawl |

## Tips and Best Practices

1. **Use for multilingual tasks** - FastText excels at cross-lingual applications
2. **Handle OOV words gracefully** - FastText can generate embeddings for unseen words
3. **Consider subword information** - Useful for morphologically rich languages
4. **Use appropriate aggregation methods** for document-level embeddings
5. **Preprocess text consistently** across different languages

## Advantages over Word2Vec

1. **OOV Word Handling**: Can generate embeddings for unseen words
2. **Subword Information**: Better handling of word morphology
3. **Multilingual Support**: Trained on multiple languages
4. **Misspelling Robustness**: More robust to typos and variations
5. **Morphological Awareness**: Better understanding of word structure

## Limitations

- **Larger model size** compared to Word2Vec
- **Computational overhead** for subword processing
- **Context-insensitive**: Same word always has the same embedding
- **Limited sentence-level understanding**: Requires aggregation for longer texts
- **Quality varies by language**: Some languages have better coverage than others

## Resources

- [FastText Project Page](https://fasttext.cc/)
- [FastText Paper](https://arxiv.org/abs/1607.04606)
- [Gensim Documentation](https://radimrehurek.com/gensim/models/word2vec.html)
- [FastText GitHub Repository](https://github.com/facebookresearch/fastText)

## Recent Research and Updates (September 2025)

- **Performance on Unbalanced Data**: Recent studies have shown that FastText maintains robust performance on unbalanced datasets, making it particularly valuable for real-world applications where data distribution is often skewed
- **Comparison with LLMs**: While Large Language Models provide more dynamic and context-sensitive embeddings, FastText remains effective for specific use cases, especially when handling out-of-vocabulary words and morphologically rich languages
- **Continued Relevance**: FastText continues to be widely used in multilingual applications and scenarios where computational efficiency and OOV word handling are crucial
- **Research Applications**: Still actively used in academic research, particularly for cross-lingual studies and morphological analysis
- **Superior Performance in Classification**: Recent evaluations highlight FastText's superior performance in certain classification tasks compared to other classic models

