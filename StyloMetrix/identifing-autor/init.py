import stylo_metrix as sm
from pymilvus import MilvusClient
from chat_reader import read_human_chat
import pandas as pd
import numpy as np
import re
import unicodedata

def clean_multimodal_text(text):
    """
    Limpeza específica para textos multimodais de curta duração (chat/mensagens)
    """
    if not text or not isinstance(text, str):
        return ""
    
    # 1. Normalizar unicode (remover acentos e caracteres especiais)
    text = unicodedata.normalize('NFKD', text)
    
    # 2. Remover emojis e emoticons
    # Remove emojis Unicode
    emoji_pattern = re.compile("["
                               u"\U0001F600-\U0001F64F"  # emoticons
                               u"\U0001F300-\U0001F5FF"  # symbols & pictographs
                               u"\U0001F680-\U0001F6FF"  # transport & map
                               u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
                               u"\U00002702-\U000027B0"
                               u"\U000024C2-\U0001F251"
                               "]+", flags=re.UNICODE)
    text = emoji_pattern.sub(r'', text)
    
    # Remove emoticons textuais comuns
    emoticon_patterns = [
        r':\)', r':\(', r':D', r':P', r':p', r';\)', r':-\)', r':-\(',
        r':o', r':O', r'8\)', r'B\)', r'xD', r'XD', r'<3', r'</3',
        r':\|', r':-\|', r':\/', r':-\/', r':\\', r':-\\',
        r'😂', r'😊', r'😍', r'😘', r'😭', r'😅'
    ]
    for pattern in emoticon_patterns:
        text = re.sub(pattern, '', text)
    
    # 3. Expandir contrações comuns em inglês
    contractions = {
        r"won't": "will not",
        r"can't": "cannot",
        r"n't": " not",
        r"'re": " are",
        r"'ve": " have",
        r"'ll": " will",
        r"'d": " would",
        r"'m": " am",
        r"'s": " is",  # pode ser 'is' ou possessivo, assumindo 'is'
        r"'t": " not"
    }
    for contraction, expansion in contractions.items():
        text = re.sub(contraction, expansion, text, flags=re.IGNORECASE)
    
    # 4. Normalizar abreviações comuns de chat
    chat_abbreviations = {
        r'\blol\b': 'laugh out loud',
        r'\bomg\b': 'oh my god',
        r'\bbtw\b': 'by the way',
        r'\bidk\b': 'i do not know',
        r'\bimo\b': 'in my opinion',
        r'\bfyi\b': 'for your information',
        r'\basap\b': 'as soon as possible',
        r'\bttyl\b': 'talk to you later',
        r'\bbrb\b': 'be right back',
        r'\bgtg\b': 'got to go',
        r'\bu\b': 'you',
        r'\bur\b': 'your',
        r'\br\b': 'are',
        r'\bc\b': 'see'
    }
    for abbrev, expansion in chat_abbreviations.items():
        text = re.sub(abbrev, expansion, text, flags=re.IGNORECASE)
    
    # 5. Remover URLs e menções
    text = re.sub(r'http\S+|www\S+|@\w+|#\w+', '', text)
    
    # 6. Normalizar espaços em branco e pontuação
    text = re.sub(r'\s+', ' ', text)  # Múltiplos espaços -> um espaço
    text = re.sub(r'[.]{2,}', '.', text)  # Múltiplos pontos -> um ponto
    text = re.sub(r'[!]{2,}', '!', text)  # Múltiplas exclamações -> uma
    text = re.sub(r'[?]{2,}', '?', text)  # Múltiplas interrogações -> uma
    
    # 7. Remover caracteres especiais mantendo pontuação básica
    text = re.sub(r'[^\w\s\.\!\?\,\;\:\-\']', '', text)
    
    # 8. Converter para minúsculas
    text = text.lower()
    
    # 9. Remover espaços no início e fim
    text = text.strip()
    
    # 10. Filtrar textos muito curtos (menos de 2 caracteres)
    if len(text) < 2:
        return ""
    
    return text

# Read chat messages from the file
chat_messages = read_human_chat('/home/matheus/github/Clustering/StyloMetrix/Datasets/human_chat.txt')

# First, let's check the dimension by transforming a sample text
stylo = sm.StyloMetrix('en')
sample_metrics = stylo.transform(["Sample text to check dimensions"])
actual_dimension = len(sample_metrics.columns)
print(f"Actual StyloMetrix dimension: {actual_dimension}")

client = MilvusClient("milvus_demo.db")

if client.has_collection(collection_name="demo_collection"):
    client.drop_collection(collection_name="demo_collection")
client.create_collection(
    collection_name="demo_collection", dimension=actual_dimension
)

texts = [msg['texto'] for msg in chat_messages]
print(f"Total messages: {len(texts)}")

# Calculate 70% for training (insertion into database) and 30% for testing
training_size = int(0.7 * len(texts))
testing_size = len(texts) - training_size
print(f"Training size (70%): {training_size}, Testing size (30%): {testing_size}")

# Split the data
training_texts = texts[:training_size]
training_messages = chat_messages[:training_size]

# Apply text cleaning to training data
print("Applying text cleaning to training data...")
cleaned_training_texts = []
for i, text in enumerate(training_texts):
    cleaned_text = clean_multimodal_text(text)
    cleaned_training_texts.append(cleaned_text)
    
    # Show some examples of cleaning
    if i < 5 and text != cleaned_text:
        print(f"Original: '{text}'")
        print(f"Cleaned:  '{cleaned_text}'\n")

# Filter out empty texts after cleaning
valid_indices = [i for i, text in enumerate(cleaned_training_texts) if len(text.strip()) > 0]
cleaned_training_texts = [cleaned_training_texts[i] for i in valid_indices]
valid_training_messages = [training_messages[i] for i in valid_indices]

print(f"After cleaning: {len(valid_indices)} valid texts from {len(training_texts)} original texts")

# Transform cleaned training texts using StyloMetrix
training_metrics = stylo.transform(cleaned_training_texts)

# Convert all values to float, handling any non-numeric values


# Convert all columns to numeric, replacing any non-numeric values with 0
for col in training_metrics.columns:
    training_metrics[col] = pd.to_numeric(training_metrics[col], errors='coerce').fillna(0)

# Prepare data for insertion into Milvus
data = []
for i in range(len(training_metrics)):
    # Use training_metrics (the StyloMetrix features) not training_messages
    # Convert to numpy array with float64 precision to preserve all decimal places
    vector = np.array(training_metrics.iloc[i].values, dtype=np.float64).tolist()
    data.append({
        "id": i,
        "vector": vector,
        "text": cleaned_training_texts[i],  # Use cleaned text
        "original_text": training_texts[valid_indices[i]],  # Keep original for reference
        "author": valid_training_messages[i]['nomePessoa']
    })

# Show a sample vector with more precision to verify full precision is preserved
if len(data) > 0:
    # Look for a sample with more varied values
    for i in range(min(5, len(data))):
        sample_vector = data[i]['vector']
        # Find values that have decimal places
        decimal_values = [v for v in sample_vector if v != 0.0 and v != 1.0 and v != int(v)]
        if decimal_values:
            print(f"Sample {i} - Decimal values (showing full precision): {decimal_values[:10]}")
            break
    else:
        # If no decimal values found in first few samples, show raw precision for a longer text sample
        longer_texts = [(i, len(training_texts[i])) for i in range(min(100, len(training_texts)))]
        longer_texts.sort(key=lambda x: x[1], reverse=True)
        if longer_texts:
            idx = longer_texts[0][0]
            sample_vector = data[idx]['vector']
            print(f"Sample {idx} (longer text: '{training_texts[idx][:50]}...')")
            # Show all non-zero, non-one values
            interesting_values = [(i, v) for i, v in enumerate(sample_vector) if v != 0.0 and v != 1.0]
            print(f"Non-binary values with full precision: {interesting_values[:10]}")
    
    # Show raw data type and precision for verification
    raw_values = training_metrics.iloc[0].values
    print(f"Data type: {raw_values.dtype} (64-bit precision preserved)")

# Insert data into Milvus
client.insert(collection_name="demo_collection", data=data)

print(f"Inserted {len(data)} records into Milvus database")
print(f"Training size: {training_size}, Testing size: {testing_size}")
print(f"Vector dimension: {len(training_metrics.columns)}")

# Now let's process the testing data
testing_texts = texts[training_size:]
testing_messages = chat_messages[training_size:]

print(f"\nProcessing {len(testing_texts)} test samples...")

# Apply text cleaning to testing data
print("Applying text cleaning to testing data...")
cleaned_testing_texts = []
for i, text in enumerate(testing_texts):
    cleaned_text = clean_multimodal_text(text)
    cleaned_testing_texts.append(cleaned_text)

# Filter out empty texts after cleaning
valid_test_indices = [i for i, text in enumerate(cleaned_testing_texts) if len(text.strip()) > 0]
cleaned_testing_texts = [cleaned_testing_texts[i] for i in valid_test_indices]
valid_testing_messages = [testing_messages[i] for i in valid_test_indices]

print(f"After cleaning: {len(valid_test_indices)} valid test texts from {len(testing_texts)} original texts")

# Transform cleaned testing texts using StyloMetrix
testing_metrics = stylo.transform(cleaned_testing_texts)

# Convert all columns to numeric, replacing any non-numeric values with 0
for col in testing_metrics.columns:
    testing_metrics[col] = pd.to_numeric(testing_metrics[col], errors='coerce').fillna(0)

# Prepare testing vectors
testing_vectors = []
for i in range(len(testing_metrics)):
    vector = np.array(testing_metrics.iloc[i].values, dtype=np.float64).tolist()
    testing_vectors.append(vector)

# Perform similarity search for each test vector
correct_predictions = 0
total_predictions = len(testing_vectors)

print("Performing author identification...")

for i, test_vector in enumerate(testing_vectors):
    # Search for the most similar vector in the database
    search_results = client.search(
        collection_name="demo_collection",
        data=[test_vector],
        limit=1,  # Get only the closest match
        output_fields=["author", "text"]
    )
    
    # Get the predicted author
    if search_results and len(search_results[0]) > 0:
        predicted_author = search_results[0][0]["entity"]["author"]
        actual_author = valid_testing_messages[i]['nomePessoa']
        
        if predicted_author == actual_author:
            correct_predictions += 1
        
        # Print progress every 50 samples
        if (i + 1) % 50 == 0 or i == 0:
            print(f"Sample {i+1}: Actual='{actual_author}', Predicted='{predicted_author}', Match={predicted_author == actual_author}")
            print(f"  Original: '{testing_texts[valid_test_indices[i]][:50]}...'")
            print(f"  Cleaned:  '{cleaned_testing_texts[i][:50]}...'\n")

# Calculate accuracy
accuracy = (correct_predictions / total_predictions) * 100

# Additional analysis
human1_actual = sum(1 for msg in valid_testing_messages if msg['nomePessoa'] == 'Human 1')
human2_actual = sum(1 for msg in valid_testing_messages if msg['nomePessoa'] == 'Human 2')

print(f"\n" + "="*60)
print(f"AUTHOR IDENTIFICATION RESULTS (WITH TEXT CLEANING)")
print(f"="*60)
print(f"Dataset Distribution:")
print(f"  Training samples: {len(valid_indices)} (originally {training_size})")
print(f"  Testing samples: {total_predictions} (originally {len(testing_texts)})")
print(f"  - Human 1: {human1_actual} messages")
print(f"  - Human 2: {human2_actual} messages")
print(f"\nText Cleaning Results:")
print(f"  Training texts removed: {training_size - len(valid_indices)}")
print(f"  Testing texts removed: {len(testing_texts) - len(valid_test_indices)}")
print(f"\nResults:")
print(f"  Correct predictions: {correct_predictions}")
print(f"  Incorrect predictions: {total_predictions - correct_predictions}")
print(f"  Overall Accuracy: {accuracy:.2f}%")
print(f"\nVector Details:")
print(f"  StyloMetrix features: {len(training_metrics.columns)} dimensions")
print(f"  Precision: 64-bit floating point (np.float64)")
print(f"\nText Cleaning Applied:")
print(f"  - Emoji and emoticon removal")
print(f"  - Contraction expansion")
print(f"  - Chat abbreviation normalization")
print(f"  - URL and mention removal")
print(f"  - Punctuation normalization")
print(f"  - Case normalization")
print(f"  - Unicode normalization")
print(f"="*60)

print("Sample cleaned data structure:")
if data:
    sample = data[47] if len(data) > 47 else data[0]
    print(f"ID: {sample['id']}")
    print(f"Author: {sample['author']}")
    print(f"Original text: '{sample.get('original_text', 'N/A')}'")
    print(f"Cleaned text: '{sample['text']}'")
    print(f"Vector length: {len(sample['vector'])}")
else:
    print("No data to display")
