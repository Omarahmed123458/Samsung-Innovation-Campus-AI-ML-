import json 
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences 
import matplotlib.pyplot as plt
with open('Sarcasm_Headlines_Dataset.json', 'r') as file:
    data = [json.loads(line) for line in file]
sentences = []
labels = []
urls = []
for data in data : 
    sentences.append(data['headline'])
    labels.append(data['is_sarcastic'])
    urls.append(data['article_link'])

training_sentences = sentences[0:20000]
training_labels = labels[0:20000]
testing_sentences = sentences[20000:]
testing_labels = labels[20000:]

tokenizer = Tokenizer(oov_token = '<OOV>', num_words = len(training_sentences))
tokenizer.fit_on_texts(training_sentences)

word_index = tokenizer.word_index

training_sequences = tokenizer.texts_to_sequences(training_sentences)
training_padded = pad_sequences(training_sequences, padding = 'post')
max_length = training_padded.shape[1]
testing_sequences = tokenizer.texts_to_sequences(testing_sentences)
testing_padded = pad_sequences(testing_sequences, padding = 'post', maxlen = max_length)
training_padded = tf.convert_to_tensor(training_padded)
testing_padded = tf.convert_to_tensor(testing_padded)

training_labels = tf.convert_to_tensor(training_labels)
testing_labels = tf.convert_to_tensor(testing_labels)
print(training_padded[0])
print(training_padded.shape)
print(training_sequences[0])

### Embedding
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(len(word_index)+1, output_dim = 16, input_length = max_length),
    # first one is the input dimension: how many different words are there
    # the second one embedding_dim  is how many numbers will represent that word
    # the max length of each sentence
    tf.keras.layers.GlobalAveragePooling1D(), 
    tf.keras.layers.Dense(24, activation = 'relu'),
    tf.keras.layers.Dense(1, activation = 'sigmoid')
])
model.compile(loss = 'binary_crossentropy', optimizer = 'adam', metrics = ['accuracy'])
history = model.fit(training_padded, training_labels, epochs = 30, validation_data = (testing_padded,testing_labels), verbose = 2)
plt.figure(figsize = (12,5))
plt.plot(history.history['loss'])
plt.xlabel('epoch')
plt.ylabel('BCE')
plt.show()

sentence = [
    "granny starting to fear spiders in the garden might be real",
    'The weather is very good today'
]
sequences = tokenizer.texts_to_sequences(sentence)
padded = pad_sequences(sequences, maxlen = max_length, padding = 'post')
print(model.predict(padded))