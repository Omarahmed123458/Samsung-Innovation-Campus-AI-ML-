import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
sentences = ['I love my dog', 'I love my Cat']
tokenizer1 = Tokenizer(char_level = True)# see chars not words
tokenizer2 = Tokenizer(num_words = 100)# max words to keep # most frequenct words to keep, it makes everything lower
tokenizer1.fit_on_texts(sentences)
tokenizer2.fit_on_texts(sentences)
char_indexes = tokenizer1.word_index
word_indexes = tokenizer2.word_index
print(char_indexes)
print(word_indexes)