import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences 
training_sentences = ['I love my dog', 'I love my Cat', 'You love my dog!', 'Do You thing my dog is amazing?']
test_sentences = ['i really love my dog', 'my dog loves good']
tokenizer1 = Tokenizer(char_level = True)# see chars not words
tokenizer2 = Tokenizer(num_words = 100, oov_token = "<OOV>")# max words to keep # most frequenct words to keep, it makes everything lower
tokenizer1.fit_on_texts(training_sentences)
tokenizer2.fit_on_texts(training_sentences)
char_indexes = tokenizer1.word_index
word_indexes = tokenizer2.word_index

sequences = tokenizer2.texts_to_sequences(training_sentences)
sequences_test = tokenizer2.texts_to_sequences(test_sentences)
print(sequences)
print(sequences_test)
### The sequences are not of the same length , tf needs them to be all of the same length
## The test will leave out the words it does not know, so we should make oov_token = <OOV> so that it does not
# cut from the length of the sequence
#### Padding
padding = pad_sequences(sequences, padding = 'post')
print(padding)
### Use padding = post if the zeroes are needed on the right side
### use maxlen, truncating so that it truncates to the max length