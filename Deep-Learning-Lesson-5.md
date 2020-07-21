# Program 1:

# Save the model and use the saved model to predict on new text data (ex, “A lot of good things are happening. We are respected again throughout the world, and that's a great thing.@realDonaldTrump”)

# Program Description 
1. The source code for data prediction has been provided to predict the data.
2. Keras model is used along with scikit-learn by wrapping them with the KerasClassifier.
3. We define a generate sequence function to pass the following arguments model, tokenizer, max_length, seed_text, n_words.
4. Then we tokenize the sequences and pass the vocabulary size mapping the predicted word index to the word.
5. Then we append the input.
6 After providing the new text data to be feeded to the model which has been trained earlier on a different set of data.
7. Then we create line based sequences and pad the input sequences.
8. Then we split into input and output elements.
9. Then we load the saved model and compile the model and evaluate the given text.

Program/ Source Code:

from numpy import array
from keras.preprocessing.text import Tokenizer
from keras.utils import to_categorical
from keras.preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import LSTM
from keras.layers import Embedding


-generate a sequence from a language model
def generate_seq(model, tokenizer, max_length, seed_text, n_words):
	in_text = seed_text
	-generate a fixed number of words
	for _ in range(n_words):
		- encode the text as integer
		encoded = tokenizer.texts_to_sequences([in_text])[0]
		- pre-pad sequences to a fixed length
		encoded = pad_sequences([encoded], maxlen=max_length, padding='pre')
		- predict probabilities for each word
		yhat = model.predict_classes(encoded, verbose=0)
		-map predicted word index to word
		out_word = ''
		for word, index in tokenizer.word_index.items():
			if index == yhat:
				out_word = word
				break
		- append to input
		in_text += ' ' + out_word
	return in_text

- source text
data = """ A lot of good things are happening\n
		We are respected again throughout the world \n
		and that's a great thing \n
		@realDonaldTrump\n """
- prepare the tokenizer on the source text
tokenizer = Tokenizer()
tokenizer.fit_on_texts([data])
- determine the vocabulary size
vocab_size = len(tokenizer.word_index) + 1
print('Vocabulary Size: %d' % vocab_size)
- create line-based sequences
sequences = list()
for line in data.split('\n'):
	encoded = tokenizer.texts_to_sequences([line])[0]
	for i in range(1, len(encoded)):
		sequence = encoded[:i+1]
		sequences.append(sequence)
print('Total Sequences: %d' % len(sequences))
- pad input sequences
max_length = max([len(seq) for seq in sequences])
sequences = pad_sequences(sequences, maxlen=max_length, padding='pre')
print('Max Sequence Length: %d' % max_length)
- split into input and output elements
sequences = array(sequences)
X, y = sequences[:,:-1],sequences[:,-1]
y = to_categorical(y, num_classes=vocab_size)
from keras.models import load_model
model = load_model('modeltext.h5')
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])


- fit network
model.fit(X, y, epochs=500, verbose=2)
- evaluate model
print(generate_seq(model, tokenizer, max_length-1, 'A', 4))
print(generate_seq(model, tokenizer, max_length-1, 'and', 4))
print(generate_seq(model, tokenizer, max_length-1, 'We', 4))

- Output:

 - 0s - loss: 0.0259 - accuracy: 1.0000
Epoch 494/500
 - 0s - loss: 0.0258 - accuracy: 1.0000
Epoch 495/500
 - 0s - loss: 0.0256 - accuracy: 1.0000
Epoch 496/500
 - 0s - loss: 0.0255 - accuracy: 1.0000
Epoch 497/500
 - 0s - loss: 0.0254 - accuracy: 1.0000
Epoch 498/500
 - 0s - loss: 0.0252 - accuracy: 1.0000
Epoch 499/500
 - 0s - loss: 0.0251 - accuracy: 1.0000
Epoch 500/500
 - 0s - loss: 0.0250 - accuracy: 1.0000
A lot of good things
and that's a great thing
We are respected again throughout


# Program 2:

# Apply GridSearchCV on the source code provided in the class (sentiment analysis)

Program Description:
1. We start by importing the libraries required to read the dataset and import the data.
2. Then we remove the unnecessary columns and keep the essential columns and data. 
3. Then we pass the max_features = 2000, followed by tokenizing the data text.
4. This is followed by padding the sequences.
5. We provide the embedding dimension, lstm_out and create the sequential model. 
6. Using the build function we create the model and the number of epochs assigned is 10. 
7. Then we encode the data using one hot encoding.
8. By using the keras classifier we tune the hyperparameters regarding the GridSearch CV to get the best parameters and results.
9. The result is Best: 0.682556 using {'batch_size': 40, 'epochs': 3}

Program/ Source Code: 
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Dense, Embedding, LSTM, SpatialDropout1D
from matplotlib import pyplot
from sklearn.model_selection import train_test_split
from keras.utils.np_utils import to_categorical
import re

from sklearn.preprocessing import LabelEncoder
from tensorflow_core.python.keras.wrappers.scikit_learn import KerasClassifier

data = pd.read_csv('C:/Users/Devna Chaturvedi/Desktop/Summer Semester - Python/DeepLearning_Lesson5/DeepLearning_SourceCode5/Sentiment.csv')
# Keeping only the neccessary columns
data = data[['text','sentiment']]

data['text'] = data['text'].apply(lambda x: x.lower())
data['text'] = data['text'].apply((lambda x: re.sub('[^a-zA-z0-9\s]', '', x)))

for idx, row in data.iterrows():
    row[0] = row[0].replace('rt', ' ')

max_fatures = 2000
tokenizer = Tokenizer(num_words=max_fatures, split=' ')
tokenizer.fit_on_texts(data['text'].values)
X = tokenizer.texts_to_sequences(data['text'].values)

X = pad_sequences(X)

embed_dim = 128
lstm_out = 196
def create_model():
    model = Sequential()
    model.add(Embedding(max_fatures, embed_dim,input_length = X.shape[1]))
    model.add(LSTM(lstm_out, dropout=0.2, recurrent_dropout=0.2))
    model.add(Dense(3,activation='softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer='adam',metrics = ['accuracy'])
    return model





model1 = KerasClassifier(build_fn=create_model, epochs=10)
labelencoder = LabelEncoder()
integer_encoded = labelencoder.fit_transform(data['sentiment'])
y = to_categorical(integer_encoded)
X_train, X_test, Y_train, Y_test = train_test_split(X,y, test_size = 0.33, random_state = 42)


batch_size = 32
model = create_model()
print(model.summary())
model.fit(X_train, Y_train, epochs = 1, batch_size=batch_size, verbose = 2)
score,acc = model.evaluate(X_test,Y_test,verbose=2,batch_size=batch_size)
print(score)
print(acc)
print(model.metrics_names)
model2 = KerasClassifier(build_fn=create_model,verbose=0)
batch_size = [10, 20, 40]
epochs = [1, 2, 3]
param_grid = dict(batch_size=batch_size, epochs=epochs)
from sklearn.model_selection import GridSearchCV
grid = GridSearchCV(estimator=model2, param_grid=param_grid)
grid_result = grid.fit(X_train, Y_train)
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
print(grid_result)


# Output:

Epoch 1/1
 - 10s - loss: 0.8381 - accuracy: 0.6412
0.8000865391947495
0.6666666865348816
['loss', 'accuracy']

C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
Best: 0.682556 using {'batch_size': 40, 'epochs': 3}
GridSearchCV(estimator=<tensorflow_core.python.keras.wrappers.scikit_learn.KerasClassifier object at 0x000001BDB97A1488>,
             param_grid={'batch_size': [10, 20, 40], 'epochs': [1, 2, 3]})

Process finished with exit code 0

# Program 3:

# Apply the code on spam data set available in the source code (text classification on the spam.csv data set)

Program Description:
1. We start by importing the libraries required to read the dataset and import the data.
2. Then we remove the unnecessary columns and keep the essential columns and data. 
3. Then we pass the max_features = 2000, followed by tokenizing the data text.
4. This is followed by padding the sequences.
5. We provide the embedding dimension, lstm_out and create the sequential model. 
6. Using the build function we create the model and the number of epochs assigned is 10. 
7. Then we encode the data using one hot encoding.
8. By using the keras classifier we tune the hyperparameters regarding the GridSearch CV to get the best parameters and results.
9. Best: 0.982052 using {'batch_size': 40, 'epochs': 3}

Program/ Source Code:

import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
from keras.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Dense, Embedding, LSTM, SpatialDropout1D
from matplotlib import pyplot
from sklearn.model_selection import train_test_split
from keras.utils.np_utils import to_categorical
import re

from sklearn.preprocessing import LabelEncoder
from tensorflow_core.python.keras.wrappers.scikit_learn import KerasClassifier

data = pd.read_csv('C:/Users/Devna Chaturvedi/Desktop/Summer Semester - Python/DeepLearning_Lesson5/DeepLearning_SourceCode5/spam.csv', encoding = 'latin-1')
- Keeping only the neccessary columns
data = data[['v2','v1']]

data['v2'] = data['v2'].apply(lambda x: x.lower())
data['v2'] = data['v2'].apply((lambda x: re.sub('[^a-zA-z0-9\s]', '', x)))

for idx, row in data.iterrows():
    row[0] = row[0].replace('rt', ' ')

max_fatures = 2000
tokenizer = Tokenizer(num_words=max_fatures, split=' ')
tokenizer.fit_on_texts(data['v2'].values)
X = tokenizer.texts_to_sequences(data['v2'].values)

X = pad_sequences(X)

embed_dim = 128
lstm_out = 196
def create_model():
    model = Sequential()
    model.add(Embedding(max_fatures, embed_dim,input_length = X.shape[1]))
    model.add(LSTM(lstm_out, dropout=0.2, recurrent_dropout=0.2))
    model.add(Dense(2,activation='softmax'))
    model.compile(loss = 'categorical_crossentropy', optimizer='adam',metrics = ['accuracy'])
    return model





model1 = KerasClassifier(build_fn=create_model, epochs=10)
labelencoder = LabelEncoder()
integer_encoded = labelencoder.fit_transform(data['v1'])
y = to_categorical(integer_encoded)
X_train, X_test, Y_train, Y_test = train_test_split(X,y, test_size = 0.33, random_state = 42)


batch_size = 32
model = create_model()
print(model.summary())
model.fit(X_train, Y_train, epochs = 1, batch_size=batch_size, verbose = 2)
score,acc = model.evaluate(X_test,Y_test,verbose=2,batch_size=batch_size)
print(score)
print(acc)
print(model.metrics_names)
model2 = KerasClassifier(build_fn=create_model,verbose=0)
batch_size = [10, 20, 40]
epochs = [1, 2, 3]
param_grid = dict(batch_size=batch_size, epochs=epochs)
from sklearn.model_selection import GridSearchCV
grid = GridSearchCV(estimator=model2, param_grid=param_grid)
grid_result = grid.fit(X_train, Y_train)
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
print(grid_result)

Output:

Epoch 1/1
** - 18s - loss: 0.1852 - accuracy: 0.9373**
**0.072047031810178**
**0.9787928462028503**
**['loss', 'accuracy']**

C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
C:\Users\Devna Chaturvedi\anaconda3\envs\om\lib\site-packages\tensorflow_core\python\framework\indexed_slices.py:433: UserWarning: Converting sparse IndexedSlices to a dense Tensor of unknown shape. This may consume a large amount of memory.
  "Converting sparse IndexedSlices to a dense Tensor of unknown shape. "
**Best: 0.982052 using {'batch_size': 40, 'epochs': 3}**
**GridSearchCV(estimator=<tensorflow_core.python.keras.wrappers.scikit_learn.KerasClassifier object at 0x00000216CC89EC88>,**
             **param_grid={'batch_size': [10, 20, 40], 'epochs': [1, 2, 3]})**


