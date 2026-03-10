# from tensorflow import keras #to build neural network 
# import numpy as np 
# import warnings 
# warnings.filterwarnings('ignore') #warnings wll be ignored

# main = np.load('data/data.npy')
# labels = np.load('data/labels.npy')

# print('x shape : ',main.shape)
# print('y shape : ',labels.shape)

# nclasses = len(np.unique(labels)) #specify number of input and output

# gesture_model = keras.models.Sequential([
#     keras.layers.Input(shape=[42]),
#     keras.layers.Dense(256,activation='relu'),

#     keras.layers.Dense(100,activation='relu'),
#     keras.layers.Dense(nclasses,activation='softmax') #softmax to return probablity
# ])

# gesture_model.compile(loss='sparse_categorical_crossentropy',optimizer='sgd',metrics=['accuracy'])

# gesture_model.fit(main,labels,validation_split=.4,epochs=17)

# gesture_model.save('gesture_model.h5')




from tensorflow import keras
import numpy as np
import warnings

warnings.filterwarnings('ignore')

main = np.load('data/data.npy')
labels = np.load('data/labels.npy')

print('x shape : ', main.shape)
print('y shape : ', labels.shape)

nclasses = len(np.unique(labels))

gesture_model = keras.models.Sequential([
    keras.layers.Input(shape=[42]),
    keras.layers.BatchNormalization(),  # Normalize input
    keras.layers.Dense(512, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(256, activation='relu'),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(nclasses, activation='softmax')
])

gesture_model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',  # Changed from sgd to adam
    metrics=['accuracy']
)

gesture_model.fit(main, labels, validation_split=0.4, epochs=35, batch_size=64)

gesture_model.save('gesture_model.h5')
