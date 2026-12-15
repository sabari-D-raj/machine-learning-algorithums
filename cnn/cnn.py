import tensorflow as tf
from tensorflow.keras import layers,models
from tensorflow.keras.applications import VGG16
import matplotlib.pyplot as plt

(xtrain,ytrain),(xtest,ytest)=tf.keras.datasets.mnist.load_data()
xtrain=xtrain.reshape(-1,28,28,1)
xtest=xtest.reshape(-1,28,28,1)
ytrain=tf.keras.utils.to_categorical(ytrain,10)
ytest=tf.keras.utils.to_categorical(ytest,10)
cnn=models.Sequential([
    layers.Conv2D(32,(3,3),activation='relu',input_shape=(28,28,1)),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128,activation='relu'),
    layers.Dense(10,activation='softmax'),
])
cnn.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
cnn_history=cnn.fit(xtrain,ytrain,epochs=10,batch_size=120,validation_split=0.1)
accuracy,loss=cnn.evaluate(xtest,ytest)

xtrain_vgg=tf.image.resize(xtrain[:10000],(32,32))
xtest_vgg=tf.image.resize(xtest[:2000],(32,32))
xtrain_vgg=tf.image.grayscale_to_rgb(xtrain_vgg)
xtest_vgg=tf.image.grayscale_to_rgb(xtest_vgg)
ytrain_vgg=ytrain[:10000]
ytest_vgg=ytest[:2000]
base_model=VGG16(weights='imagenet',include_top=False,input_shape=(32,32,3))
vgg=models.Sequential([
    base_model,
    layers.Flatten(),
    layers.Dense(128,activation='relu'),
    layers.Dense(10,activation='softmax')
])
vgg.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
vgg_hist=vgg.fit(xtrain_vgg,ytrain_vgg,epochs=10,batch_size=120,validation_split=0.1)
vgg_accuracy,vgg_loss=vgg.evaluate(xtest_vgg,ytest_vgg)
epochs=range(1,6)
plt.plot(epochs,cnn_history.history['val_accuracy'],label='cnn')
plt.plot(epochs,vgg_hist.history['val_accuracy'],label='VGG16')
plt.show()