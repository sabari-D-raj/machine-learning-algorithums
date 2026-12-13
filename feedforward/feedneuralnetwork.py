import tensorflow as tf
from tensorflow.keras import layers,regularizers,models
import matplotlib.pyplot as plt
(xtrain,ytrain),(xtest,ytest)=tf.keras.datasets.cifar10.load_data()
xtrain=xtrain.astype('float32')/255.0
xtest=xtest.astype('float32')/255.0
xtrain=xtrain.reshape(xtrain.shape[0],-1)
xtest=xtest.reshape(xtest.shape[0],-1)
ytrain=tf.keras.utils.to_categorical(ytrain,10)
ytest=tf.keras.utils.to_categorical(ytest,10)
def bulid_model(init,dropout=False,l2_reg=False):
    reg=regularizers.l2(0.001) if l2_reg else None
    model=models.Sequential()
    model.add(layers.Input(shape=(3072,)))
    model.add(layers.Dense(512,activation='relu',kernel_initializer=init,kernel_regularizer=reg))
    if dropout:
        model.add(layers.Dropout(0.3))
    model.add(layers.Dense(256,activation='relu',kernel_initializer=init,kernel_regularizer=reg))
    if dropout:
        model.add(layers.Dropout(0.3))
    model.add(layers.Dense(128,activation='relu',kernel_initializer=init,kernel_regularizer=reg))
    model.add(layers.Dense(10,activation='softmax'))
    model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
    return model
configs={
    "Default Init":bulid_model('glorot_uniform'),
    "Xavier Init":bulid_model('glorot_uniform'),
    "kaiming Init":bulid_model('he_normal'),
     "kaiming +Dropout+L2":bulid_model('he_normal',dropout=True,l2_reg=True)
}
histories={}
for name,model in configs.items():
    print("\n training",name)
    hist=model.fit(xtrain,ytrain,epochs=10,batch_size=128,validation_split=0.1,verbose=2)
    histories[name]=hist
    loss,accuracy=model.evaluate(xtest,ytest,verbose=0)
    print(accuracy)

for name,hist in histories.items():
    plt.plot(hist.history['val_accuracy'],label=name)
plt.show()