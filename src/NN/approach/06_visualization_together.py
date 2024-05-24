#Important note, here we don't split the training data anymore since we are not going to change anything from the model.
import keras
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from keras.callbacks import EarlyStopping, ModelCheckpoint

#Import the datasets
with open('src/NN/preprocess_data/train_data_wKEYvanilla.pkl', 'rb') as f:
  # Load the data from the file
  data = pickle.load(f)

with open('src/NN/preprocess_data/validation_data_wKEYvanilla.pkl', 'rb') as f:
  # Load the data from the file
  data_test = pickle.load(f)# Convert data to a NumPy array
data_array = data.to_numpy()
data_test_array = data_test.to_numpy()
#Data process
#############################

inputs_training = data_array[:, :12]
inputs_training.shape
inputs_training = np.asarray(inputs_training)

targets_training = data_array[:,-12:]
targets_training.shape
targets_training = np.asarray(targets_training)

inputs_test = data_test_array[:,:12]
inputs_test.shape
inputs_test = np.asarray(inputs_test)

targets_test = data_test_array[:,-12:]
targets_test.shape
targets_test = np.asarray(targets_test)

x_train = np.asarray(inputs_training)
x_test = np.asarray(inputs_test)
y_train = np.asarray(targets_training)
y_test = np.asarray(targets_test)

#Number of best models that will be loaded for evaluation
num_models = 5
models = []
losses_list = []
val_losses_list = []
accuracies_list = []
val_accuracies_list = []
for i in range(num_models):
#Reconstructing each of the best methods
    reconstructed_model = keras.models.load_model(f'src/NN/Models/keras/bayesian/third_model_{i}.keras')
    models.append(reconstructed_model)
#Re train, extract the predicted values and losses
for i in range(num_models):
    print (f'Model_{i}')
    model = models[i]
    es = EarlyStopping(monitor='val_loss', patience=10,restore_best_weights=True,start_from_epoch=10, verbose=True,min_delta=0.001)
    mc = ModelCheckpoint(f'src/NN/finalmodeltrainingcp/third_best_model_{i}.keras', monitor='val_loss', save_best_only=True)
    history = model.fit(inputs_training, targets_training, epochs=350, validation_split=0.2, validation_data=(inputs_test,targets_test),workers=-1,verbose=1,shuffle=False,callbacks=[es,mc])
    ##############################################
    #Save the losses and accuracies to plot them together
    losses_list.append(history.history['loss'])
    val_losses_list.append(history.history['val_loss'])
    accuracies_list.append(history.history['categorical_accuracy'])
    val_accuracies_list.append(history.history['val_categorical_accuracy'])

model_names = ["MLP0","MLP1","MLP2","MLP3","MLP4"]


#Plot for the losses
# Create a line plot for each model
plt.figure(figsize=(10, 6))
for i, name in enumerate(model_names):
    plt.plot(losses_list[i], label=str(name)+' training', marker='x')
    plt.plot(val_losses_list[i], label=str(name)+' test', marker='v',linestyle='--')

# Customize the plot
plt.title("Learning Curves of 5 best NN Models(Loss)")
plt.xlabel("Epochs")
plt.ylabel("Loss Categorical crossentropy")
plt.legend(loc='upper right')
plt.grid(True)
legend_handles, legend_labels = plt.gca().get_legend_handles_labels()
plt.legend(legend_handles, legend_labels, title="Model Type")
#plt.show()
plt.savefig('src/NN/plots/together/loss_models5.png')
plt.clf

#################################################################

#Plot for the accuracies
# Create a line plot for each model
plt.figure(figsize=(10, 6))
for i, name in enumerate(model_names):
    plt.plot(accuracies_list[i], label=(str(name)+' training'), marker='x')
    plt.plot(val_accuracies_list[i], label=str(name)+' test', marker='v',linestyle='--')

# Customize the plot
plt.title("Learning Curves of 5 best NN Models(Accuracy)")
plt.xlabel("Epochs")
plt.ylabel("Categorical accuracy")
plt.legend(loc='upper right')
plt.grid(True)
#plt.show()
plt.savefig('src/NN/plots/together/acc_models5.png')
plt.clf