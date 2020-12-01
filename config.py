from keras import backend as K
from fine_tune_efficientnet import fine_tune

# model_type = 'Xception'
model_type = 'customize'
# model_type = 'ResNet50'
# model_type = 'ResNet152'
# model_type = 'ResNet101'
# model_type = 'EfficientNetB3'
project_name = 'facial-expression-recognition'
train_data = 'data/fer2013/fer2013.csv'
valid_data = 'data/valid/'
model_save = 'model_save/'
n_class = 7
epochs = 40
batch_size = 256
train_split = 0.7
image_width, image_height = 48, 48
# define the input_shape
if K.image_data_format() == 'channels_first':
    inputshape = (1, image_width, image_height)
else:
    inputshape = (image_width, image_height, 1)

inputsize = (image_width, image_height)

gpus = 1
multi_gpu_flag = False
lr = 1e-5
patience = 20
