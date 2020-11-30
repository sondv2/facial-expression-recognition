import os

import numpy as np

from tqdm import tqdm
import cv2
from keras.utils import np_utils, to_categorical
from sklearn.model_selection import train_test_split
from config import inputsize, train_data, n_class


def one_hot_encode(y):
    # one hot encode outputs
    y = np_utils.to_categorical(y)
    num_classes = y.shape[1]
    return y, num_classes


def normalize(value, min_val, max_val):
    if min_val == max_val:
        normalized = 0
    else:
        normalized = (value - min_val) / (max_val - min_val)
    return normalized


def load_datasets(dataset=train_data, inputsize=inputsize):
    X, Y = [], []
    emotion_tag = {'angry': 0, 'disgust': 1, 'fear': 2, 'happy': 3, 'sad': 4, 'surprise': 5, 'neutral': 6}
    with open(dataset) as file:
        lines = file.readlines()

    for line in tqdm(lines[1:]):
        line = line.replace('"', '')
        emotion, img = line.split(",")  # emotion(0-6),img(pixel data seperate by " ",usage:)
        val = img.split(' ')  # pixel as number in a list

        pixels = np.array(val, 'float32')  # list becauses a numpy array
        min_num = np.min(pixels)
        max_num = np.max(pixels)
        for i in range(pixels.size):
            pixels[i] = normalize(pixels[i], min_num, max_num)  # normalization process

        pixels = pixels.astype('float32')
        reshaped_pixels = pixels.reshape(48, 48, 1)  # reshape into (48,48,1)
        emotion = to_categorical(emotion, n_class)

        Y.append(emotion)
        X.append(reshaped_pixels)

    Y = np.array(Y)
    X = np.array(X)

    return X, Y


def get_data_size(dataset):
    total = 0
    label = os.listdir(dataset)
    for image_label in label:
        images = os.listdir(os.path.join(dataset, image_label))
        total += len(images)
    return total
