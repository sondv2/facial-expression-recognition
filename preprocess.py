# This preprocessing portion of the code is provided by foamliu on his github repo
# https://github.com/foamliu/Car-Recognition/blob/master/pre-process.py

import os
import random
import shutil
import tarfile
import zipfile
import cv2 as cv
import numpy as np
import scipy.io
from console_progressbar import ProgressBar
import pandas as pd
from shutil import copy
from config import train_split
def ensure_folder(folder):
    if not os.path.exists(folder):
        os.makedirs(folder)

if __name__ == '__main__':
    # parameters
    img_width, img_height = 224, 224

    print('Extracting dog-breed-identification.zip...')
    if not os.path.exists('data/source/'):
        with zipfile.ZipFile('data/dog-breed-identification.zip', 'r') as zip_ref:
            zip_ref.extractall('data/source/')

    ensure_folder('data/train')
    ensure_folder('data/valid')
    if os.path.exists('data/test'):
        os.rmdir('data/test')

    df = pd.read_csv('data/source/labels.csv')
    num_samples = len(df)

    num_train = int(round(num_samples * train_split))
    train_indexes = random.sample(range(num_samples), num_train)
    pb = ProgressBar(total=100, prefix='Save train data', suffix='', decimals=3, length=50, fill='=')
    for i, (fname, breed) in df.iterrows():
        src_path = os.path.join('data/source/train/', fname) + '.jpg'

        if i in train_indexes:
            dst_folder = 'data/train'
        else:
            dst_folder = 'data/valid'
        ensure_folder(os.path.join(dst_folder, breed))
        dst_path = os.path.join(dst_folder, breed)
        copy(src_path, dst_path)
        print("{} -> {}".format(fname, breed))
        pb.print_progress_bar((i + 1) * 100 / num_samples)
    shutil.copytree('data/source/test/', 'data/test/')
    # clean up
    # shutil.rmtree('data/source/')

