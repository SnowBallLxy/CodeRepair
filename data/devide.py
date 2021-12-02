
import os
import glob
from tqdm import tqdm
import random
import shutil
# raw_paths=['.'+os.sep+'err-data-compiler--lex--class-deepfix',
#           '.'+os.sep+'err-data-compiler--decl--class-deepfix',
#           '.'+os.sep+'err-data-compiler--syntaxcontrol--class-deepfix',
#           '.'+os.sep+'err-data-compiler--syntaxstmt--class-deepfix',
#           '.'+os.sep+'err-data-compiler--syntaxstruct--class-deepfix']
raw_paths=['.'+os.sep+'err-data-compiler--multi--err-deepfix']
data_path='.'+os.sep+'err-data-compiler--1edit--orig-deepfix'

if __name__ == '__main__':
    # if not os.path.exists(data_path):
    #     os.mkdir(data_path)
    for raw_path in raw_paths:
        dir_list = glob.glob(raw_path + '/*')
        dir_set = set(dir_list)
        sum = len(dir_set)
        random.seed(235)
        slices = []
        slice = random.sample(dir_set, sum // 5)
        slices.append(slice)
        dir_set = dir_set - set(slice)
        slice = random.sample(dir_set, sum // 5)
        slices.append(slice)
        dir_set = dir_set - set(slice)
        slice = random.sample(dir_set, sum // 5)
        slices.append(slice)
        dir_set = dir_set - set(slice)
        slice = random.sample(dir_set, sum // 5)
        slices.append(slice)
        dir_set = dir_set - set(slice)
        slice4 = list(dir_set)
        slices.append(slice4)
        # raw_set=raw_set[14580:]
        with tqdm(total=len(dir_list)) as bar:
            for i, slice in enumerate(slices):
                path = raw_path + os.sep + 'bin' + str(i)
                os.mkdir(path)
                for dir in slice:
                    shutil.move(dir, path)
                    bar.update(1)
        # print(list_dword,file=open('wordlist.txt','w'))
        # print(oneline,other)
