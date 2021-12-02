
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
src_paths='.'+os.sep+'err-data-compiler--auto-corrupt--orig-deepfix'
data_path='.'+os.sep+'err-data-compiler--1edit--orig-deepfix'

if __name__ == '__main__':
    # if not os.path.exists(data_path):
    #     os.mkdir(data_path)
    for raw_path in raw_paths:
        dir_list = glob.glob(src_paths + '/*/*')
        for i in range(0, 5):
            path = raw_path + os.sep + 'bin' + str(i)
            if not os.path.exists(path):
                os.mkdir(path)
        with tqdm(total=len(dir_list)) as bar:
            for dir in dir_list:
                probname = os.path.split(dir)[-1]
                temp_path = os.path.split(dir)[-2]
                binname = os.path.split(temp_path)[-1]
                if not os.path.exists(raw_path+os.sep+binname+os.sep+probname):
                    shutil.copytree(raw_path+os.sep+probname, raw_path+os.sep+binname+os.sep+probname)
                bar.update(1)

        # raw_set=raw_set[14580:]

        # print(list_dword,file=open('wordlist.txt','w'))
        # print(oneline,other)
