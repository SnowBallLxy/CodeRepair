
import os
import glob
from tqdm import tqdm
import random
import shutil
import json
# raw_paths=['.'+os.sep+'err-data-compiler--lex--class-deepfix',
#           '.'+os.sep+'err-data-compiler--decl--class-deepfix',
#           '.'+os.sep+'err-data-compiler--syntaxcontrol--class-deepfix',
#           '.'+os.sep+'err-data-compiler--syntaxstmt--class-deepfix',
#           '.'+os.sep+'err-data-compiler--syntaxstruct--class-deepfix']
raw_paths=['.'+os.sep+'err-data-multi-err-nmlz']
if __name__ == '__main__':
    for raw_path in raw_paths:
        file_set = glob.glob(raw_path + '/bin4/*/*')
        action_key = []
        oneline = 0
        other = 0
        list_dword = []
        gold_code = ''
        mod_code = ''
        random.seed(235)
        random.shuffle(file_set)
        # slice = random.sample(file_set, 10000)
        # file_set=random.sample(file_set,3000)
        num = 0
        # raw_set=raw_set[14580:]
        with tqdm(total=len(file_set)) as bar:
            for file in file_set:
                raw_obj = json.load(open(file, 'r'))
                file_name = os.path.split(file)[-1]
                final_path = os.path.split(file)[-2]
                final_dir = os.path.split(final_path)[-1]
                dst_path = raw_path + os.sep + 'dev'
                if not os.path.exists(dst_path):
                    os.mkdir(dst_path)
                dst_path = raw_path + os.sep + 'dev' + os.sep + final_dir
                if not os.path.exists(dst_path):
                    os.mkdir(dst_path)
                dstfile = dst_path + os.sep + file_name
                shutil.copy(file, dstfile)
                num += len(raw_obj['errors'])
                if num>2000:
                    break
                bar.update(1)

        # print(list_dword,file=open('wordlist.txt','w'))
        # print(oneline,other)
