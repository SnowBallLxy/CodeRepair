import json
import os
import glob
from tqdm import tqdm
import re
import copy

raw_path='.'+os.sep+'err-data-compiler--multi--err-deepfix'
data_path='..'+os.sep+'raw_data'+os.sep+'multi_err'
# vocab_path='.'+os.sep+'err_vocab_deepfix'



if __name__ == '__main__':
    if not os.path.exists(data_path):
        os.mkdir(data_path)
    raw_set=glob.glob(raw_path+'/bin4/*/*.json')
    action_key=[]
    oneline=0
    other=0
    list_dword=[]
    gold_code=''
    mod_code=''
    # raw_set=raw_set[14580:]
    with tqdm(total=len(raw_set)) as bar:
        for json_path in raw_set:
            try:
                raw_obj=json.load(open(json_path,'r',encoding='utf-8'))
            except json.decoder.JSONDecodeError:
                print(json_path)
            err_idx=0
            gold_code = ''
            code_list=[]
            filename=os.path.split(json_path)[-1]
            json_path=os.path.split(json_path)[-2]
            probid=os.path.split(json_path)[-1]
            prob_path=data_path + os.sep + probid
            if not os.path.exists(prob_path):
                os.mkdir(prob_path)
            filename=filename.replace('.json','')
            for line in raw_obj['lines']:
                code_list.append(line['code']+'\n')
            for error in raw_obj['errors']:
                temp_code = copy.deepcopy(code_list)
                for i,line in zip(error['mod_line'],error['mod_code']):
                    temp_code[i] = line + "\n"
                code="".join(temp_code)

            bar.update(1)
        # print(list_dword,file=open('wordlist.txt','w'))
        print(oneline,other)
