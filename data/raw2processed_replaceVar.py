import json
import os
import glob
from tqdm import tqdm
import re
import difflib
from compiler import Lexer

from joblib import Parallel, delayed
TEXT_TOKENIZER = re.compile(r'\w+|[^\w\s]', re.UNICODE)


def tokenize_text(text):
    return TEXT_TOKENIZER.findall(text)

def tokenize_err_msg(text):
    return TEXT_TOKENIZER.findall(text)

def process(i,json_set):
    for json_path in tqdm(json_set,desc='slice'+str(i),mininterval=30):
        try:
            raw_obj = json.load(open(json_path, 'r', encoding='utf-8'))
        except json.decoder.JSONDecodeError:
            print(json_path)
        filename = os.path.split(json_path)[-1]
        unique_id = filename.replace('.json', '')
        temp_path = os.path.split(json_path)[-2]
        probname = os.path.split(temp_path)[-1]
        temp_path = os.path.split(temp_path)[-2]
        binname = os.path.split(temp_path)[-1]
        gold_code = ''
        for line in raw_obj['lines']:
            text = line['code']
            text = re.sub('//.*$', '', text)
            gold_code += text + "\n"
        lexer = Lexer(gold_code)
        flaglex = lexer.main()
        if flaglex == 0:
            print(json_path)
            print(gold_code)
            continue
        gold_vars , gold_funcs= lexer.get_varaible()
        temp = {}
        for i, var in enumerate(gold_vars):
            temp[var.value] = '_<var' + str(i) + '>_'
        for i, var in enumerate(gold_funcs):
            temp[var.value] = '_<func' + str(i) + '>_'
        gold_vars = temp
        for line in raw_obj['lines']:
            text = line['code_anonymized']
            tokens = text.split()
            new_text = ''
            idx = 0
            for token in tokens:
                idx += 1
                if token in gold_vars.keys():
                    new_text += gold_vars[token]
                else:
                    new_text += token
                if idx != len(tokens): new_text += ' '
            line['code_normalized'] = new_text
        raw_obj['vars'] = gold_vars
        for error in raw_obj['errors']:
            list_mod = error['mod_code_anonymized']
            list_nmlz = []
            for mod in list_mod:
                tokens = mod.split()
                new_text = ''
                idx = 0
                for token in tokens:
                    idx += 1
                    if token in gold_vars.keys():
                        new_text += gold_vars[token]
                    else:
                        new_text += token
                    if idx != len(tokens): new_text += ' '
                list_nmlz.append(new_text)
            error['mod_normalized'] = list_nmlz
            for err_msg in error['err']:
                for var in gold_vars.keys():
                    err_msg['err_msg'] = str.replace(err_msg['err_msg'], '‘' + var + '’', '‘' + gold_vars[var] + '’')

        #     num_line=error['mod_line'] = error['mod_line'][0]
        #     error['mod_code'] = error['mod_code'][0]
        #     error['mod_code_anonymized'] = error['mod_code_anonymized'][0]
        #     error['action_name_list']={error['mod_line']:error['action_name_list'][str(error['mod_line'])]}
        #     mod_code=''
        #     for line in raw_obj['lines']:
        #         if line['line'] == error['mod_line']:
        #             text = error['mod_code']
        #             text = re.sub('//.*$', '', text)
        #             mod_code += text+'\n'
        #         else:
        #             text = line['code']
        #             text = re.sub('//.*$', '', text)
        #             mod_code += text+'\n'
        #     lexer = Lexer(mod_code)
        #     lexer.main()
        #     mod_vars = lexer.get_varaible()
        #     temp = {}
        #     for i, var in enumerate(mod_vars):
        #         temp[var.value] = '_<var' + str(i) + '>_'
        #     mod_vars = temp
        #     error['vars'] = mod_vars
        #     gold_vars_set=set(gold_vars.keys())
        #     mod_vars_set=set(mod_vars.keys())
        #     if gold_vars_set==mod_vars_set:
        #         oneline+=1
        #     else:
        #         other+=1
        # print('not match')
        temp_dic = json_path.split(os.sep)[2]
        if not os.path.exists(data_path + os.sep + temp_dic):
            os.mkdir(data_path + os.sep + temp_dic)
        if not os.path.exists(data_path + os.sep + temp_dic + os.sep + raw_obj['meta']['probid']):
            os.mkdir(data_path + os.sep + temp_dic + os.sep + raw_obj['meta']['probid'])
        new_path = data_path + os.sep + binname + os.sep + probname + os.sep + filename
        json.dump(raw_obj, open(new_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)


raw_path='.'+os.sep+'err-data-multi-err-codeforce'
data_path='.'+os.sep+'err-data-multi-err-codeforce-nmlz'
# vocab_path='.'+os.sep+'err_vocab_deepfix'



if __name__ == '__main__':
    if not os.path.exists(data_path):
        os.mkdir(data_path)
    raw_set=glob.glob(raw_path+'/*/*.json')
    action_key=[]
    oneline=0
    other=0
    list_dword=[]
    gold_code=''
    mod_code=''
    # raw_set=raw_set[14580:]
    for json_path in raw_set:
        filename = os.path.split(json_path)[-1]
        unique_id = filename.replace('.json', '')
        temp_path = os.path.split(json_path)[-2]
        probname = os.path.split(temp_path)[-1]
        temp_path = os.path.split(temp_path)[-2]
        binname = os.path.split(temp_path)[-1]
        if not os.path.exists(data_path + os.sep + binname):
            os.mkdir(data_path + os.sep + binname)
        if not os.path.exists(data_path + os.sep + binname + os.sep + probname):
            os.mkdir(data_path + os.sep + binname + os.sep + probname)
    job_num=1
    devide_list=[[] for i in range(job_num)]
    for i,item in enumerate(raw_set):
        devide_list[i%job_num].append(item)
    # raw_set=raw_set[14580:]
    Parallel(n_jobs=job_num)(
        delayed(process)(i,json_set) for (i,json_set) in enumerate(devide_list))
