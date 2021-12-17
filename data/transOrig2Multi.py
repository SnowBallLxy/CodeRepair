import json,subprocess
import os
import glob
from tqdm import tqdm
import re
import copy
import argparse
import sys
from joblib import Parallel, delayed
sys.path.append("../utils")
from code_process import parse_all_err, filter_error_message, fix_strings, fix_strings_one_whitespace, remove_braces_gold
from compilation import err, pass_test, compile_check
raw_path='.'+os.sep+'err-data-compiler--auto-corrupt--codeforce--deepfix-style'
data_path='.'+os.sep+'err-data-multi-err-codeforce'
# vocab_path='.'+os.sep+'err_vocab_deepfix'
import clang.cindex
from clang.cindex import Config
from clang.cindex import Cursor
from clang.cindex import CursorKind
from clang.cindex import TokenKind
Config.set_library_file("/usr/local/llvm/lib/libclang.so")
def process(i,json_set):
    for json_path in tqdm(json_set,desc='slice'+str(i),mininterval=30):
        if os.path.exists(data_path+os.sep+json_path[1:]):
            continue
        try:
            raw_obj = json.load(open(json_path, 'r', encoding='utf-8'))
        except json.decoder.JSONDecodeError:
            print(json_path)
        code_list = []
        filename = os.path.split(json_path)[-1]
        unique_id = filename.replace('.json', '')
        temp_path = os.path.split(json_path)[-2]
        probname = os.path.split(temp_path)[-1]
        temp_path = os.path.split(temp_path)[-2]
        binname = os.path.split(temp_path)[-1]
        for line in raw_obj['lines']:
            code_list.append(line['code'] + '\n')
        remove_list=[]
        for i,error in enumerate(raw_obj['errors']):
            temp_code = copy.deepcopy(code_list)
            for idx, line in zip(error['mod_line'], error['mod_code']):
                temp_code[idx] = line + "\n"
            code = "".join(temp_code)
            # print(code, file=open('temp.cpp', 'w'))
            # index = clang.cindex.Index.create()
            # tu = index.parse('temp.cpp')
            # cursor = tu.cursor
            # tokens = cursor.get_tokens()
            # gold_vars = []
            # gold_funcs = []
            # for token in tokens:
            #     print(token.spelling, token.kind, token.cursor.kind)
            #     if token.kind == TokenKind.IDENTIFIER and token.cursor.kind == CursorKind.VAR_DECL:
            #         gold_vars.append(token.spelling)
            #     if token.kind == TokenKind.IDENTIFIER and token.cursor.kind == CursorKind.FUNCTION_DECL:
            #         if token.spelling != 'main':
            #             gold_funcs.append(token.spelling)
            passed, error_flag, error_message = compile_check(ARGS, code, probname, unique_id, None)
            # subprocess.run("rm *.o *.cpp", shell=True, timeout=ARGS.gcc_timeout, stderr=subprocess.PIPE)
            if passed == pass_test.none and error_flag == err.compile_err:
                error_message = filter_error_message(error_message, probname+'-'+unique_id)
                err_obj = parse_all_err(error_message, line_offset=1)
                error['err'] = err_obj
                error.pop('err_line')
                error.pop('err_msg')
                mod_line_struct=[]
                for (line,actions) in error['action_name_list'].items():
                    for action in actions:
                        if str.find(action,'{')!=-1 or str.find(action,'}')!=-1:
                            mod_line_struct.append(line)
                error['mod_line_struct']=mod_line_struct
                if len(err_obj) == 0:
                    remove_list.append(error)
                    print('remove')
            else:
                remove_list.append(error)
                print('remove')
        for i in remove_list:
            raw_obj['errors'].remove(i)
        new_path = data_path + os.sep + binname + os.sep + probname + os.sep + filename
        command = "rm {}.cpp {}.o".format(probname+'-'+unique_id,probname+'-'+unique_id)
        subprocess.run(command, shell=True, timeout=ARGS.gcc_timeout, stderr=subprocess.PIPE)
        json.dump(raw_obj, open(new_path, 'w', encoding='utf-8'),ensure_ascii=False, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-T', '--gcc-timeout', type=int, default=3000,
                        help='Timeout for compilation (in seconds)')

    global ARGS
    ARGS = parser.parse_args()
    if not os.path.exists(data_path):
        os.mkdir(data_path)
    raw_set=glob.glob(raw_path+'/*/*.json')
    action_key=[]
    oneline=0
    other=0
    list_dword=[]
    gold_code=''
    mod_code=''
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
    job_num=64
    devide_list=[[] for i in range(job_num)]
    for i,item in enumerate(raw_set):
        devide_list[i%job_num].append(item)
    # raw_set=raw_set[14580:]
    job_num=1
    start=0
    stop=1
    devide_list=devide_list[start:stop]
    print(start,'-',stop-1)
    Parallel(n_jobs=job_num)(
        delayed(process)(i,json_set) for (i,json_set) in enumerate(devide_list))

