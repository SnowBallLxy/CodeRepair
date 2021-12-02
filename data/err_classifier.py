import json
import os
import glob
from tqdm import tqdm
import re
import difflib
from compiler import Lexer
from collections import defaultdict, Counter, OrderedDict
from clang.cindex import Config
from clang.cindex import Index

TEXT_TOKENIZER = re.compile(r'\w+|[^\w\s]', re.UNICODE)


def tokenize_text(text):
    return TEXT_TOKENIZER.findall(text)

def tokenize_err_msg(text):
    return TEXT_TOKENIZER.findall(text)

class Processor(object):
    def __init__(self, args):
        self.args = args
        self.text_vocab = Counter()
        self.code_vocab = Counter()
        self.msg_vocab = Counter()
        self.combined_vocab = Counter()

    def process(self, data):
        text_tokens = set()
        code_tokens = set()
        msg_tokens = set()
        for line in data['lines']:
            if line['text'] != 'DUMMY':
                text_tokens.update(line['text'].split())
            code_tokens.update(line['code_anonymized'].split()) #CHANGED
        for err in data['errors']:
            for mod_code_ in err['mod_code_anonymized']: #CHANGED
                code_tokens.update(mod_code_.split())
            if 'err_msg' in err:
                msg_tokens.update(tokenize_err_msg(err['err_msg']))

        self.text_vocab.update(text_tokens)
        self.code_vocab.update(code_tokens)
        self.msg_vocab.update(msg_tokens)
        self.combined_vocab.update(text_tokens | code_tokens | msg_tokens)

    def dump(self):
        with open(os.path.join(self.args.outdir, 'text.vocab'), 'w') as fout:
            json.dump(OrderedDict(self.text_vocab.most_common()), fout,indent=2)
        with open(os.path.join(self.args.outdir, 'code.vocab'), 'w') as fout:
            json.dump(OrderedDict(self.code_vocab.most_common()), fout,indent=2)
        with open(os.path.join(self.args.outdir, 'msg.vocab'), 'w') as fout:
            json.dump(OrderedDict(self.msg_vocab.most_common()), fout,indent=2)
        with open(os.path.join(self.args.outdir, 'combined.vocab'), 'w') as fout:
            json.dump(OrderedDict(self.combined_vocab.most_common()), fout,indent=2)


raw_path='.'+os.sep+'err-data-compiler-deepfix-normalized'
data_path='.'+os.sep+'err_replaceVar_processed'
# vocab_path='.'+os.sep+'err_vocab_deepfix'



if __name__ == '__main__':
    if not os.path.exists(data_path):
        os.mkdir(data_path)
    raw_set=glob.glob(raw_path+'/*/*/*.json')
    action_key=[]
    oneline=0
    other=0
    list_dword=[]
    gold_code=''
    mod_code=''
    
    with tqdm(total=len(raw_set)) as bar:
        for json_path in raw_set:
            try:
                raw_obj=json.load(open(json_path,'r'))
            except json.decoder.JSONDecodeError:
                print(json_path)
            gold_code = ''
            for error in raw_obj['errors']:

            temp_dic=json_path.split(os.sep)[2]
            if not os.path.exists(data_path + os.sep + temp_dic):
                os.mkdir(data_path + os.sep + temp_dic)
            if not os.path.exists(data_path + os.sep + temp_dic+os.sep + raw_obj['meta']['probid']):
                os.mkdir(data_path + os.sep + temp_dic+os.sep + raw_obj['meta']['probid'])
            json.dump(raw_obj, fp=open(
                data_path + os.sep + temp_dic+os.sep + raw_obj['meta']['probid'] + os.sep + raw_obj['meta']['subid'] + '.json', 'w'),
                      indent=4)
            bar.update(1)
        # print(list_dword,file=open('wordlist.txt','w'))
        print(oneline,other)
