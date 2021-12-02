#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys, os, shutil, re, argparse, json, random, glob
from collections import defaultdict, Counter, OrderedDict
import shutil
sys.path.append("../utils")
from code_process import tokenize_code, tokenize_err_msg
data_dir = '.'+os.sep+'err-data-multi-err-nmlz'
vocab_dir = "err-vocab-multi-err-nmlz"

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
            code_tokens.update(line['code_normalized'].split())  # CHANGED
        for err in data['errors']:
            for mod_code_ in err['mod_normalized']:  # CHANGED
                code_tokens.update(mod_code_.split())
            if 'err' in err:
                for err_msg in err['err']:
                    msg_tokens.update(tokenize_err_msg(err_msg['err_msg']))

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


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('-v', '--verbose', action='store_true')
    parser.add_argument('--indir1',default=data_dir)
    parser.add_argument('--outdir',default=vocab_dir)
    args = parser.parse_args()
    print(args.outdir)
    assert os.path.isdir(args.indir1)
    # assert os.path.isdir(args.outdir)
    if not os.path.exists(args.outdir):
        os.mkdir(args.outdir)
    filenames = sorted(glob.glob(os.path.join(args.indir1, '*/*/*.json')))
    print(len(filenames))
    processor = Processor(args)
    # processor.load_spoc_vocab()

    for i, filename in enumerate(filenames):
        if (i + 1) % 100 == 0:
            print('({} / {}) Processing {}'.format(i + 1, len(filenames), filename))
        with open(filename) as fin:
            try:
                data = json.load(fin)
            except json.decoder.JSONDecodeError:
                os.remove(filename)
                print("remove "+filename)
                continue
        processor.process(data)

    processor.dump()


if __name__ == '__main__':
    main()
