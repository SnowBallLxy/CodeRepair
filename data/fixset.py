import json
import os
import glob
from tqdm import tqdm
import re
import difflib
# raw_paths=['.'+os.sep+'err-data-compiler--lex--class-deepfix',
#           '.'+os.sep+'err-data-compiler--decl--class-deepfix',
#           '.'+os.sep+'err-data-compiler--syntaxcontrol--class-deepfix',
#           '.'+os.sep+'err-data-compiler--syntaxstmt--class-deepfix',
#           '.'+os.sep+'err-data-compiler--syntaxstruct--class-deepfix']
raw_paths=['.'+os.sep+'err-data-compiler--multi--err-deepfix']
# vocab_path='.'+os.sep+'err_vocab_deepfix'



if __name__ == '__main__':
    for raw_path in raw_paths:
        raw_set = glob.glob(raw_path + '/*/*/*.json')
        action_key = []
        oneline = 0
        other = 0
        list_dword = []
        gold_code = ''
        mod_code = ''
        err_list = []
        num = 0
        with tqdm(total=len(raw_set)) as bar:
            for json_path in raw_set:
                try:
                    raw_obj = json.load(open(json_path, 'r'))
                except json.decoder.JSONDecodeError:
                    os.remove(json_path)
                    print(json_path)
                for error in raw_obj['errors']:
                    for type in error['mod_line_type']:
                        for item in type:
                            if item not in error['mod_line']:
                                type.remove(item)
                json.dump(raw_obj, (open(json_path, 'w')), ensure_ascii=False, indent=2)
                bar.update(1)
