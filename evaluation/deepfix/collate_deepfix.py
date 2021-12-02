import os, json, glob, subprocess
import shutil
from tqdm import tqdm

passed = []
not_passed = []
# subpath="code-compiler--2l-graph--finetune"
subpath="code-compiler--2l-graph-change-loss"
# subpath="code-compiler--2l-graph-change-loss-orig"
# set=glob.glob("./out/code-compiler--2l-graph/prob*-*")


# set=glob.glob("./out/code-compiler-1edit/dev-prog*-*")
# set=glob.glob("./out/code-compiler--2l-graph-change-loss-orig/prob*-*")
set=glob.glob("./out/"+subpath+"/prob*-*")
if not os.path.exists('./no_pass'):
	os.mkdir('./no_pass')
if not os.path.exists('./no_pass/'+subpath):
	os.mkdir('./no_pass/'+subpath)
os.system('rm no_pass/'+subpath+'/*')
with tqdm(total=len(set)) as bar:
	for x in set:
		if os.path.exists(os.path.join(x, "error_localize_edit.txt")):
			unique_id = os.path.basename(x)
			if os.path.exists(os.path.join(x, 'compiled.txt')):
				passed.append(x)
			else:
				not_passed.append(x)
				shutil.copy(os.path.join(x, "error_localize_edit.txt"),os.path.join('./no_pass/'+subpath,os.path.split(x)[-1]+'.txt'))
				name = os.path.split(x)[-1]
				probid= name.split('-')[0]
				prog=name.split('-')[1]
				usr=name.split('-')[2]
				# if not os.path.exists('../../raw_data/no_pass/'+probid):
				# 	os.mkdir('../../raw_data/no_pass/'+probid)
				# shutil.copy(os.path.join("../../raw_data/deepfix_data/"+probid+"/erroneous",prog+'-'+usr+'.c'),os.path.join('../../raw_data/no_pass/'+probid,prog+'-'+usr+'.c'))
		else:
			print(x)
		bar.update(1)
total_num_examples = len(passed) + len(not_passed)
print ("#passed: {}  #failed: {}".format(len(passed), len(not_passed)))
print ("acc:\t{:.3f}".format((len(passed) + 0.) / total_num_examples))
