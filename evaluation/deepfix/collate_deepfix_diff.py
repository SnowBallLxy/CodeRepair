import os, json, glob, subprocess
import shutil
from tqdm import tqdm

passed = []
not_passed = []
subpath1="code-compiler--2l-graph--finetune"
# subpath2="code-compiler--2l-graph-change-loss"
subpath2="code-compiler--2l-graph-change-loss-orig"
# set=glob.glob("./out/code-compiler--2l-graph/prob*-*")


# set=glob.glob("./out/code-compiler-1edit/dev-prog*-*")
# set=glob.glob("./out/code-compiler--2l-graph-change-loss-orig/prob*-*")
set1=glob.glob("./no_pass/"+subpath1+"/prob*-*")
set2=glob.glob("./no_pass/"+subpath2+"/prob*-*")
set1=(os.path.split(i)[-1] for i in set1)
set2=(os.path.split(i)[-1] for i in set2)
set1=set(set1)
set2=set(set2)
set3=set1&set2
print("just "+subpath1,len(set1-set3))
print(set1-set3,file=open('set1.txt','w'))
print("just "+subpath2,len(set2-set3))
print(set2-set3,file=open('set2.txt','w'))
print("& ",len(set3))
print(set3,file=open('set1&set2.txt','w'))
