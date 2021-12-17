time=$(date "+%Y-%m-%d-%H:%M:%S")
echo $time
time=$(date "+%Y-%m-%d-%H-%M")
name="CodeMsgContext-mean"
mkdir -p out_deepfix/${name}
python3 -u main_deepfix.py -o ${name} -G 1 train \
   configs/base_trans.yml configs/data-deepfix/err-data-multi-transformer.yml \
 configs/model-code-compiler/trans-code-msg-context-multi-class.yml | tee 'train_CodeMsgContext-mean-'$time'.txt'
python3 -u main_deepfix.py -o ${name} -G 1 test -l out_deepfix/$name/110000\
   configs/base_trans.yml configs/data-deepfix/err-data-multi-transformer.yml \
 configs/model-code-compiler/trans-code-msg-context-multi-class.yml | tee 'test_CodeMsgContext-mean-'$time'.txt'
#python3 -u main_deepfix.py -o ${name} -G 7 test -l out_deepfix/$name/35000\
#    configs/base-orig.yml  configs/data-deepfix/err-data-multi-err.yml \
#    configs/model-code-compiler/2l-graph--dec-attn-all-combo-msg.yml | tee -a 'train_multi_err-'$time'.txt'