time=$(date "+%Y-%m-%d-%H:%M:%S")
echo $time
time=$(date "+%Y-%m-%d-%H-%M")
name="CodeAndMsg-mean"
mkdir -p out_deepfix/${name}
python3 -u main_deepfix.py -o ${name} -G 2 train \
   configs/base_trans.yml configs/data-deepfix/err-data-multi-transformer.yml \
 configs/model-code-compiler/trans-code-msg-multi-class.yml | tee 'train_CodeAndMsg-mean-'$time'.txt'
python3 -u main_deepfix.py -o ${name} -G 2 test -l out_deepfix/$name/110000\
   configs/base_trans.yml configs/data-deepfix/err-data-multi-transformer.yml \
 configs/model-code-compiler/trans-code-msg-multi-class.yml | tee 'test_CodeAndMsg-mean-'$time'.txt'
#python3 -u main_deepfix.py -o ${name} -G 7 test -l out_deepfix/$name/35000\
#    configs/base-orig.yml  configs/data-deepfix/err-data-multi-err.yml \
#    configs/model-code-compiler/2l-graph--dec-attn-all-combo-msg.yml | tee -a 'train_multi_err-'$time'.txt'