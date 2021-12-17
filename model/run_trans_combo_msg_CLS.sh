time=$(date "+%Y-%m-%d-%H:%M:%S")
echo $time
time=$(date "+%Y-%m-%d-%H-%M")
name="trans-combo-msg-CLS"
mkdir -p out_deepfix/${name}
#python3 -u main_deepfix.py -o ${name} -G 0 train \
#   configs/base_trans.yml configs/data-deepfix/err-data-multi-transformer.yml \
# configs/model-combo-code-msg/trans-combo-msg-multi-class.yml | tee 'train_trans-combo-msg-CLS-'$time'.txt'
python3 -u main_deepfix.py -o ${name} -G 0 test -l out_deepfix/$name/230000\
   configs/base_trans.yml configs/data-deepfix/err-data-multi-transformer.yml \
 configs/model-combo-code-msg/trans-combo-msg-multi-class.yml | tee 'test_trans-combo-msg-CLS-'$time'.txt'