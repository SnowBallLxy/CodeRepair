import csv
import json
import random, re
import os
from collections import namedtuple

import numpy as np
import warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
import torch.optim as optim
from tqdm import tqdm
import sys
sys.path.append("../utils")
from compilation import compile_check
from repairer.data import create_dataset
from repairer.metadata import Metadata
from repairer.model import create_model
from repairer.utils import Stats, try_gpu
from repairer.utils import (
    batch_iter, PAD, PAD_INDEX, UNK, UNK_INDEX, BOS, BOS_INDEX, EOS, EOS_INDEX,
    tokenize_err_msg,
)
import socket
print(socket.gethostname())
GCCARG = namedtuple('GCCARG', [
    'gcc_timeout'  # list[int]: code token indices (empty list = to be populated)
])
# DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class Experiment(object):

    def __init__(self, config, outputter, gpu, load_prefix=None, seed=None, force_cpu=False):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
        # torch.cuda.set_device(int(gpu))
        print(os.environ["CUDA_VISIBLE_DEVICES"])
        print("current GPU",torch.cuda.get_device_name())
        self.config = config
        self.add_text = False #used when adapting a model without text (pseudocode) to one with text
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
        self.outputter = outputter
        self.meta = Metadata(config)
        if load_prefix:
            if load_prefix.endswith("-add_text"):
                self.add_text = True
                load_prefix = load_prefix.rstrip("-add_text")
            self.load_metadata(load_prefix)
        self.dataset = create_dataset(self.config, self.meta)
        self.create_model()
        if load_prefix:
            if self.add_text:
                self.load_model_add_text(load_prefix)
            else:
                self.load_model(load_prefix, force_cpu=force_cpu)
        else:
            self.model.initialize(self.config, self.meta)

    def close(self):
        pass

    def create_model(self):
        config = self.config
        self.model = create_model(config, self.meta)
        self.model = try_gpu(self.model)
        # self.model.to(DEVICE)
        self.optimizer = optim.Adam(self.model.parameters(),
                lr=config.train.learning_rate,
                weight_decay=config.train.l2_reg)

    def load_metadata(self, prefix):
        print('Loading metadata from {}.meta'.format(prefix))
        self.meta.load(prefix + '.meta')

    def load_model(self, prefix, force_cpu=False):
        print('Loading model from {}.model'.format(prefix))
        if force_cpu:
            state_dict = torch.load(prefix + '.model', map_location='cpu')
        else:
            state_dict = torch.load(prefix + '.model')
        self.model.load_state_dict(state_dict)

    def load_model_add_text(self, prefix):
        print('Loading model from {}.model (add_text)'.format(prefix))
        loaded_state_dict = torch.load(prefix + '.model')
        model_state = self.model.state_dict()
        state_name_to_keep = set([
                r"tok_embedder.weight",
                r"combo_mlp_pos_enc\.[.]*",
                r"code_[.]*",
                r"msg_[.]*",
                r"line_seq_embedder\.[.]*",
                r"final_mlp\.[.]*",
                r"bridge_[.]*",
                r"decoder.embedding\.[.]*",
                r"decoder.lstm\.[.]*",
                r"copy_generator.linear\.[.]*"
            ])
        for name, param in loaded_state_dict.items():
            keep = False
            for pttn_to_keep in state_name_to_keep:
                if re.match(pttn_to_keep, name):
                    param = param.data
                    model_state[name].copy_(param)
                    keep = True
                    break
            if keep:
                print ('params: keeping', name)
            else:
                print ('params: not keeping', name)

    ################################
    # Pre-Train
    def pretrain(self):
        config = self.config
        # Initial save
        self.outputter.save_model(self.meta.step, self.model, self.meta)

        max_steps = config.timing.max_steps
        progress_bar = tqdm(total=max_steps, desc='TRAIN', mininterval=20)
        progress_bar.update(self.meta.step)

        train_iter = None
        train_stats = Stats()

        while self.meta.step < max_steps:
            self.meta.step += 1
            progress_bar.update()
            train_batch = None if train_iter is None else next(train_iter, None)
            if train_batch is None:
                self.dataset.init_iter('train')
                train_iter = self.dataset.get_iter('train')
                train_batch = next(train_iter)
                assert train_batch is not None, 'No training data'
            stats = self.process_batch_class(train_batch, train=True)
            train_stats.add(stats)

            # Log the aggregate statistics
            if self.meta.step % config.timing.log_freq == 0:
                print('PRE-TRAIN @ {}: {}'.format(self.meta.step, train_stats))

            # Save the model
            if self.meta.step % config.timing.save_freq == 0 or self.meta.step == max_steps - 1:
                self.outputter.save_model(self.meta.step, self.model, self.meta)

            # Evaluate
            if self.meta.step % config.timing.eval_freq == 0:
                dev_stats = Stats()
                self.dataset.init_iter('dev')
                fout_filename = 'pred.dev.{}'.format(self.meta.step)
                fout = open(self.outputter.get_path(fout_filename), 'w')
                num = 0
                for dev_batch in tqdm(self.dataset.get_iter('dev'), desc='DEV', mininterval=60):
                    num += 1
                    if self.config.model.final_mlp.out_dim == 1:
                        stats = self.process_batch(dev_batch, train=False)
                    else:
                        stats = self.process_batch_class(dev_batch, train=False)
                    dev_stats.add(stats)
                    if num > 1000: break
                if fout: fout.close()
                print('DEV @ {}: {}'.format(self.meta.step, dev_stats))
                dev_stats.log(self.outputter.tb_logger, self.meta.step, 'pn_dev_')

        progress_bar.close()
    # # Train loop
    def train(self):
        config = self.config
        # Initial save
        self.outputter.save_model(self.meta.step, self.model, self.meta)

        max_steps = config.timing.max_steps
        progress_bar = tqdm(total=max_steps, desc='TRAIN', mininterval=20)
        progress_bar.update(self.meta.step)

        train_iter = None
        train_stats = Stats()

        while self.meta.step < max_steps:
            self.meta.step += 1
            progress_bar.update()

            train_batch = None if train_iter is None else next(train_iter, None)
            if train_batch is None:
                self.dataset.init_iter('train')
                train_iter = self.dataset.get_iter('train')
                train_batch = next(train_iter)
                assert train_batch is not None, 'No training data'
            if self.config.model.final_mlp.out_dim==1:
                stats = self.process_batch(train_batch, train=True)
            else:
                stats = self.process_batch_class(train_batch, train=True)
            train_stats.add(stats)

            # Log the aggregate statistics
            if self.meta.step % config.timing.log_freq == 0:
                print('TRAIN @ {}: {}'.format(self.meta.step, train_stats))
                train_stats.log(self.outputter.tb_logger, self.meta.step, 'pn_train_')
                train_stats = Stats()

            # Save the model
            if self.meta.step % config.timing.save_freq == 0 or self.meta.step == max_steps-1:
                self.outputter.save_model(self.meta.step, self.model, self.meta)

            # Evaluate
            if self.meta.step % config.timing.eval_freq == 0:
                dev_stats = Stats()
                self.dataset.init_iter('dev')
                fout_filename = 'pred.dev.{}'.format(self.meta.step)
                fout = open(self.outputter.get_path(fout_filename), 'w')
                num=0
                for dev_batch in tqdm(self.dataset.get_iter('dev'), desc='DEV', mininterval=60):
                    num+=1
                    if self.config.model.final_mlp.out_dim == 1:
                        stats = self.process_batch(dev_batch, train=False)
                    else:
                        stats = self.process_batch_class(dev_batch, train=False)
                    dev_stats.add(stats)
                    if num>1000:break
                if fout: fout.close()
                print('DEV @ {}: {}'.format(self.meta.step, dev_stats))
                dev_stats.log(self.outputter.tb_logger, self.meta.step, 'pn_dev_')

        progress_bar.close()

    def test(self):
        test_stats = Stats()
        self.dataset.init_iter('test')
        # print("start sum")
        # total = sum(1 for _ in self.dataset.get_iter('test'))
        # print("end sum")
        fout_filename = 'pred.test.{}'.format(self.meta.step)
        csv_fout= open(self.outputter.outdir+os.sep+'test_result.csv','w',encoding='utf-8',newline="")
        writerObj = csv.writer(csv_fout)
        writerObj.writerow(['result','info','line_num','action','errline','goldline','repair'])
        with open(self.outputter.get_path(fout_filename), 'w') as fout:
            for test_batch in tqdm(self.dataset.get_iter('test'),desc='TEST', mininterval=60):
                self.meta.step += 1
                if self.config.model.final_mlp.out_dim == 1:
                    stats = self.process_batch(test_batch, train=False)
                else:
                    stats = self.process_batch_class(test_batch, train=False,fout=writerObj)
                test_stats.add(stats)
                if self.meta.step % 1000 == 0:
                    print('TEST @ {}: {}'.format(self.meta.step, test_stats))
        print('TEST @ {}: {}'.format(self.meta.step, test_stats))
        csv_fout.close()
        test_stats.log(self.outputter.tb_logger, self.meta.step, 'pn_test_')

    def test_all(self):
        test_stats = Stats()
        self.dataset.init_iter('test')
        # print("start sum")
        # total = sum(1 for _ in self.dataset.get_iter('test'))
        # print("end sum")
        fout_filename = 'pred.test.{}'.format(self.meta.step)
        with open(self.outputter.get_path(fout_filename), 'w') as fout:
            for test_batch in tqdm(self.dataset.get_iter('test'), desc='TEST', mininterval=60):
                self.meta.step += 1
                stats = self.process_test(test_batch, train=False, fout=fout)
                test_stats.add(stats)
                if self.meta.step % 1000 == 0:
                    print('TEST @ {}: {}'.format(self.meta.step, test_stats))
        print('TEST @ {}: {}'.format(self.meta.step, test_stats))
        test_stats.log(self.outputter.tb_logger, self.meta.step, 'pn_test_')

    def test_compile(self):
        csv_fout = open(self.outputter.outdir + os.sep + 'test_result.csv', 'r', encoding='utf-8', newline="")
        length=len(csv_fout.readlines()) - 1
        csv_fout.seek(0)
        csv_reader=csv.DictReader(csv_fout)
        num=0
        correct=0
        same=0
        for line in tqdm(csv_reader,total=length):
            num+=1
            if line['result']=='False':
                same+=0
            else:
                same+=1
            passed = self.compile_process(line['info'],line['repair'],line['line_num'])
            correct+=passed
            if num%1000==0:
                print(num,same,correct,correct/num*100)
        print(num, same,correct, correct / num*100)
        return
    ################################
    # Processing a batch


    def compile_process(self, info, code,line_num):
        line_num=int(line_num)
        prob=str.split(info,'-')[0]
        json_path='../data/err-data-multi-err-nmlz/bin4/'+prob+os.sep+str.split(info,'-')[1]+'-'+str.split(info,'-')[2]+'.json'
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
        vars_dict=raw_obj['vars']
        vars_dict=dict(zip(vars_dict.values(),vars_dict.keys()))
        for line in raw_obj['lines']:
            code_list.append(line['code'] + '\n')
        new_code=[]
        number_no=0
        string_no=0
        for i in code.split():
            if i in vars_dict.keys():
                new_code.append(vars_dict[i])
            elif i =='_<number>_':
                if 'number' in raw_obj['lines'][line_num]['anonymize_dict'].keys():
                    new_code.append(raw_obj['lines'][line_num]['anonymize_dict']['number'][number_no])
                    if number_no+1 < len(raw_obj['lines'][line_num]['anonymize_dict']['number'])-1:
                        number_no+=1
                else:
                    new_code.append("0")
            elif i=='_<string>_':
                if 'string' in raw_obj['lines'][line_num]['anonymize_dict'].keys():
                    new_code.append(raw_obj['lines'][line_num]['anonymize_dict']['string'][string_no])
                    if string_no+1 < len(raw_obj['lines'][line_num]['anonymize_dict']['string'])-1:
                        string_no+=1
                else:
                    new_code.append("string")

            else:
                new_code.append(i)
        code_list[line_num]=" ".join(new_code)+'\n'
        code = ''.join(code_list)
        ARGS=GCCARG(gcc_timeout=3000)
        passed, error_flag, error_message = compile_check(ARGS, code, probname, unique_id, None)
        if error_flag == 0:
            passed=1
        else:
            passed=0
        return passed
    def process_batch(self, batch, train=False, fout=None):
        """
        Process a batch of examples.

        Args:
            batch (list[???])
            train (bool): Whether it is training or testing
            fout (file): Dump predictions to this file
        Returns:
            a Stats containing the model's statistics
        """
        stats = Stats()

        if train:
            self.optimizer.zero_grad()
            self.model.train()
            # Forward pass
            # all_enc_stuff = self.model.transformer_encode(batch)
            all_enc_stuff = self.model.forward_encode(batch)
            # logit_localize, label_localize = self.model.forward_localize(batch, all_enc_stuff)
            # logit_edit, label_edit = self.model.forward_edit(batch, all_enc_stuff, train_mode=0.5)
            # loss_localize = self.model.get_loss_localization(logit_localize, label_localize, batch)
            # loss_edit = self.model.get_loss_edit(logit_edit, label_edit, batch)
            #
            # # loss_localize = loss_localize.sum() / len(batch)
            # loss_localize = loss_localize.sum()
            # loss_edit = loss_edit.sum() / len(batch)
            # mean_loss = 0.5 * (loss_localize + loss_edit)
            #
            # stats.n = len(batch)
            # if self.config.model.final_mlp.out_dim == 1:
            #     stats.n_line = len(batch)
            # else:
            #     stats.n_line = logit_localize.shape[0] * logit_localize.shape[1]
            # stats.n_batches = 1
            # stats.loss_edit = float(loss_edit)
            # # Evaluate
            # pred_localize = self.model.get_pred_localization(logit_localize, batch)
            # pred_edit = self.model.get_pred_edit(logit_edit, batch)
            # self.dataset.evaluate(batch, [logit_localize, logit_edit, None], [pred_localize, pred_edit, None], stats,
            #                       self.config['data']['task'], fout)
            # Gradient
            if mean_loss.requires_grad:
                mean_loss.backward()
                stats.grad_norm = clip_grad_norm_(
                    self.model.parameters(),
                    self.config['train']['gradient_clip']
                )
                self.optimizer.step()
        else:
            self.model.eval()
            with torch.no_grad():

                assert len(batch) == 1
                all_enc_stuff = self.model.forward_encode(batch)
                # localize
                logit_localize, label_localize = self.model.forward_localize(batch, all_enc_stuff)
                pred_localize = self.model.get_pred_localization(logit_localize, batch)
                pred_lineno = pred_localize[0].item()  # one scalar

                # edit
                logit_edit1, label_edit1 = self.model.forward_edit(batch, all_enc_stuff, train_mode=False,
                                                                   beam_size=10)  # follow the edit_lineno given
                logit_edit2, label_edit2 = self.model.forward_edit(batch, all_enc_stuff, train_mode=False, beam_size=10,
                                                                   edit_lineno_specified=[
                                                                       pred_lineno])  # follow the edit_lineno predicted
                pred_edit1 = self.model.get_pred_edit(logit_edit1, batch, train_mode=False)
                pred_edit2 = self.model.get_pred_edit(logit_edit2, batch, train_mode=False)

                stats.n = len(batch)
                if self.config.model.final_mlp.out_dim == 1:
                    stats.n_line = len(batch)
                else:
                    stats.n_line = logit_localize.shape[0] * logit_localize.shape[1]
                stats.n_batches = 1
                stats.loss_localize = 0.
                stats.loss_edit = 0.
                logit_edit1 = torch.zeros([stats.n, 1])
                logit_edit2 = torch.zeros([stats.n, 1])

                # Evaluate
                self.dataset.evaluate(batch, [logit_localize, logit_edit1, logit_edit2],
                                      [pred_localize, pred_edit1, pred_edit2], stats, self.config['data']['task'], fout)

        return stats

    def process_batch_class(self, batch, train=False, fout=None):
        """
        Process a batch of examples.

        Args:
            batch (list[???])
            train (bool): Whether it is training or testing
            fout (file): Dump predictions to this file
        Returns:
            a Stats containing the model's statistics
        """
        stats = Stats()

        if train:
            self.optimizer.zero_grad()
            self.model.train()
            # Forward pass
            # all_enc_stuff = self.model.forward_encode(batch)
            all_enc_stuff = self.model.transformer_encode(batch)
            logit_struct, label_struct,logit_stmt, label_stmt=self.model.forward_localize_transformer(batch, all_enc_stuff)
            logit_edit, label_edit=self.model.decode_transformer(batch, all_enc_stuff)
            # loss_localize_struct = self.model.get_loss_localization(logit_struct, label_struct, batch)
            loss_localize_stmt = self.model.get_loss_localization_multi(logit_stmt, label_stmt, batch)
            loss_localize=loss_localize_stmt
            loss_edit = self.model.get_loss_edit_trans(logit_edit, label_edit)
            # loss_localize = loss_localize.sum() / (logit_stmt.shape[0]*logit_stmt.shape[1])
            loss_edit = loss_edit/len(batch)
            # all_enc_stuff = self.model.forward_encode(batch)
            # logit_localize, label_localize = self.model.forward_localize_m(batch, all_enc_stuff)
            # logit_edit, label_edit = self.model.forward_edit(batch, all_enc_stuff, train_mode=0.5)
            #
            # loss_localize = self.model.get_loss_localization_multi(logit_localize, label_localize, batch)
            # loss_edit     = self.model.get_loss_edit(logit_edit, label_edit, batch)
            #
            # # loss_localize = loss_localize.sum() / len(batch)
            # loss_edit = loss_edit.sum() / len(batch)
            # mean_loss = 0.5 * (loss_localize + loss_edit)
            mean_loss = 0.5*loss_localize + 0.5 * loss_edit
            # mean_loss =loss_edit
            stats.n = len(batch)
            stats.n_line = logit_stmt.shape[0]*logit_stmt.shape[1]
            stats.n_batches = 1
            stats.loss_localize = float(loss_localize)
            stats.loss_edit = float(loss_edit)
            # Evaluate
            pred_localize = self.model.get_pred_localization_m(logit_stmt, batch)
            pred_edit = self.model.get_pred_edit(logit_edit, batch)
            self.dataset.evaluate_class(batch, [logit_stmt, logit_edit, None], [pred_localize, pred_edit, None], stats, self.config.data.task, fout)
            # Gradient
            if mean_loss.requires_grad:
                mean_loss.backward()
                stats.grad_norm = clip_grad_norm_(
                    self.model.parameters(),
                    self.config.train.gradient_clip
                )
                self.optimizer.step()
            torch.cuda.empty_cache()
        else:
            self.model.eval()
            with torch.no_grad():

                assert len(batch) == 1
                all_enc_stuff = self.model.transformer_encode(batch)
                logit_struct, label_struct, logit_stmt, label_stmt = self.model.forward_localize_transformer(batch,
                                                                                                             all_enc_stuff)
                logit_edit, label_edit = self.model.decode_transformer(batch, all_enc_stuff)

                # logit_edit2, label_edit2 = self.model.forward_edit(batch, all_enc_stuff, train_mode=False, beam_size=10, edit_lineno_specified=[pred_lineno]) #follow the edit_lineno predicted
                stats.n = len(batch)
                stats.n_line = logit_stmt.shape[0] * logit_stmt.shape[1]
                stats.n_batches = 1
                stats.loss_localize = 0
                stats.loss_edit = 0
                # Evaluate
                pred_localize = self.model.get_pred_localization_m(logit_stmt, batch)
                pred_edit = self.model.get_pred_edit(logit_edit, batch)
                self.dataset.evaluate_class(batch, [logit_stmt, logit_edit, None], [pred_localize, pred_edit, None],
                                            stats, self.config.data.task, fout)

        return stats
    def process_test(self, batch, train=False, fout=None):
        """
        Process a batch of examples.

        Args:
            batch (list[???])
            train (bool): Whether it is training or testing
            fout (file): Dump predictions to this file
        Returns:
            a Stats containing the model's statistics
        """
        stats = Stats()
        self.model.eval()
        with torch.no_grad():
            assert len(batch) == 1
            stats.n = len(batch)
            stats.n_batches = 1
            stats.loss_localize = 0.
            stats.loss_edit = 0.
            gold_lineno = [j for j, indi in enumerate(batch[0].gold_linenos) if indi == 1]
            num=len(gold_lineno)
            for i in range(7):

                all_enc_stuff = self.model.forward_encode(batch)
                # localize
                logit_localize, label_localize = self.model.forward_localize(batch, all_enc_stuff)
                pred_localize = self.model.get_pred_localization(logit_localize, batch)
                pred_lineno = pred_localize[0].item() #one scalar
                if pred_lineno in gold_lineno:
                    stats.accuracy_localize+=1/num
                    logit_edit1, label_edit1 = self.model.forward_edit(batch, all_enc_stuff, train_mode=False,
                                                                               beam_size=10, edit_lineno_specified=[pred_lineno])
                    pred_edit1 = self.model.get_pred_edit(logit_edit1, batch, train_mode=False)
                    # logit_edit2, label_edit2 = self.model.forward_edit(batch, all_enc_stuff, train_mode=False, beam_size=10, edit_lineno_specified=[pred_lineno]) #follow the edit_lineno predicted

                    logit_edit1 = torch.zeros([stats.n, 1])
                    pred_label=pred_edit1
                    pred_toks = []
                    for idx in pred_label:
                        if idx < len(self.vocab):
                            tok = self.vocab[idx]
                        else:
                            tok = batch[0].src_vocab[idx - len(self.vocab)]
                        if tok in [EOS]: break
                        if tok in [PAD, BOS]: continue
                        pred_toks.append(tok)
                    pred_label = " ".join(pred_toks)
                    gold_label = " ".join(batch[0].gold_code_lines[pred_lineno].code)
                    if pred_label != gold_label:
                        break
                    else:
                        gold_lineno.remove(pred_lineno)
            if len(gold_lineno)==0:
                stats.accuracy_repair+=1
                # Evaluate
                # self.dataset.evaluate(batch, [logit_localize, logit_edit1, logit_edit2],
                #                       [pred_localize, pred_edit1, pred_edit2], stats, self.config.data.task, fout)

        return stats
    def process_batch_pretrain(self, batch, train=False, fout=None):
        """
        Process a batch of examples.

        Args:
            batch (list[???])
            train (bool): Whether it is training or testing
            fout (file): Dump predictions to this file
        Returns:
            a Stats containing the model's statistics
        """
        stats = Stats()

        if train:
            self.optimizer.zero_grad()
            self.model.train()
            # Forward pass
            # all_enc_stuff = self.model.forward_encode(batch)
            all_enc_stuff = self.model.encode_pretrain(batch)
            logit_edit, label_edit=self.model.decode_pretrain(batch, all_enc_stuff)
            # loss_localize_struct = self.model.get_loss_localization(logit_struct, label_struct, batch)
            loss_localize_stmt = self.model.get_loss_localization_multi(logit_stmt, label_stmt, batch)
            loss_localize=loss_localize_stmt
            loss_edit = self.model.get_loss_edit_trans(logit_edit, label_edit)
            # loss_localize = loss_localize.sum() / (logit_stmt.shape[0]*logit_stmt.shape[1])
            loss_edit = loss_edit/len(batch)
            # all_enc_stuff = self.model.forward_encode(batch)
            # logit_localize, label_localize = self.model.forward_localize_m(batch, all_enc_stuff)
            # logit_edit, label_edit = self.model.forward_edit(batch, all_enc_stuff, train_mode=0.5)
            #
            # loss_localize = self.model.get_loss_localization_multi(logit_localize, label_localize, batch)
            # loss_edit     = self.model.get_loss_edit(logit_edit, label_edit, batch)
            #
            # # loss_localize = loss_localize.sum() / len(batch)
            # loss_edit = loss_edit.sum() / len(batch)
            # mean_loss = 0.5 * (loss_localize + loss_edit)
            mean_loss = 0.5*loss_localize + 0.5 * loss_edit
            # mean_loss =loss_edit
            stats.n = len(batch)
            stats.n_line = logit_stmt.shape[0]*logit_stmt.shape[1]
            stats.n_batches = 1
            stats.loss_localize = float(loss_localize)
            stats.loss_edit = float(loss_edit)
            # Evaluate
            pred_localize = self.model.get_pred_localization_m(logit_stmt, batch)
            pred_edit = self.model.get_pred_edit(logit_edit, batch)
            self.dataset.evaluate_class(batch, [logit_stmt, logit_edit, None], [pred_localize, pred_edit, None], stats, self.config.data.task, fout)
            # Gradient
            if mean_loss.requires_grad:
                mean_loss.backward()
                stats.grad_norm = clip_grad_norm_(
                    self.model.parameters(),
                    self.config.train.gradient_clip
                )
                self.optimizer.step()
            torch.cuda.empty_cache()
        else:
            self.model.eval()
            with torch.no_grad():

                assert len(batch) == 1
                all_enc_stuff = self.model.transformer_encode(batch)
                logit_struct, label_struct, logit_stmt, label_stmt = self.model.forward_localize_transformer(batch,
                                                                                                             all_enc_stuff)
                logit_edit, label_edit = self.model.decode_transformer(batch, all_enc_stuff)

                # logit_edit2, label_edit2 = self.model.forward_edit(batch, all_enc_stuff, train_mode=False, beam_size=10, edit_lineno_specified=[pred_lineno]) #follow the edit_lineno predicted
                stats.n = len(batch)
                stats.n_line = logit_stmt.shape[0] * logit_stmt.shape[1]
                stats.n_batches = 1
                stats.loss_localize = 0
                stats.loss_edit = 0
                # Evaluate
                pred_localize = self.model.get_pred_localization_m(logit_stmt, batch)
                pred_edit = self.model.get_pred_edit(logit_edit, batch)
                self.dataset.evaluate_class(batch, [logit_stmt, logit_edit, None], [pred_localize, pred_edit, None],
                                            stats, self.config.data.task, fout)

        return stats
    ################################
    # Server mode

    def serve(self, port):
        from repairer.server import start_server
        self.model.eval()
        start_server(self, host="0.0.0.0", port=port)
