import json
import sys
import pandas as pd
import numpy as np
from typing import List

import torch
from nltk import WhitespaceTokenizer
from tqdm import tqdm
from transformers import T5ForConditionalGeneration
from sklearn.metrics import accuracy_score, f1_score, classification_report


def read_json(data_file):
    with open(data_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data
def prepare_masked_data(data_file):
    data=read_json(data_file)
    data_len=len(data)
    mask_num=5
    #生成data_len*mask_num维度的随机数，用来表示被mask的位置
    m_pos=np.random.randint(0,50,size=[data_len,mask_num])
    word_tokenizer = WhitespaceTokenizer()
    all_token_list=[]
    for item in data:
        text=str(f'{item["sentence"]}. Head event: {item["e1"]}. Tail event: {item["e2"]}.')
        token_list=word_tokenizer.tokenize(text)
        all_token_list.append(token_list)
    X_list=[]
    Y_list=[]
    for i in range(0,data_len):
        mask_token=[]
        xs=""
        ys=""
        mid=0
        for t_idx in range(0,len(all_token_list[i])):
            if t_idx in m_pos[i]:
                mask_token.append(all_token_list[i][t_idx])
                xs=xs+str(f"<extra_id_{mid}>")+' '
                ys=ys+str(f"<extra_id_{mid}>")+' '+all_token_list[i][t_idx]+' '
                mid=mid+1
            else:
                xs=xs+all_token_list[i][t_idx]+' '
        ys=ys+str(f"<extra_id_{mid}>")
        xs=xs.strip()
        X_list.append(xs)
        Y_list.append(ys)
    print("xxx")
    return {
        "x_list":X_list,
        "y_list":Y_list
    }

def pretrain_one_epoch(model: T5ForConditionalGeneration,device,data_loader,epoch,optimizer,lr_scheduler):
    model.train()
    predicted_labels=torch.LongTensor([]).to(device)
    ground_truth_labels=torch.LongTensor([]).to(device)
    sum_loss=torch.zeros(1).to(device)
    optimizer.zero_grad()
    data_loader = tqdm(data_loader)
    for step, data in enumerate(data_loader):
        input_ids = data['input_ids'].to(device)
        attention_mask = data['attention_mask'].to(device)
        labels = data['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss, logits = outputs.loss, outputs.logits  # logits.shape = torch.Size([batch size, 2, vocab size])
        pred_labels = torch.max(logits, dim=-1).indices

        ground_truth_labels = torch.cat([ground_truth_labels, labels])
        predicted_labels = torch.cat([predicted_labels, pred_labels])

        # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_scor
        loss.backward()

        sum_loss += loss.detach()
        avg_loss = sum_loss.item() / (step + 1)

        data_loader.desc = "[train epoch {}] lr: {:.5f}, loss: {:.3f}".format(
            epoch, optimizer.param_groups[0]["lr"], avg_loss
        )

        if not torch.isfinite(loss):
            print('WARNING: non-finite loss, ending training ', loss)
            sys.exit(1)

        optimizer.step()
        optimizer.zero_grad()
        # update lr
        lr_scheduler.step()
    return {
        'loss': avg_loss,
    }

def train_one_epoch(model: T5ForConditionalGeneration,device,data_loader,epoch,optimizer,lr_scheduler):
    model.train()
    predicted_labels=torch.LongTensor([]).to(device)
    ground_truth_labels=torch.LongTensor([]).to(device)
    sum_loss=torch.zeros(1).to(device)
    optimizer.zero_grad()
    data_loader = tqdm(data_loader)
    for step, data in enumerate(data_loader):
        input_ids = data['input_ids'].to(device)
        attention_mask = data['attention_mask'].to(device)
        labels = data['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss, logits = outputs.loss, outputs.logits  # logits.shape = torch.Size([batch size, 2, vocab size])
        pred_labels = torch.max(logits, dim=-1).indices

        ground_truth_labels = torch.cat([ground_truth_labels, labels[:, 0]])
        predicted_labels = torch.cat([predicted_labels, pred_labels[:, 0]])

        # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_score
        accuracy = accuracy_score(ground_truth_labels.tolist(), predicted_labels.tolist())

        loss.backward()

        sum_loss += loss.detach()
        avg_loss = sum_loss.item() / (step + 1)

        data_loader.desc = "[train epoch {}] lr: {:.5f}, loss: {:.3f}, acc: {:.3f}".format(
            epoch, optimizer.param_groups[0]["lr"], avg_loss, accuracy
        )

        if not torch.isfinite(loss):
            print('WARNING: non-finite loss, ending training ', loss)
            sys.exit(1)

        optimizer.step()
        optimizer.zero_grad()
        # update lr
        lr_scheduler.step()
    return {
        'loss': avg_loss,
        'accuracy': accuracy
    }
@torch.no_grad()
def validate(model: T5ForConditionalGeneration, device, data_loader, label_id_list: List, epoch):
    model.eval()

    predicted_labels = torch.LongTensor([]).to(device)
    ground_truth_labels = torch.LongTensor([]).to(device)

    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        input_ids = data['input_ids'].to(device)
        attention_mask = data['attention_mask'].to(device)
        labels = data['labels'].to(device)

        out = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=2)
        pred_labels = out[:, 1]

        ground_truth_labels = torch.cat([ground_truth_labels, labels[:, 0]])
        predicted_labels = torch.cat([predicted_labels, pred_labels])

        # 一般来说，训练过的 T5 模型在做分类任务时，生成的标签不会出现标签外的单词，具体请看原论文。以下代码只是证明一下确实没有生成标签外的单词
        for pred in pred_labels:
            if pred not in label_id_list:
                print(f"The predicted label is not in label_id_list, its index is {pred}")

        # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_score
        accuracy = accuracy_score(ground_truth_labels.tolist(), predicted_labels.tolist())
        # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html#sklearn.metrics.f1_score
        macro_f1 = f1_score(ground_truth_labels.tolist(), predicted_labels.tolist(), average='macro')
        micro_f1 = f1_score(ground_truth_labels.tolist(), predicted_labels.tolist(), average='micro')
        weighted_f1 = f1_score(ground_truth_labels.tolist(), predicted_labels.tolist(), average='weighted')

        data_loader.desc = "[valid epoch {}] acc: {:.3f}, macro_f1: {:.3f}, micro_f1: {:.3f}, weighted_f1: {:.3f}".format(
            epoch, accuracy, macro_f1, micro_f1, weighted_f1
        )

    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'weighted_f1': weighted_f1
    }


@torch.no_grad()
def test(model: T5ForConditionalGeneration, device, data_loader, label_id_list: List,save_path):
    model.eval()

    predicted_labels = torch.LongTensor([]).to(device)
    ground_truth_labels = torch.LongTensor([]).to(device)

    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        input_ids = data['input_ids'].to(device)
        attention_mask = data['attention_mask'].to(device)
        labels = data['labels'].to(device)

        out = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=2)
        pred_labels = out[:, 1]

        # 一般来说，训练过的 T5 模型在做分类任务时，生成的标签不会出现标签外的单词，具体请看原论文。以下代码只是证明一下确实没有生成标签外的单词
        for pred in pred_labels:
            if pred not in label_id_list:
                print(f"The predicted label is not in label_id_list, its index is {pred}")

        ground_truth_labels = torch.cat([ground_truth_labels, labels[:, 0]])
        predicted_labels = torch.cat([predicted_labels, pred_labels])

        #将分类结果写入文件中
        report = classification_report(ground_truth_labels, predicted_labels, output_dict=True)
        df = pd.DataFrame(report).transpose()
        df.to_csv(save_path, index=True)

        # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html#sklearn.metrics.accuracy_score
        accuracy = accuracy_score(ground_truth_labels.tolist(), predicted_labels.tolist())
        # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html#sklearn.metrics.f1_score
        macro_f1 = f1_score(ground_truth_labels.tolist(), predicted_labels.tolist(), average='macro')
        micro_f1 = f1_score(ground_truth_labels.tolist(), predicted_labels.tolist(), average='micro')
        weighted_f1 = f1_score(ground_truth_labels.tolist(), predicted_labels.tolist(), average='weighted')

        data_loader.desc = "[test] acc: {:.3f}, macro_f1: {:.3f}, micro_f1: {:.3f}, weighted_f1: {:.3f}".format(
            accuracy, macro_f1, micro_f1, weighted_f1
        )

    return {
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
        'weighted_f1': weighted_f1
    }