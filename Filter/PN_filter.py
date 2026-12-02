import csv
import os
from collections import Counter

import pandas as pd
import torch
from sklearn import metrics
from sklearn.utils import shuffle
from torch import nn, optim
from transformers import AutoTokenizer, AutoModel, BertModel, BertTokenizer
import torch.nn.functional as F
from Classifier.data_utils import get_tag2idx, get_idx2tag, load_checkpoint, save_checkpoint
from config import get_config


def generate_bert_vectors(hfmodel, texts):
    print(hfmodel)
    # tokenizer = AutoTokenizer.from_pretrained(hfmodel,force_download=True)
    # model = AutoModel.from_pretrained(hfmodel,force_download=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(hfmodel,force_download=True)
        model = AutoModel.from_pretrained(hfmodel,force_download=True)
    except:
        tokenizer = BertTokenizer.from_pretrained(hfmodel,force_download=True)
        model = BertModel.from_pretrained(hfmodel,force_download=True)
    encoded_inputs = tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**encoded_inputs)
    # last_hidden_states = outputs.last_hidden_state.mean(dim=1)  # 使用平均池化来获取句子级别的向量表示
    last_hidden_states = outputs.last_hidden_state[:, 0, :]
    # return last_hidden_states.numpy()
    return last_hidden_states
def create_support_and_query(path,tagpath,rate=0.5,testpath=None,auglist=None):
    data=pd.read_csv(path)
    if auglist:
        data=data[data.relation.isin(auglist)]
    data=data.sample(frac=1)
    sentence = data['sentence'].tolist()
    e1 = data['event1'].tolist()
    e2 = data['event2'].tolist()
    label = data['relation'].tolist()
    # texts = ['[CLS]' + i[0].strip() + '[SEP]' + i[1].strip() + '[SEP]' + i[2].strip() + '[SEP]' for i in
    #          list(zip(sentence, e1, e2))]
    texts = [i[0]+'[SEP]' + i[1].strip() + '[SEP]' + i[2].strip() for i in
                      list(zip(sentence, e1, e2))]
    dall=list(zip(texts,label))
    labelset = list(set(i for i in label))
    dlist = {}
    for olabel in labelset:
        dlist[olabel] = [i[0] for i in dall if i[1] == olabel]
    support_text=[]
    query_text=[]
    support_label=[]
    query_label=[]
    test_text=[]
    test_label=[]
    spl=int(len(dlist[labelset[0]])*rate)
    tag2idx=get_tag2idx(tagpath)
    tag2idx={i:tag2idx[i] for i in tag2idx}
    for i in dlist:
        for o in dlist[i][:spl]:
            support_text.append(o)
            support_label.append(tag2idx[i])
        for o in dlist[i][spl:2*spl]:
            query_text.append(o)
            query_label.append(tag2idx[i])
        if testpath==None:
            for o in dlist[i][2*spl:]:
                test_text.append(o)
                test_label.append(tag2idx[i])
    if testpath:
        tdata = pd.read_csv(testpath)
        tsentence = tdata['sentence'].tolist()
        te1 = tdata['event1'].tolist()
        te2 = tdata['event2'].tolist()
        tlabel = tdata['relation'].tolist()
        # texts = ['[CLS]' + i[0].strip() + '[SEP]' + i[1].strip() + '[SEP]' + i[2].strip() + '[SEP]' for i in
        #          list(zip(sentence, e1, e2))]
        ttexts = [i[0] + '[SEP]' + i[1].strip() + '[SEP]' + i[2].strip() for i in
                 list(zip(tsentence, te1, te2))]
        tdall = list(zip(ttexts, tlabel))
        tlabelset = list(set(i for i in tlabel))
        tdlist = {}
        for olabel in tlabelset:
            tdlist[olabel] = [i[0] for i in tdall if i[1] == olabel]
        test_text = []
        test_label = []
        for i in tdlist:
            for o in tdlist[i]:
                test_text.append(o)
                test_label.append(tag2idx[i])
    return support_text,support_label,query_text,query_label,test_text,test_label
class pnModel(nn.Module):
    def __init__(self,args,logger,tagpath):
        super(pnModel,self).__init__()
        self.args=args
        self.input_dim=768
        self.dropout=0.2
        self.hidden_dim=args.h_dim
        self.num_class=len(get_tag2idx(tagpath))
        self.linear = nn.Linear(self.input_dim, self.hidden_dim)
        self.linear1 = nn.Linear(self.input_dim, 2*self.hidden_dim)
        self.linear2 = nn.Linear(2*self.hidden_dim, self.hidden_dim)
        self.linear3 = nn.Linear(self.hidden_dim,self.num_class)
        self.drop = nn.Dropout(self.dropout)
        self.activate=nn.Tanh()
    def embedding(self,features):
        # result = self.linear(features)
        result=self.linear1(features)
        result=self.activate(result)
        result = self.linear2(result)
        # result = self.activate(result)
        # result = self.linear3(result)
        return result
    def forward(self,support_input,query_input):
        support_embedding = self.embedding(support_input)
        query_embedding = self.embedding(query_input)
        support_size = support_embedding.shape[0]
        every_class_num = support_size // self.num_class
        class_meta_dict = {}
        for i in range(0, self.num_class):
            #class_meta_dict[i]：第i个类别的表示中心--class_meta_information
            class_meta_dict[i] = torch.sum(support_embedding[i * every_class_num:(i + 1) * every_class_num, :],
                                           dim=0) / every_class_num
        class_meta_information = torch.zeros(size=[len(class_meta_dict), support_embedding.shape[1]])
        for key, item in class_meta_dict.items():
            class_meta_information[key, :] = class_meta_dict[key]
        N_query = query_embedding.shape[0]
        result = torch.zeros(size=[N_query, self.num_class])
        for i in range(0, N_query):
            temp_value = query_embedding[i].repeat(self.num_class, 1)
            #余弦相似度
            cosine_value = torch.cosine_similarity(class_meta_information, temp_value, dim=1)
            #欧氏距离
            # pdist = nn.PairwiseDistance(p=2)
            # cosine_value=pdist(class_meta_information, temp_value)
            result[i] = cosine_value
        result = F.log_softmax(result, dim=1)
        return result
class F_data:
    def __init__(self, args, logger, tagpath,testpath, savepath):
        self.ids_list=[]
        self.args=args
        self.logger=logger
        self.tagpath=tagpath
        self.savepath=savepath
        self.testpath=testpath
    def write_data(self):
        tdata = pd.read_csv(self.testpath)
        newdata = []
        for i in self.ids_list:
            newdata.append(tdata.iloc[i])
        header = ['sentence', 'event1', 'event2', 'relation']
        with open(self.savepath, 'w', encoding='utf-8', newline='') as file_obj:
            writer = csv.writer(file_obj)
            writer.writerow(header)
            for obj in newdata:
                writer.writerow(obj)

class Trainer:
    def __init__(self,args,logger,tagpath,blcpath,testpath=None):
        self.model=pnModel(args,logger,tagpath)
        self.hfmodel=args.HFmodel
        self.optimer=optim.Adam(self.model.parameters(),lr=args.f_lr,weight_decay=args.f_weight_decay)
        support_text,support_label,query_text,query_label,test_text,test_label=create_support_and_query(blcpath,tagpath,rate=0.5,testpath=testpath)
        self.support_input=generate_bert_vectors(self.hfmodel,support_text)
        self.query_input=generate_bert_vectors(self.hfmodel,query_text)
        self.query_label=torch.tensor(query_label)
        self.support_label=torch.tensor(support_label)
        self.test_input=torch.tensor(generate_bert_vectors(self.hfmodel,test_text))
        self.test_label=torch.tensor(test_label)
        self.idx2tag = get_idx2tag(tagpath)
        self.model_file = str(f"../SaveModels/{args.dataset}_filter/label2/model.bin")
        self.checkpoint_file = str(f"../SaveModels/{args.dataset}_filter/label2/checkpoint")
    def train(self,epoch,test=True,pre=False):
        for i in range(epoch):
            self.optimer.zero_grad()
            output=self.model(self.support_input,self.query_input)
            loss=F.nll_loss(output,self.query_label)
            loss.backward()
            self.optimer.step()
            # print("Epoch: {:04d}".format(i), "loss:{:.4f}".format(loss))
        if pre:
            output = self.model(self.support_input, self.test_input)
            prelabel = torch.argmax(output, dim=-1)
            gen_pred=prelabel.tolist()
            gen_label=self.test_label.tolist()
            #预测一致的索引--ids_list
            ids_list=[]
            for i in range(len(gen_pred)):
                if gen_label[i] == gen_pred[i]:
                    ids_list.append(i)
            return ids_list
        if test:
            if os.path.exists(self.checkpoint_file):
                checkpoint_dict = load_checkpoint(self.checkpoint_file)
                best_f1 = checkpoint_dict['best_f1']
                # self.model.load_state_dict(torch.load(self.model_file))
            else:
                checkpoint_dict = {}
                best_f1 = 0.0
            # self.test_input=self.support_input
            # self.test_label=self.support_label
            output = self.model(self.support_input, self.test_input)
            prelabel = torch.argmax(output, dim=-1)
            print(metrics.classification_report(self.test_label,prelabel,  labels=list(self.idx2tag.keys()),
                                                target_names=list(self.idx2tag.values())))
            print(metrics.confusion_matrix(self.test_label, prelabel))
            f1=metrics.f1_score(self.test_label, prelabel, average='micro')
            # if checkpoint_dict.get('epoch_f1'):
            #     checkpoint_dict['epoch_f1'][epoch] = f1
            # else:
            #     checkpoint_dict['epoch_f1'] = {epoch: f1}
            # if f1 >= best_f1:
            #     best_f1 = f1
            #     checkpoint_dict['best_f1'] = best_f1
            #     checkpoint_dict['best_epoch'] = epoch
            #     # torch.save(self.model.state_dict(), self.model_file)
            # save_checkpoint(checkpoint_dict, self.checkpoint_file)



if __name__ == '__main__':
    args, logger = get_config()
    # trainer = Trainer(args, logger, "../Data/bcre/relation.txt", "../Data/bcre/blc.csv", "../Data/bcre/gendata_v11.csv")
    # trainer.train(args.f_epochs)
    labelpath=str(f"../Data/{args.dataset}/relation.txt")
    clspath = str(f"../Data/{args.dataset}/blc.csv")
    genpath = str(f"../Data/{args.dataset}/gendata_v{args.version}.csv")
    # clspath=str(f"data/{args.dataset}/filter_blc.csv")
    # genpath=str(f"data/{args.dataset}/filter_gendata_v{args.version}.csv")
    filpath=str(f"../Data/{args.dataset}/filter_v{args.version}.csv")

    fdata=F_data(args, logger, labelpath,genpath,filpath)
    for i in range(5):
        trainer = Trainer(args, logger,labelpath,clspath,genpath)
        fdata.ids_list=fdata.ids_list+trainer.train(args.f_epochs,test=False,pre=True)
    arr = Counter(fdata.ids_list)
    fdata.ids_list = [int(i) for i in arr if arr[i] >= 3]
    fdata.write_data()
def run_filter(args,logger):
    labelpath = str(f"Data/{args.dataset}/relation.txt")
    clspath = str(f"Data/{args.dataset}/blc.csv")
    genpath = str(f"Data/{args.dataset}/gendata_v12.csv")
    filpath = str(f"Data/{args.dataset}/filter_v{args.version}.csv")

    fdata = F_data(args, logger, labelpath, genpath, filpath)
    for i in range(10):
        trainer = Trainer(args, logger, labelpath, clspath, genpath)
        fdata.ids_list = fdata.ids_list + trainer.train(args.f_epochs, test=False, pre=True)
    arr = Counter(fdata.ids_list)
    fdata.ids_list = [int(i) for i in arr if arr[i] > 5]
    fdata.write_data()
