import csv
import json
import random

import pandas as pd
from jsonlines import jsonlines
from nltk import WordPunctTokenizer

from Classifier.bert.data_utils import get_tag2idx
from Classifier.bert.train import train
from Classifier.gen.gen_test import gen_test
from Classifier.gen.gen_train import gen_train
from Classifier.gen.gen_pretrain import gen_pretrain
from Filter import PN_filter
from Generator import wrapper
# from Generator import wrapper
from config import get_config


class DataProcessor:
    def __init__(self,args,logger):
        self.args=args
        self.logger = logger

    def to_tokens(self,s: str): #将句子转化为token列表
        # print(word_tokenize(s))
        # return word_tokenize(s)
        # word_tokenizer=WhitespaceTokenizer()
        word_tokenizer=WordPunctTokenizer()
        # print(word_tokenizer.tokenize(s))
        return word_tokenizer.tokenize(s)
    def local_in_token(self,tokens: list, trigger: str): #返回trigger在token列表中的位置（如要进行切片操作须在返回值后append末位值+1）
        if len(self.to_tokens(trigger)) == 1:
            return [tokens.index(trigger)]
        else:
            trlist = self.to_tokens(trigger)
            i = 0
            j = 0
            # print(tokens)
            # print(trlist)
            while i < len(tokens):
                while j <= len(trlist):
                    if tokens[i] == trlist[j]:
                        i += 1
                        j += 1
                    else:
                        j = 0
                        i += 1
                    if j == len(trlist):
                        relist = []
                        for o in range(len(trlist)):
                            relist.append(i - len(trlist) + o)
                        return relist
    def View_sentence(self,dic: dict): #传入生成格式的triplet的值，返回sentence,head,tail,label
        s = ""
        head = ""
        tail = ""
        tokenlist = dic['tokens']
        headindex = dic['head']
        tailindex = dic['tail']
        label = dic['label'] if dic['label'] != 'None' else 'N'
        for i in tokenlist:
            s = s + i + ' '
        for i in headindex:
            head = head + tokenlist[i] + ' '
        for i in tailindex:
            tail = tail + tokenlist[i] + ' '
        return s, head, tail, label
    def create_balance_Train_and_Dev(self,opath, trpath, depath): #对生成模型划分训练集和测试集
        all = []
        with jsonlines.open(opath) as reader:
            for obj in reader:
                all.append(obj)
        tr = [i for i in all if i["triplets"][0]["label"] != 'bug']
        labelset = list(set(i["triplets"][0]["label"] for i in tr))
        dlist = {}
        for olabel in labelset:
            dlist[olabel] = [i for i in all if i["triplets"][0]["label"] == olabel]
        length = min([len(dlist[i]) for i in dlist])
        bdlist = {}
        for i in dlist:
            bdlist[i] = random.sample(dlist[i], length)
        with jsonlines.open(trpath, mode='w') as writer:
            for o in bdlist:
                for i in bdlist[o][:int(len(bdlist[o]) * 0.7)]:
                    writer.write(i)
        with jsonlines.open(depath, mode='w') as writer:
            for o in bdlist:
                for i in bdlist[o][int(len(bdlist[o]) * 0.7):]:
                    writer.write(i)
    def split_train_and_dev(self,path,trpath,depath): #为分类数据划分训练集和测试集
        labelset=[]
        dlist = {}
        if str(path).split(".")[-1]=="json":
            with open(path, 'r', encoding='utf-8') as f:
                oridata = json.load(f)
            labelset=list(set(i["relation"] for i in oridata))
            for olabel in labelset:
                dlist[olabel] = [i for i in oridata if i["relation"] == olabel]
        with jsonlines.open(trpath, mode='w') as writer:
            for o in dlist:
                for i in dlist[o][:int(len(dlist[o]) * 0.7)]:
                    writer.write(i)
        with jsonlines.open(depath, mode='w') as writer:
            for o in dlist:
                for i in dlist[o][int(len(dlist[o]) * 0.7):]:
                    writer.write(i)
    def json_to_gjsonl(self,path,gpath): #data.json--->data.jsonl
        pdata = []
        with open(path, 'r') as f:
            data = json.load(f)
        label2num = get_tag2idx(self.get_tagpath())
        for i in data:
            d = {}
            tk = {"error": "", "raw": "", "score": 0.0, "zerorc_included": "true"}
            d["triplets"] = []
            tk["head_id"] = ""
            tk["tail_id"] = ""
            tk["tokens"] = self.to_tokens(i["text"])
            tk["label"] = i["relation"]
            tk["label_id"] = label2num[tk["label"]]
            tk["head"] = self.local_in_token(tk["tokens"], i["e1-trigger"])
            tk["tail"] = self.local_in_token(tk["tokens"], i["e2-trigger"])
            d["triplets"].append(tk)
            pdata.append(d)
        with jsonlines.open(gpath, mode='w') as writer:
            for i in pdata:
                writer.write(i)
    def csv_to_cjsonl(self,cpath,jpath): #将csv格式数据转化为分类模型格式jsonl文件
        pdata=pd.read_csv(cpath)
        data=[]
        for date, row in pdata.iterrows():
            data.append([row['sentence'],row['event1'].strip(),row['event2'].strip(),row['relation']])
        cdata=[]
        for i in data:
            # print(i)
            try:
                obj = {"e1-trigger": "", "e1-trigger-end": -1, "e1-trigger-start": -1,
                       "e2-trigger": "", "e2-trigger-end": -1, "e2-trigger-start": -1,
                       "e1-end": -1, "e1-start": -1, "e2-end": -1, "e2-start": -1,
                       "relation": "", "text": ""}
                obj["text"] = i[0]
                obj["e1-trigger"] = i[1].strip().strip('.').strip(',').strip()
                t = self.local_in_token(self.to_tokens(i[0]), obj["e1-trigger"])
                obj["e1-trigger-start"] = t[0]
                obj["e1-trigger-end"] = t[-1] + 1
                obj["e2-trigger"] = i[2].strip().strip('.').strip(',').strip()
                t = self.local_in_token(self.to_tokens(i[0]), obj["e2-trigger"])
                obj["e2-trigger-start"] = t[0]
                obj["e2-trigger-end"] = t[-1] + 1
                obj["relation"] = ['Other' if i[3] == 'other' else i[3]][0]
                cdata.append(obj)
            except:
                continue
        with jsonlines.open(jpath, mode='w') as writer:
            # for i in cdata:
            #     writer.write(i)
            writer.write(cdata)
    def augment_trpath(self,trpath,apath,atrpath,alist=None): #将增强数据添加到分类训练集
        data=[]
        with jsonlines.open(trpath) as reader:
            for obj in reader:
                data.append(obj)
        adata=[]
        with jsonlines.open(apath) as reader:
            for obj in reader:
                adata.append(obj)
        if alist:
            adata=[i for i in adata if i['relation'] in alist]
        data=data+adata
        with jsonlines.open(atrpath, mode='w') as writer:
            for i in data:
                writer.write(i)
    def gjsonl_to_csv_wo_delete(self,pathjsonl, pathcsv): #将生成数据转化为csv格式
        data = []
        with jsonlines.open(pathjsonl) as reader:
            for obj in reader:
                data.append(obj)
        gen = []
        for obj in data:
            for p in obj['triplets']:
                s, head, tail, label = self.View_sentence(p)
                gen.append((s, head, tail, label))
        gen = [i for i in gen if i[3] != 'bug']
        header = ['sentence', 'event1', 'event2', 'relation']
        with open(pathcsv, 'w', encoding='utf-8', newline='') as file_obj:
            # 创建对象
            writer = csv.writer(file_obj)
            # 写表头
            writer.writerow(header)
            # 遍历，将每一行的数据写入csv
            for obj in gen:
                writer.writerow(obj)
    def gjsonl_to_csv_with_delete(self,genpath,csvpath): #将生成数据通过筛选生成csv文件
        datastr = self.args.dataset
        gen = []
        with jsonlines.open(genpath) as reader:
            for obj in reader:
                gen.append(obj)
        gen_unique = []
        for obj in gen:
            for p in obj['triplets']:
                s, head, tail, label = self.View_sentence(p)
                gen_unique.append((s, head, tail, label))
        bio_unique = list(set(gen_unique))
        self.logger.info('> gen_unique_num {}'.format(len(gen_unique)))
        inidata = pd.read_csv(f"Data/{datastr}/data.csv")
        labelset = list(set([i for i in inidata.relation.values]))
        inilist = []
        for i in inidata.sentence.values:
            inilist.append(i)
        inilist = list(set(inilist))
        data_unique = [i for i in bio_unique if i[0] not in inilist]
        data_unique = [i for i in data_unique if i[1] != i[2]]
        self.logger.info('> gen_new_num {}'.format(len(data_unique)))
        # dual过滤
        data_unique = [i for i in data_unique if i[3] in labelset]
        self.logger.info('> gen_dual_cosist_num {}'.format(len(data_unique)))
        header = ['sentence', 'event1', 'event2', 'relation']
        with open(csvpath, 'w', encoding='utf-8', newline='') as file_obj:
            # 创建对象
            writer = csv.writer(file_obj)
            # 写表头
            writer.writerow(header)
            # 遍历，将每一行的数据写入csv
            for obj in data_unique:
                writer.writerow(obj)
    def merge_two_jsonl(self,p1,p2,mpath):
        data = []
        with jsonlines.open(p1) as reader:
            for obj in reader:
                data.append(obj)
        with jsonlines.open(p2) as reader:
            for obj in reader:
                data.append(obj)
        with jsonlines.open(mpath, mode='w') as writer:
            for i in data:
                writer.write(i)
    def get_cls_trpath(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/cls_train7.jsonl")
    def get_cls_depath(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/cls_dev3.jsonl")
    def get_cls_augpath(self):
        datastr = self.args.dataset
        v=self.args.version
        return str(f"Data/{datastr}/filter_v{v}.jsonl")
    def get_cls_atrpath(self):
        datastr = self.args.dataset
        v = self.args.version
        return str(f"Data/{datastr}/cls_atrain_v{v}.jsonl")
    def get_tagpath(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/relation.txt")
    def get_all_genpath(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/data.jsonl")
    def get_all_clspath(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/data.json")
    def get_all_csv(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/data.csv")
    def get_blc_trpath(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/blc_train7.jsonl")
    def get_blc_depath(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/blc_dev3.jsonl")
    def get_blc_csvpath(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/blc.csv")
    def get_blc_jspath(self):
        datastr = self.args.dataset
        return str(f"Data/{datastr}/blc.jsonl")
    def get_gencsv(self):
        datastr = self.args.dataset
        v = self.args.version
        return str(f"Data/{datastr}/gendata_v{v}.csv")
    def get_gencsv_wo_delete(self):
        datastr = self.args.dataset
        v = self.args.version
        return str(f"Data/{datastr}/gendata_wodelete_v{v}.csv")
    def get_ft_csv(self):
        datastr = self.args.dataset
        v = self.args.version
        return str(f"Data/{datastr}/filter_v{v}.csv")
    def instruct(self,model:str):
        if model=='Init':
            #仅有data.json和relation.txt的情况下生成所用数据文件
            #data.json-->data.jsonl-->data.csv
            self.json_to_gjsonl(self.get_all_clspath(),self.get_all_genpath())
            self.gjsonl_to_csv_wo_delete(self.get_all_genpath(),self.get_all_csv())
            #data.json-->cls tr7 de3.jsonl
            self.split_train_and_dev(self.get_all_clspath(),self.get_cls_trpath(),self.get_cls_depath())
            #data.jsonl-->blc tr7 de3.jsonl\blc.jsonl\-->blc.csv
            self.create_balance_Train_and_Dev(self.get_all_genpath(),self.get_blc_trpath(),self.get_blc_depath())
            self.merge_two_jsonl(self.get_blc_trpath(),self.get_blc_depath(),self.get_blc_jspath())
            self.gjsonl_to_csv_wo_delete(self.get_blc_jspath(),self.get_blc_csvpath())

        if model=='Generator':
            print('Generator')
            # self.json_to_gjsonl(self.get_all_clspath(),self.get_all_genpath())
            self.create_balance_Train_and_Dev(self.get_all_genpath(),self.get_blc_trpath(),self.get_blc_depath())
        elif model=='Classifier':
            self.csv_to_cjsonl(dp.get_all_csv(),dp.get_all_clspath())
            self.split_train_and_dev(dp.get_all_clspath(),dp.get_cls_trpath(),dp.get_cls_depath())
            # self.csv_to_cjsonl(dp.get_ft_csv(),dp.get_cls_augpath())
            # self.augment_trpath(dp.get_cls_trpath(), dp.get_cls_augpath(), dp.get_cls_atrpath(), alist=dp.args.auglist)
        elif model=='WO_Filter':
            self.csv_to_cjsonl(dp.get_gencsv(),dp.get_cls_augpath())
            self.augment_trpath(dp.get_cls_trpath(), dp.get_cls_augpath(), dp.get_cls_atrpath(),alist=dp.args.auglist)

        # self.split_train_and_dev(json_path,cjson_tr_path,cjson_te_path)

        # self.create_balance_Train_and_Dev(jsonl_path,jsonl_tr_path,jsonl_te_path)



class MainGenerator:
    def __init__(self,args):
        self.args=args
        self.save_dir=str(f"Generator/outputs/{self.args.dataset}_{self.args.g_epochs}_v{self.args.version}")
        self.dp = DataProcessor(args=self.args, logger=logger)
    def run(self):
        # dp.instruct('Generator')
        path_train=self.dp.get_blc_trpath()
        path_dev=self.dp.get_blc_depath()
        path_test = path_dev
        wrapper.main_generator(path_train, path_dev, path_test, self.save_dir)
    def process(self):
        gpath=self.save_dir+"/synthetic.jsonl"
        self.dp.gjsonl_to_csv_wo_delete(gpath, self.dp.get_gencsv_wo_delete())
        self.dp.gjsonl_to_csv_with_delete(gpath,self.dp.get_gencsv())
class MainFilter:
    def __init__(self, args,logger):
        self.args = args
        self.logger=logger
        self.dp = DataProcessor(args=self.args, logger=logger)
    def run(self):
        tagpath=self.dp.get_tagpath()
        # self.dp.gjsonl_to_csv_wo_delete(self.dp.get_blc_jspath(),self.dp.get_blc_csvpath())
        cpath=self.dp.get_blc_csvpath()
        genpath=self.dp.get_gencsv()
        newpath=self.dp.get_ft_csv()
        PN_filter.run_filter(self.args,self.logger)
class MainGenClassifier:
    def __init__(self,args,logger):
        self.args = args
        self.logger = logger
    def run(self):
        datastr = self.args.dataset
        version = self.args.version
        n_epoch=self.args.gen_train_epochs
        path=str(f"Data/{datastr}/")
        ptrpath=path+"pretrain.json"
        trpath=path+"train.json"
        depath=path+"val.json"
        tepath=path+"test.json"
        tagpath=path+"class_map.json"
        save_path=str(f"Data/{datastr}/v0_{n_epoch}epoches_result.csv")
        pretrain_path=str(f"SaveModels/gen/{args.dataset}/pretrain/model.bin")
        # gen_pretrain(self.args, self.logger, trpath=ptrpath, model_file=pretrain_path)
        # gen_train(self.args, self.logger,trpath=trpath,depath=depath,tagpath=tagpath,pretrain=pretrain_path)
        gen_test(self.args,self.logger,tepath=tepath,tagpath=tagpath,save_path=save_path)

if __name__=='__main__':
    args, logger = get_config()
    dp=DataProcessor(args=args,logger=logger)
    # 20250310:毕业论文补充实验：师姐bibm任务，数据处理
    # dp.instruct('Init')
    # 20250310：跑generator
    generator = MainGenerator(args)
    generator.run()
    # T5_cls=MainGenClassifier(args,logger)
    # T5_cls.run()
    # dp.instruct('WO_Filter')
    # generator=MainGenerator(args)
    # dp.instruct('Generator')
    # generator.run()
    # generator.process()
    # filter=MainFilter(args,logger)
    # filter.run()
    # dp.instruct('Classifier')
    # train(args,logger,dp.get_cls_trpath(),dp.get_cls_depath(),dp.get_tagpath(),False,"macro")
    # train(args, logger, dp.get_cls_atrpath(), dp.get_cls_depath(), dp.get_tagpath(), True, "macro")

    # dp.gjsonl_to_csv_wo_delete(dp.get_blc_jspath(),dp.get_blc_csvpath())

    # s="I love you"
    # t="love"
    # print(tmp.local_in_token(tmp.to_tokens(s),trigger=t))
    # train(args,logger,dp.get_cls_trpath(),dp.get_cls_depath(),dp.get_tagpath(),False,"micro")
    # train(args,logger,dp.get_cls_atrpath(),dp.get_cls_depath(),dp.get_tagpath(),True,"micro")
    # generator=MainGenerator(args)
    # generator.run()
    # generator.process()
    # filter=MainFilter(args)
    # filter.run()
    # dp.csv_to_cjsonl(dp.get_ft_csv(),dp.get_cls_augpath())
    # dp.instruct('WO_Filter')
    # time.sleep(3600)
    # dp.instruct('Classifier')
    # train(args,logger,dp.get_cls_trpath(),dp.get_cls_depath(),dp.get_tagpath(),False,"macro")
    # train(args,logger,dp.get_cls_atrpath(),dp.get_cls_depath(),dp.get_tagpath(),True,"macro")
    # train(args,logger,dp.get_cls_trpath(),dp.get_cls_depath(),dp.get_tagpath(),False,"micro")
    # train(args,logger,dp.get_cls_atrpath(),dp.get_cls_depath(),dp.get_tagpath(),True,"micro")
    # dp.gjsonl_to_csv_wo_delete(dp.get_all_genpath(),dp.get_all_csv())
    # generator=MainGenerator(args)
    # generator.run()
    # generator.process()