import argparse
import logging
import os
import sys
from datetime import datetime


def get_config():
    parser = argparse.ArgumentParser()

    parser.add_argument('--mode',type=str, default='aug_short',choices=['aug_short','aug_all'])
    parser.add_argument('--HFmodel',type=str,default='dmis-lab/biobert-base-cased-v1.2',choices=['allenai/scibert_scivocab_uncased','microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext','dmis-lab/biobert-base-cased-v1.2'])
    parser.add_argument('--dataset',type=str,default='biozl',choices=['bcre','biocause','biocause_3l','biozl','bcre/wo_filter','biocause_3l/wo_filter'])
    parser.add_argument('--version',type=str,default='15')
    parser.add_argument('--auglist',type=list,default=['specifies','other'])
    #classifer
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--checkpoint_file",type=str,default="Checkpoint/")
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--validation_batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning_rate", type=float, default=1e-8)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument('--D_in',type=int,default=768)
    parser.add_argument('--H', type=int, default=100)
    parser.add_argument('--dropout', type=float, default=0.2)

    #generation
    parser.add_argument('--g_epochs',type=int,default=50)

    #filter
    parser.add_argument('--h_dim',type=int,default=100)
    parser.add_argument('--f_lr',type=float,default=2e-5)
    parser.add_argument('--f_epochs',type=int,default=3000)
    parser.add_argument('--f_weight_decay',type=float,default=0)


    args = parser.parse_args()
    args.log_name = '{}_{}_{}_{}.log'.format(args.dataset, args.mode,args.version,
                                             datetime.now().strftime('%Y-%m-%d_%H-%M-%S')[2:])
    if not os.path.exists('logs'):
        os.mkdir('logs')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.addHandler(logging.FileHandler(os.path.join('logs', args.log_name)))
    return args,logger
