import os

import torch
# from datasets import tqdm
from tqdm import *
from sklearn import metrics
from torch.utils.data import DataLoader

from Classifier.data_utils import SentenceREDataset, get_idx2tag, load_checkpoint, save_checkpoint
from Classifier.main_clf import Classifier


def train(args,logger,trpath,depath,tagpath,aug=False,metrictype='macro'):
    device=args.device
    seed=args.seed
    torch.manual_seed(seed)
    # pretrained_model_path=args.HFmodel
    if aug:
        model_file = str(f"SaveModels/{args.dataset}_aug_v{args.version}/{metrictype}/model.bin")
        logger.info("----Have augment----")
        checkpoint_file = args.checkpoint_file +args.dataset+"-chenckpoint"+"-have_aug-"+str(args.version)
    else:
        model_file=str(f"SaveModels/{args.dataset}_v{args.version}/{metrictype}/model.bin")
        logger.info("----No augment----")
        checkpoint_file = args.checkpoint_file +args.dataset+"-chenckpoint"+ "-no_aug"+str(args.version)
    checkpoint_file=checkpoint_file+metrictype
    train_file=trpath
    validation_file=depath
    train_batch_size = args.train_batch_size
    validation_batch_size = args.validation_batch_size
    epochs = args.epochs
    learning_rate = args.learning_rate
    weight_decay = args.weight_decay

    # train_dataset
    train_dataset = SentenceREDataset(args=args,
                                      data_file_path=train_file,
                                      tagset_path=tagpath)
    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)

    # model
    idx2tag = get_idx2tag(tagpath)
    model = Classifier(args,logger,len(idx2tag)).to(device)
    # load checkpoint if one exists
    if os.path.exists(checkpoint_file):
        checkpoint_dict = load_checkpoint(checkpoint_file)
        best_f1 = checkpoint_dict['best_f1']
        epoch_offset = checkpoint_dict['best_epoch'] + 1
        model.load_state_dict(torch.load(model_file))
    else:
        checkpoint_dict = {}
        best_f1 = 0.0
        epoch_offset = 0

    # optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    running_loss = 0.0

    for epoch in range(epoch_offset, epochs):
        print("Epoch: {}".format(epoch))
        model.train()
        for i_batch, sample_batched in enumerate(tqdm(train_loader, desc='Training')):
            token_ids = sample_batched['token_ids'].to(device)
            token_type_ids = sample_batched['token_type_ids'].to(device)
            attention_mask = sample_batched['attention_mask'].to(device)
            e1_mask = sample_batched['e1_mask'].to(device)
            e2_mask = sample_batched['e2_mask'].to(device)
            tag_ids = sample_batched['tag_id'].to(device)
            model.zero_grad()
            logits = model(token_ids, token_type_ids, attention_mask, e1_mask, e2_mask)
            loss = criterion(logits, tag_ids.long())
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            if i_batch % 10 == 9:
                logger.info('Training/training loss: {:.4f}'.format(running_loss / 10, epoch * len(train_loader) + i_batch))
                print('Training/training loss', running_loss / 10, epoch * len(train_loader) + i_batch)
                running_loss = 0.0

        if validation_file:
            validation_dataset = SentenceREDataset(args=args,
                                                   data_file_path=validation_file,
                                                   tagset_path=tagpath)
            val_loader = DataLoader(validation_dataset, batch_size=validation_batch_size, shuffle=False)
            model.eval()
            with torch.no_grad():
                tags_true = []
                tags_pred = []
                for val_i_batch, val_sample_batched in enumerate(tqdm(val_loader, desc='Validation')):
                    token_ids = val_sample_batched['token_ids'].to(device)
                    token_type_ids = val_sample_batched['token_type_ids'].to(device)
                    attention_mask = val_sample_batched['attention_mask'].to(device)
                    e1_mask = val_sample_batched['e1_mask'].to(device)
                    e2_mask = val_sample_batched['e2_mask'].to(device)
                    tag_ids = val_sample_batched['tag_id']
                    logits = model(token_ids, token_type_ids, attention_mask, e1_mask, e2_mask)
                    pred_tag_ids = logits.argmax(1)
                    tags_true.extend(tag_ids.tolist())
                    tags_pred.extend(pred_tag_ids.tolist())

                print(metrics.classification_report(tags_true, tags_pred, labels=list(idx2tag.keys()),
                                                    target_names=list(idx2tag.values())))
                print(metrics.confusion_matrix(tags_true, tags_pred))
                if metrictype=='micro':
                    l=list(idx2tag.keys())[1:]
                    f1 = metrics.f1_score(tags_true, tags_pred, labels=l,average=metrictype)
                    precision = metrics.precision_score(tags_true, tags_pred, labels=l,average=metrictype)
                    recall = metrics.recall_score(tags_true, tags_pred, labels=l,average=metrictype)
                else:
                    f1 = metrics.f1_score(tags_true, tags_pred, average=metrictype)
                    precision = metrics.precision_score(tags_true, tags_pred, average=metrictype)
                    recall = metrics.recall_score(tags_true, tags_pred, average=metrictype)
                accuracy = metrics.accuracy_score(tags_true, tags_pred)
                logger.info('Validation/f1: {:.4f}'.format(f1, epoch))
                logger.info('Validation/precision: {:.4f}'.format(precision, epoch))
                logger.info('Validation/recall: {:.4f}'.format(recall, epoch))
                logger.info('Validation/accuracy: {:.4f}'.format(accuracy, epoch))

                if checkpoint_dict.get('epoch_f1'):
                    checkpoint_dict['epoch_f1'][epoch] = f1
                else:
                    checkpoint_dict['epoch_f1'] = {epoch: f1}
                if f1 > best_f1:
                    best_f1 = f1
                    checkpoint_dict['best_f1'] = best_f1
                    checkpoint_dict['best_epoch'] = epoch
                    torch.save(model.state_dict(), model_file)
                save_checkpoint(checkpoint_dict, checkpoint_file)

