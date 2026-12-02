import torch
from torch.utils.data import DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration, Adafactor, AdamW, T5Config, AutoModelForSeq2SeqLM
from transformers.optimization import AdafactorSchedule, get_linear_schedule_with_warmup

from Classifier.gen.dataset import MyDataset
from Classifier.gen.utils import read_json, train_one_epoch, validate


def gen_train(args,logger,trpath,depath,tagpath,pretrain:str):
    device=args.device
    model_path=args.HFmodel
    # 日志及模型保存
    model_file = str(f"SaveModels/gen/{args.dataset}/v{args.version}/model.bin")
    logger.info("----T5----")
    checkpoint_file = args.checkpoint_file + args.dataset + "-T5"
    # data
    train_data=read_json(trpath)
    valid_data=read_json(depath)
    # tokenizer
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    # classes_map
    classes_map=read_json(tagpath)
    # labels_id_list
    label_id_list = []
    for cls in classes_map.keys():
        labels_id = tokenizer.encode(text=cls, add_special_tokens=False)
        label_id_list.append(labels_id[0])
    # dataset,dataloader
    train_set = MyDataset(args,train_data,tokenizer,classes_map)
    train_loader = DataLoader(train_set,
                              batch_size=args.gen_batch_size,
                              shuffle=True,
                              sampler=None,
                              pin_memory=True,
                              # num_workers=args.num_workers,
                              collate_fn=train_set.collate_fn,
                              drop_last=True)
    valid_set = MyDataset(args, valid_data, tokenizer, classes_map)
    valid_loader = DataLoader(valid_set,
                              batch_size=1,
                              shuffle=False,
                              pin_memory=True,
                              num_workers=0,
                              collate_fn=valid_set.collate_fn,
                              drop_last=False)
    # model
    if pretrain:
        config = T5Config.from_pretrained(pretrain)
        model = T5ForConditionalGeneration.from_pretrained(pretrain, config=config)
        # model = AutoModelForSeq2SeqLM.from_pretrained(pretrain)
    else:
        model = T5ForConditionalGeneration.from_pretrained(model_path)
    model.to(device)
    if args.use_Adafactor and args.use_AdafactorSchedule:
        # https://huggingface.co/docs/transformers/v4.27.2/en/main_classes/optimizer_schedules#transformers.Adafactor
        optimizer = Adafactor(model.parameters(), scale_parameter=True, relative_step=True, warmup_init=True, lr=None)
        lr_scheduler = AdafactorSchedule(optimizer)
    elif args.use_Adafactor and not args.use_AdafactorSchedule:
        optimizer = Adafactor(model.parameters(), scale_parameter=False, relative_step=False, warmup_init=False,
                              lr=args.gen_learning_rate)
        lr_scheduler = get_linear_schedule_with_warmup(optimizer=optimizer,
                                                       num_warmup_steps=args.gen_lr_warmup_steps,
                                                       num_training_steps=len(train_loader) * args.gen_train_epochs)
    else:
        optimizer = AdamW(model.parameters(), lr=args.gen_learning_rate, weight_decay=args.gen_weight_decay)
        lr_scheduler = get_linear_schedule_with_warmup(optimizer=optimizer,
                                                       num_warmup_steps=args.gen_lr_warmup_steps,
                                                       num_training_steps=len(train_loader) * args.gen_train_epochs)
    best_macro_f1 = 0
    for epoch in range(args.gen_train_epochs):
        train_result = train_one_epoch(model=model,
                                       device=device,
                                       data_loader=train_loader,
                                       epoch=epoch,
                                       optimizer=optimizer,
                                       lr_scheduler=lr_scheduler)

        dev_result = validate(model=model,
                              device=device,
                              data_loader=valid_loader,
                              label_id_list=label_id_list,
                              epoch=epoch)

        results = {
            'learning_rate': optimizer.param_groups[0]["lr"],
            'train_loss': train_result['loss'],
            'train_accuracy': train_result['accuracy'],
            'dev_accuracy': dev_result['accuracy'],
            'dev_macro_f1': dev_result['macro_f1'],
            'dev_micro_f1': dev_result['micro_f1'],
            'dev_weighted_f1': dev_result['weighted_f1']
        }
        if epoch % 10 == 9:
            logger.info('Training/training loss: {:.4f}'.format(train_result['loss'] / 10, epoch * len(train_loader) + epoch))
            print('Training/training loss', train_result['loss'] / 10, epoch * len(train_loader) + epoch)

        logger.info("=" * 100)
        logger.info(f"epoch: {epoch}")
        # 记录训练中各个指标的信息
        for key, value in results.items():
            logger.info(f"{key}: {value}")
        # 保存在验证集上 macro_f1 最高的模型
        if dev_result['macro_f1'] > best_macro_f1:
            torch.save(model.state_dict(), model_file)
            best_macro_f1 = dev_result['macro_f1']