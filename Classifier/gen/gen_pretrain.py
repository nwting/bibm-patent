import torch
from torch.utils.data import DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration, Adafactor, AdamW
from transformers.optimization import AdafactorSchedule, get_linear_schedule_with_warmup

from Classifier.gen.dataset import MyDataset, MyDatasetForPretrain
from Classifier.gen.utils import read_json, train_one_epoch, prepare_masked_data, pretrain_one_epoch


def gen_pretrain(args,logger,trpath,model_file):
    device=args.device
    model_path=args.HFmodel
    # 日志及模型保存
    # model_file = str(f"SaveModels/gen/{args.dataset}/pretrain/model.bin")
    logger.info("----T5-pretrain----")
    # data
    train_data=prepare_masked_data(trpath)
    # tokenizer
    tokenizer = T5Tokenizer.from_pretrained(model_path)
    train_set = MyDatasetForPretrain(args,train_data,tokenizer)
    train_loader = DataLoader(train_set,
                              batch_size=args.gen_batch_size,
                              shuffle=True,
                              sampler=None,
                              pin_memory=True,
                              # num_workers=args.num_workers,
                              collate_fn=train_set.collate_fn,
                              drop_last=True)
    # model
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
    for epoch in range(args.gen_pretrain_epochs):
        train_result = pretrain_one_epoch(model=model,
                                       device=device,
                                       data_loader=train_loader,
                                       epoch=epoch,
                                       optimizer=optimizer,
                                       lr_scheduler=lr_scheduler)
        results = {
            'learning_rate': optimizer.param_groups[0]["lr"],
            'pretrain_loss': train_result['loss'],
        }
        if epoch % 10 == 9:
            logger.info('PreTraining/pretraining loss: {:.4f}'.format(train_result['loss'] / 10, epoch * len(train_loader) + epoch))
            print('PreTraining/pretraining loss', train_result['loss'] / 10, epoch * len(train_loader) + epoch)

        logger.info("=" * 100)
        logger.info(f"epoch: {epoch}")
        # 记录训练中各个指标的信息
        for key, value in results.items():
            logger.info(f"{key}: {value}")
        # 保存模型
        torch.save(model.state_dict(), model_file)