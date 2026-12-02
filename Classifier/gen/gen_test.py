from torch.utils.data import DataLoader
from transformers import T5Tokenizer, T5Config, T5ForConditionalGeneration

from Classifier.gen.dataset import MyDataset
from Classifier.gen.utils import read_json, test


def gen_test(args,logger,tepath,tagpath,save_path):
    device = args.device
    model_path = args.HFmodel
    logger.info("----test----")
    test_data=read_json(tepath)
    tokenizer=T5Tokenizer.from_pretrained(model_path)
    classes_map = read_json(tagpath)
    test_set = MyDataset(args, test_data, tokenizer, classes_map)
    test_loader = DataLoader(test_set,
                              batch_size=1,
                              shuffle=False,
                              pin_memory=True,
                              num_workers=0,
                              collate_fn=test_set.collate_fn,
                              drop_last=False)
    # model, load weights
    config = T5Config.from_pretrained(model_path)
    model_file = str(f"SaveModels/gen/{args.dataset}/model.bin")
    model = T5ForConditionalGeneration.from_pretrained(model_file, config=config)
    model.to(device)

    labels_id_list = []
    for cls in classes_map.keys():
        labels_id = tokenizer.encode(text=cls, add_special_tokens=False)
        labels_id_list.append(labels_id[0])

    # test
    test_result = test(model=model, device=args.device, data_loader=test_loader, label_id_list=labels_id_list,save_path=save_path)
    print(test_result)
    results = {
        'test_accuracy': test_result['accuracy'],
        'test_macro_f1': test_result['macro_f1'],
        'test_micro_f1': test_result['micro_f1'],
        'test_weighted_f1': test_result['weighted_f1']
    }
    # 记录训练中各个指标的信息
    for key, value in results.items():
        logger.info(f"{key}: {value}")