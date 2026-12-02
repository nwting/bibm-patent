from typing import List, Dict

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import T5Tokenizer

class MyDatasetForPretrain(Dataset):
    def __init__(self,args, data: Dict, tokenizer: T5Tokenizer):
        self.data = data
        self.tokenizer = tokenizer
        self.args=args
        # self.labels_map = {value: key for key, value in classes_map.items()}
    def __getitem__(self, index):
        text=self.data['x_list'][index]
        label=self.data['y_list'][index]
        # sentence=self.data[index]['sentence']
        # e1 = self.data[index]['e1']
        # e2 = self.data[index]['e2']
        # label=self.data[index]['label']
        #
        # text=self.args.prefix_text+sentence+self.args.prompt_1+e1+self.args.prompt_2+e2+"relation:"
        text_encoded = self.tokenizer.encode_plus(text=text,
                                                  add_special_tokens=True,  # T5没有[CLS]和[SEP]，有结束符</s>
                                                  return_attention_mask=True)
        labels_id = self.tokenizer.encode(text=label,
                                          add_special_tokens=True)  # 在末尾添加 </s>
        return {
            "input_ids": text_encoded["input_ids"],
            "attention_mask": text_encoded["attention_mask"],
            "labels": labels_id
        }

    def __len__(self):
        return len(self.data['x_list'])

    def collate_fn(self, batch):
        input_ids_list = [torch.tensor(instance['input_ids']) for instance in batch]
        input_ids_pad = pad_sequence(input_ids_list, batch_first=True, padding_value=self.tokenizer.pad_token_id)

        attention_mask_list = [torch.tensor(instance['attention_mask']) for instance in batch]
        attention_mask_pad = pad_sequence(attention_mask_list, batch_first=True, padding_value=0)

        labels_list = [torch.tensor(instance['labels']) for instance in batch]
        labels_pad = pad_sequence(labels_list, batch_first=True, padding_value=self.tokenizer.pad_token_id)

        return {
            "input_ids": torch.tensor(input_ids_pad),
            "attention_mask": torch.tensor(attention_mask_pad),
            "labels": torch.tensor(labels_pad)
        }
class MyDataset(Dataset):
    def __init__(self,args, data: List[Dict], tokenizer: T5Tokenizer, classes_map: Dict):
        self.data = data
        self.tokenizer = tokenizer
        self.args=args
        self.labels_map = {value: key for key, value in classes_map.items()}
    def __getitem__(self, index):
        sentence=self.data[index]['sentence']
        e1 = self.data[index]['e1']
        e2 = self.data[index]['e2']
        label=self.data[index]['label']

        text=self.args.prefix_text+sentence+self.args.prompt_1+e1+self.args.prompt_2+e2+"relation:"
        text_encoded = self.tokenizer.encode_plus(text=text,
                                                  add_special_tokens=True,  # T5没有[CLS]和[SEP]，有结束符</s>
                                                  return_attention_mask=True)
        labels_id = self.tokenizer.encode(text=self.labels_map[label],
                                          add_special_tokens=True)  # 在末尾添加 </s>
        return {
            "input_ids": text_encoded["input_ids"],
            "attention_mask": text_encoded["attention_mask"],
            "labels": labels_id
        }

    def __len__(self):
        return len(self.data)

    def collate_fn(self, batch):
        input_ids_list = [torch.tensor(instance['input_ids']) for instance in batch]
        input_ids_pad = pad_sequence(input_ids_list, batch_first=True, padding_value=self.tokenizer.pad_token_id)

        attention_mask_list = [torch.tensor(instance['attention_mask']) for instance in batch]
        attention_mask_pad = pad_sequence(attention_mask_list, batch_first=True, padding_value=0)

        labels_list = [torch.tensor(instance['labels']) for instance in batch]
        labels_pad = pad_sequence(labels_list, batch_first=True, padding_value=self.tokenizer.pad_token_id)

        return {
            "input_ids": torch.tensor(input_ids_pad),
            "attention_mask": torch.tensor(attention_mask_pad),
            "labels": torch.tensor(labels_pad)
        }