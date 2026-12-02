from pathlib import Path
from typing import List, Optional, Tuple

import torch
from fire import Fire
from tqdm import tqdm
from transformers import (IntervalStrategy, Pipeline, TrainingArguments,
                          pipeline, set_seed)

from Generator.encoding import select_encoder
from Generator.transformer_base import run_clm, run_summarization
from Generator.utils import DynamicModel, RelationData, RelationSentence


class RelationModel(DynamicModel):
    model_dir: str
    data_dir: str
    model_name: str
    do_pretrain: bool
    encoder_name: str
    pipe_name: str
    batch_size: int = 16  ##64
    grad_accumulation: int = 2
    random_seed: int = 42
    warmup_ratio: float = 0.2
    lr_pretrain: float = 3e-4
    lr_finetune: float = 3e-5 #3e-5
    epochs_pretrain: int = 3 #3--10--20
    epochs_finetune: int = 50 #5--10--50
    train_fp16: bool = True

    def fit(self, path_train: str, path_dev: Optional[str] = None):
        raise NotImplementedError

    def run(self, *args, **kwargs):
        raise NotImplementedError

    def decode(self, *args, **kwargs):
        raise NotImplementedError

    def get_lr(self) -> float:
        return self.lr_pretrain if self.do_pretrain else self.lr_finetune

    def get_epochs(self) -> int:
        return self.epochs_pretrain if self.do_pretrain else self.epochs_finetune

    def make_pipe(self, **kwargs) -> Pipeline:
        pipe = pipeline(
            self.pipe_name,
            model=self.model_dir,
            tokenizer=self.model_name,
            device=0 if torch.cuda.is_available() else -1,
            **kwargs,
        )
        pipe.model.config.pad_token_id = pipe.model.config.eos_token_id
        return pipe

    def get_encoder(self):
        return select_encoder(self.encoder_name)

    def get_train_args(self, do_eval: bool) -> TrainingArguments:
        return TrainingArguments(
            seed=self.random_seed,
            do_train=True,
            do_eval=do_eval or None,  # False still becomes True after parsing
            overwrite_output_dir=True,
            per_device_train_batch_size=self.batch_size,
            gradient_accumulation_steps=self.grad_accumulation,
            warmup_ratio=self.warmup_ratio,
            output_dir=self.model_dir,
            save_strategy=IntervalStrategy.EPOCH,
            evaluation_strategy=IntervalStrategy.EPOCH
            if do_eval
            else IntervalStrategy.NO,
            learning_rate=self.get_lr(),
            num_train_epochs=self.get_epochs(),
            load_best_model_at_end=True,
            fp16=self.train_fp16,
        )


class RelationGenerator(RelationModel):
    model_name: str = "microsoft/biogpt"
    block_size: int = 250  #128
    encoder_name: str = "gpt_new_generate"
    pipe_name: str = "text-generation"
    def fit(self, path_train: str, path_dev: Optional[str] = None):
        data_args = run_clm.DataTrainingArguments(
            concat_texts=False,
            train_file=path_train,
            validation_file=path_dev,
            overwrite_cache=True,
            block_size=self.block_size,
        )
        train_args = self.get_train_args(do_eval=path_dev is not None)
        model_args = run_clm.ModelArguments(model_name_or_path=self.model_name)#在这里model_name="gpt2"，即指明了用gpt2预训练模型进行的微调
        run_clm.main(
            model_args=model_args, training_args=train_args, data_args=data_args
        )

    def generate(
            self, relation: str, num: int, pipe: Pipeline
    ) -> Tuple[List[RelationSentence], List[str]]:
        set_seed(self.random_seed)
        encoder = self.get_encoder()#encoder这里的作用主要是将输入数据进行模板处理
        prompt = encoder.encode_x(relation)
        sents, raw = [], []
        errors = set()

        while len(sents) < num:
            outputs = pipe(
                [prompt],
                num_return_sequences=self.batch_size,
                max_length=self.block_size,
                do_sample=True
            )
            outputs=outputs[0]
            for o in outputs:
                raw.append(o["generated_text"] + "\n")
                print(o)
                x, y = encoder.parse_line(raw[-1])
                y = y.replace('Context:', 'Context :').replace('E1:', 'E1 :').replace(', E2:', ' , E2 :').replace('.Relation:', ' .Relation :')
                try:
                    s = encoder.decode(x=prompt, y=y)
                    # print(s)
                    if s.is_valid():
                        sents.append(s)
                except Exception as e:
                    errors.add(str(e))
                    print(errors)

            print(dict(target=num, success=len(sents), raw=len(raw)))

        assert len(sents) >= num
        print(dict(prompt=prompt, success_rate=len(sents) / len(raw), errors=errors))
        return sents[:num], raw

    def run(
            self,
            labels: List[str],
            path_out: Path,
            num_samples_per_relation: int,
            device: torch.device = torch.device("cuda"),
    ) -> RelationData:
        pipe = self.make_pipe()
        sents_all, raw_all = [], []
        for relation in tqdm(labels):
            sents, raw = self.generate(relation, num_samples_per_relation, pipe=pipe)
            sents_all.extend(sents)
            raw_all.extend(raw)

        with open(path_out, "w") as f:
            f.write("".join(raw_all))

        data = RelationData(sents=sents_all)
        return data

    def decode(self, *args, **kwargs):
        pass



def select_model(name: str, **kwargs) -> RelationModel:
    mapping = dict(
        generate=RelationGenerator(**kwargs),
    )
    model = mapping[name]
    print(dict(select_model=model))
    return model


if __name__ == "__main__":
    Fire()
