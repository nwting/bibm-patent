from typing import Dict,Tuple

from fire import Fire
from pydantic import BaseModel
from Generator.utils import RelationSentence


class Encoder(BaseModel):
    def encode_x(self, x: str) -> str:
        raise NotImplementedError

    def encode(self, sent: RelationSentence) -> Tuple[str, str]:
        raise NotImplementedError

    def decode(self, x: str, y: str) -> RelationSentence:
        raise NotImplementedError

    def decode_x(self, x: str) -> str:
        raise NotImplementedError

    def safe_decode(self, x: str, y: str) -> RelationSentence:
        text = self.decode_x(x)
        try:
            s = self.decode(x=x, y=y)
        except Exception as e:
            s = RelationSentence(
                tokens=text.split(), head=[], tail=[], label="", error=str(e), raw=y
            )
        return s

    def encode_to_line(self, sent: RelationSentence) -> str:
        raise NotImplementedError

    def decode_from_line(self, line: str) -> RelationSentence:
        raise NotImplementedError

    def parse_line(self, line: str) -> Tuple[str, str]:
        raise NotImplementedError


class GenerateEncoder(Encoder):
    def encode_x(self, r: str) -> str:
        return f"Relation : {r} ."

    def decode_x(self, text: str) -> str:
        return text.split("Relation : ")[-1].strip()[:-2]
        # return text.split("Relation : ")[-1].strip()

    def encode_triplet(self, sent: RelationSentence) -> str:
        s, r, o = sent.as_tuple()
        # return f"Context : {sent.text} E1 : {s} , E2 : {o} .Relation : {r}."
        # if r in ['precedes','specifies']:
        #     return f"Context : {sent.text} .The relation between E1 {s} and E2 {o} is E1 {r} E2 ."
        # else:
        #     return f"Context : {sent.text} .The relation between E1 {s} and E2 {o} is {r} ."

        if r in ['precedes','specifies']:
            return f"E1 : {s} . E2 : {o} . Context : {sent.text} .The relation between E1 {s} and E2 {o} is E1 {r} E2 ."
        else:
            return f"E1 : {s} . E2 : {o} . Context : {sent.text} .The relation between E1 {s} and E2 {o} is {r} ."


    def decode_triplet(self, text: str, label: str,e1:str,e2:str) -> RelationSentence:
        if label in ['precedes','specifies']:
            front, back = text.split(".The relation between E1 ")
            tmp, context1 = front.split("Context : ")
            head, back = back.split(" and E2 ")
            tail, r = back.split(" is ")
            r = r.split(".")[0].strip()
            r=r.split(" ")[1]
        else:
            front, back = text.split(".The relation between E1 ")
            tmp,context1=front.split("Context : ")
            head,back=back.split(" and E2 ")
            tail,r=back.split(" is ")
            r=r.split(".")[0].strip()

        if r==label and e1==head and e2==tail:
            return RelationSentence.from_spans(context1, head, tail, r)
        else:
            if r!=label:
                return RelationSentence.from_spans(context1, head, tail, r+' for label '+label)
            else:
                return RelationSentence.from_spans(context1, head, tail, r + ' for event ' + e1 +' and '+e2)

    def encode_y(self, sent: RelationSentence) -> str:
        return self.encode_x(sent.label) + " " + self.encode_triplet(sent)

    def decode_y(self, text: str, label: str) -> RelationSentence:
        del label
        # front, back = text.split(" . Context : ")
        front, back = text.split("E1 : ")
        e,back=back.split(". Context : ")
        e1,e2=e.split(". E2: ")
        # label = self.decode_x(front + " .")
        label = self.decode_x(front)
        if len(label)>13:
            print(label)
        return self.decode_triplet("Context : " + back, label,e1,e2)

    def decode(self, x: str, y: str) -> RelationSentence:
        r = self.decode_x(x)
        sent = self.decode_y(y, r)
        return sent

    def encode(self, sent: RelationSentence) -> Tuple[str, str]:
        x = self.encode_x(sent.label)
        y = self.encode_y(sent)
        return x, y

    def decode_from_line(self, line: str) -> RelationSentence:
        x, y = self.parse_line(line)
        return self.decode(x, y)

    def encode_to_line(self, sent: RelationSentence) -> str:
        x, y = self.encode(sent)
        return y + "\n"

    def parse_line(self, line: str) -> Tuple[str, str]:
        return "", line.strip()


def select_encoder(name: str) -> Encoder:
    mapping: Dict[str, Encoder] = dict(
        generate=GenerateEncoder(),
    )
    encoder = mapping[name]
    return encoder



if __name__ == "__main__":
    Fire()
