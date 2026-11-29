

class CharacterTokenizer:

    def __init__(self, training_text):

        # بناء Vocabulary من نص التدريب
        self.vocabulary = sorted(set(training_text))

        # تعريف رمز الأحرف غير المعروفة
        self.unk_token = "<UNK>"

        # إعطاء UNK رقماً خاصاً
        self.unk_token_id = len(self.vocabulary)

        # تحويل كل حرف إلى رقم
        self.stoi = {
            character: index
            for index, character in enumerate(self.vocabulary)
        }

        # إضافة UNK إلى قاموس الحرف إلى الرقم
        self.stoi[self.unk_token] = self.unk_token_id

        # تحويل كل رقم إلى حرف
        self.itos = {
            index: character
            for index, character in enumerate(self.vocabulary)
        }

        # إضافة UNK إلى قاموس الرقم إلى الحرف
        self.itos[self.unk_token_id] = self.unk_token

        # حساب الحجم النهائي للـ Vocabulary
        self.vocab_size = len(self.itos)
        
        self.vocab_size = len(self.stoi)

    def encode(self, input_text):

        return [
            self.stoi.get(character, self.unk_token_id)
            for character in input_text
        ]

    def decode(self, token_ids):

        return "".join([
            self.itos[index]
            for index in token_ids
        ])




