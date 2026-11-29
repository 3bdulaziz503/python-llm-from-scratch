
from pathlib import Path
import torch


# 1. تحديد مسارات المشروع
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PATH = DATA_DIR / "train.txt"
VALIDATION_PATH = DATA_DIR / "validation.txt"


# 2. قراءة بيانات التدريب والتحقق
with open(TRAIN_PATH, "r", encoding="utf-8") as file:
    train_text = file.read()

with open(VALIDATION_PATH, "r", encoding="utf-8") as file:
    validation_text = file.read()


# 3. إنشاء Vocabulary من بيانات التدريب فقط
vocabulary = sorted(list(set(train_text)))

vocab_size = len(vocabulary)


# 4. إنشاء قاموس تحويل الأحرف إلى أرقام
stoi = {
    character: index
    for index, character in enumerate(vocabulary)
}


# 5. إنشاء قاموس تحويل الأرقام إلى أحرف
itos = {
    index: character
    for index, character in enumerate(vocabulary)
}


# 6. تعريف دالة Encoding
def encode(text):
    return [stoi[character] for character in text]


# 7. تعريف دالة Decoding
def decode(token_ids):
    return "".join([itos[index] for index in token_ids])


# 8. التأكد من عدم وجود أحرف مجهولة
unknown_characters = set(validation_text) - set(vocabulary)

if unknown_characters:
    raise ValueError(
        f"Unknown characters found: {unknown_characters}"
    )


# 9. تحويل النصوص إلى Token IDs
train_ids = encode(train_text)
validation_ids = encode(validation_text)


# 10. تحويل Token IDs إلى PyTorch Tensors
train_tensor = torch.tensor(train_ids, dtype=torch.long)

validation_tensor = torch.tensor(
    validation_ids,
    dtype=torch.long
)


# 10.5. إنشاء Input وTarget

# تحديد طول السياق
block_size = 8

# استخراج المدخلات
x = train_tensor[:block_size]

# استخراج الأهداف
y = train_tensor[1:block_size + 1]


# 10.6. عرض النتائج
print("\n" + "=" * 50)
print("INPUT AND TARGET TOKENS")
print("=" * 50)

print(f"\nBlock Size: {block_size}")

print("\nInput (X):")
print(x.tolist())

print("\nTarget (Y):")
print(y.tolist())


# 10.7. تحويل الأرقام إلى أحرف لسهولة الفهم
print("\nInput Text:")
print(decode(x.tolist()))

print("\nTarget Text:")
print(decode(y.tolist()))


# 10.8. التحقق من الإزاحة
print("\nAlignment Check:")
print(torch.equal(x[1:], y[:-1]))

# 10.9. إنشاء Batches

# عدد العينات في كل دفعة
batch_size = 4

# دالة لاستخراج دفعة من البيانات
def get_batch(split):

    # تحديد مجموعة البيانات المطلوبة
    if split == "train":
        data = train_tensor
    else:
        data = validation_tensor

    # اختيار مواقع عشوائية لبداية العينات
    ix = torch.randint(
        0,
        len(data) - block_size,
        (batch_size,)
    )

    # إنشاء المدخلات X
    xb = torch.stack([
        data[i:i + block_size] for i in ix
    ])

    # إنشاء الأهداف Y (الحرف التالي لكل حرف)
    yb = torch.stack([
        data[i + 1:i + block_size + 1] for i in ix
    ])

    return xb, yb

# 10.10. اختبار إنشاء دفعة تدريب

xb, yb = get_batch("train")

# التحقق من صحة العلاقة بين X و Y
print("\nBatch Alignment Check:")

for i in range(batch_size):
    is_correct = torch.equal(xb[i, 1:], yb[i, :-1])
    print(f"Sample {i + 1}: {is_correct}")

print("\n" + "=" * 50)
print("BATCHES")
print("=" * 50)

print(f"\nBatch Size: {batch_size}")
print(f"Block Size: {block_size}")

print("\nInput Batch Shape:")
print(xb.shape)

print("\nTarget Batch Shape:")
print(yb.shape)

print("\nInput Batch (X):")
print(xb)

print("\nTarget Batch (Y):")
print(yb)

# عرض النصوص المقابلة لكل عينة
print("\nDecoded Batch Samples:")

for i in range(batch_size):
    print(f"\nSample {i + 1}:")
    print("X:", decode(xb[i].tolist()))
    print("Y:", decode(yb[i].tolist()))

# 11. عرض النتائج
print("=" * 50)
print("DATASET TENSOR CONVERSION")
print("=" * 50)

print(f"\nVocabulary Size: {vocab_size}")

print("\nTraining Tensor:")
print(f"Shape: {train_tensor.shape}")
print(f"Dimensions: {train_tensor.ndim}")
print(f"Data Type: {train_tensor.dtype}")
print(f"Number of Elements: {train_tensor.numel()}")
print(f"Device: {train_tensor.device}")
print(f"Memory: {train_tensor.numel() * train_tensor.element_size() / (1024 ** 2):.2f} MB")

print("\nValidation Tensor:")
print(f"Shape: {validation_tensor.shape}")
print(f"Dimensions: {validation_tensor.ndim}")
print(f"Data Type: {validation_tensor.dtype}")
print(f"Number of Elements: {validation_tensor.numel()}")

# 12. اختبار استرجاع جزء من النص
sample_ids = train_tensor[:100].tolist()

decoded_sample = decode(sample_ids)

print("\nDecoded Sample (First 100 Characters):")
print(decoded_sample)

print("\nDataset Tensor Conversion Completed Successfully!")
