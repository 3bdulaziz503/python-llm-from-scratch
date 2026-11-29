
import torch


# 1. إنشاء Python List
numbers = [20, 43, 50, 50, 53]

print("Python List:")
print(numbers)


# 2. تحويل List إلى PyTorch Tensor
tensor = torch.tensor(numbers)

print("\nPyTorch Tensor:")
print(tensor)


# 3. معرفة نوع البيانات
print("\nData Type:")
print(tensor.dtype)


# 4. معرفة شكل Tensor
print("\nTensor Shape:")
print(tensor.shape)


# 5. معرفة عدد الأبعاد
print("\nTensor Dimensions:")
print(tensor.ndim)


# 6. معرفة عدد العناصر
print("\nNumber of Elements:")
print(tensor.numel())


# 7. معرفة الجهاز المستخدم
print("\nDevice:")
print(tensor.device)
