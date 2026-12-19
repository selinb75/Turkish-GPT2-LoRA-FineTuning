# İSMEK LLM Uygulamaları Dersi: Türkçe GPT-2 ile Soru-Cevap

Bu depo, İBB İSMEK bünyesindeki **Büyük Dil Modelleri (LLM) Uygulamaları Dersi** kapsamında gerçekleştirilen çalışmaya ait LoRA adaptörünü içermektedir.

Çalışmada, Türkçe metinlerle önceden eğitilmiş `ytu-ce-cosmos/turkish-gpt2` modeli, ders içeriğine yönelik soru-cevap örnekleri kullanılarak ince ayarlanmıştır.

## Projenin Amacı

Temel modelin tüm parametrelerini yeniden eğitmek yerine LoRA yöntemiyle daha az hesaplama kaynağı kullanarak belirli bir alana uyarlanmasını sağlamaktır.

## Kullanılan Teknolojiler

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Hub
- PEFT
- Datasets
- Google Colab
- LoRA (Low-Rank Adaptation)

## Çalışmanın Özeti

| Özellik | Değer |
| --- | --- |
| Temel model | ytu-ce-cosmos/turkish-gpt2 |
| Model türü | GPT-2 |
| Dil | Türkçe |
| İnce ayar yöntemi | LoRA |
| Görev | Soru-cevap biçiminde metin üretimi |
| Eğitim adımı | 10 |
| Eğitim ortamı | Google Colab, CPU |
| Eğitim verisi | 14 soru-cevap örneği |
| Batch Size | 4 |
| Learning Rate | 0.001 |
| Maksimum token uzunluğu | 128 |

## LoRA Yapılandırması

Eğitim sırasında temel modelin tüm parametrelerini güncellemek yerine LoRA adaptörlerinin eğitilmesi hedeflenmiştir.

- **LoRA Rank (r):** 8
- **LoRA Alpha:** 16
- **LoRA Dropout:** 0.05
- **Hedef katmanlar:** all-linear
- **Görev türü:** CAUSAL_LM
- **Bias:** none

Çalışmada `c_attn` ve `all-linear` hedef katmanları için eğitilebilir parametre sayıları da karşılaştırılmıştır.

## Eğitim Verisi

Eğitimde dersin içeriği ve işleyişiyle ilgili hazırlanmış 14 soru-cevap örneği kullanılmıştır.

Veri setinde aşağıdaki konular yer almaktadır:

- Büyük dil modelleri (LLM)
- Tokenizer ve token kavramları
- Fine-tuning
- Model eğitimi
- Hugging Face Hub
- Google Colab
- Ders içeriği ve gereksinimleri

## Çalışma Kapsamında Gerçekleştirilen İşlemler

- Önceden eğitilmiş dil modellerinin yüklenmesi
- Tokenization ve metin üretimi
- Tekli ve toplu çıkarım (Batch Inference)
- Çıkarım sürelerinin ölçülmesi
- Model parametrelerinin incelenmesi
- FP32, FP16 ve INT8 için teorik model boyutlarının hesaplanması
- SmolLM2-135M-Instruct ile Chat Template uygulamaları
- LoRA ile Fine-Tuning
- Eğitilebilir parametrelerin karşılaştırılması
- Temel model ile ince ayarlanmış modelin çıktılarının karşılaştırılması
- LoRA adaptörünün kaydedilmesi ve yeniden yüklenmesi
- Hugging Face Hub üzerinde model paylaşımı

## Kurulum

```bash
pip install transformers peft datasets accelerate safetensors
```

## Modeli Yükleme

Bu depo tam bir dil modeli değil, temel GPT-2 modeliyle birlikte kullanılması gereken LoRA adaptörünü içermektedir.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL_ID = "ytu-ce-cosmos/turkish-gpt2"
ADAPTER_REPO_ID = "rabbit4/ismek-llm-uygulamalari-dersi"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID)

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_REPO_ID
)

model = model.to(device)
model.eval()

print(f"Model hazır. Kullanılan cihaz: {device}")
```

## Metin Üretme

Eğitim sırasında kullanılan soru-cevap şablonuna uygun olarak model test edilebilir.

```python
question = "Bu kurs ne hakkında?"

prompt = f"### Selin:\n{question}\n\n###Cevap:\n"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

generated_tokens = outputs[0, inputs["input_ids"].shape[1]:]

answer = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
)

print("Soru:", question)
print("Cevap:", answer)
```

## Sınırlılıklar

- Bu çalışma eğitim ve deneysel uygulama amacıyla hazırlanmıştır.
- Model genel amaçlı bir sohbet asistanı değildir.
- Eğitim verisi sınırlıdır.
- Model her soruya doğru veya tutarlı cevap vermeyebilir.
- Üretilen bilgiler doğrulanmadan kullanılmamalıdır.

## Referanslar

- [İSMEK LLM Uygulamaları Dersi - Ortak Model Deposu](https://huggingface.co/MuhammetOzturk/Ismek_LLM_Uygulamari_Dersi)
- [Türkçe GPT-2](https://huggingface.co/ytu-ce-cosmos/turkish-gpt2)
- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Hugging Face PEFT](https://huggingface.co/docs/peft)
  
## Hugging Face Modeli

İBB İSMEK LLM Uygulamaları Dersi kapsamında,
Türkçe GPT-2 modeli LoRA yöntemiyle ince ayarlanmıştır.

Eğitilen LoRA adaptörüne ve model bilgilerine
aşağıdaki bağlantıdan ulaşabilirsiniz.

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model-yellow)](https://huggingface.co/rabbit4/ismek-llm-uygulamalari-dersi)
## Katılımcılar

- Buse Düşer
- Alperen Kaban
- Enes Furkan Macit
- Mustafa Yatağan
- Selin Bıçakçı
- İbrahim Halil Soydan
- Ayse Karagozlu
- Volkan Ozdikilikler
- Egnar Ozdikilikler
- Emirhan Ozeren
- Mustafa Haluk Sekercioglu
