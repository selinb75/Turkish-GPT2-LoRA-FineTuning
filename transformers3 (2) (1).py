

from transformers import AutoTokenizer,AutoModelForCausalLM

model_id = 'ytu-ce-cosmos/turkish-gpt2'
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(model_id)
model.eval()

PROMPTS = [
    "Kurs size nasıl yapılacağını öğretir",
    "Makine öğrenmesi modelleri ",
    "Bu bölüm size açıklar",
    "Yapay zeka teknolojileri gün geçtikçe ge",
    "Derin öğrenme algoritmaları karmaşık ver",
    "Doğal dil işleme modelleri metinleri an",
    "Bilgisayarlı görü sistemleri nesneleri ta",
    "Büyük dil modelleri insan benzeri met",
    "Veri analizi süreci veri setlerini te",
    "Yazılım geliştiriciler yeni teknolojileri ta"
]

"""t0 = time.perf_counter()): İşlemin ne kadar süreceğini hassas bir şekilde ölçmek için başlangıç zamanı kaydedilir.
torch.no_grad() Bloğu: Modelin ağırlıklarını güncellemeyeceğimiz (eğitim yapmadığımız) için gradyan hesaplamalarını devre dışı bırakır. Bu sayede bellek kullanımı azalır ve çıkarım işlemi çok daha hızlı ve verimli gerçekleşir.
"""

import torch
import time
def timed(prompts, max_new_tokens=24):
    t0 = time.perf_counter() #
    with torch.no_grad():
        inputs = tokenizer(prompts, return_tensors="pt", padding=True)
        #1. prompt icin uretilen token uzunlugu
        start = inputs["input_ids"].shape[1]
        out = model.generate(**inputs, max_new_tokens=24, do_sample=False,pad_token_id = tokenizer.eos_token_id)
        result  = tokenizer.decode(out[:,start:], skip_special_tokens=True)
    t1 = time.perf_counter()
    return t1-t0, out.shape[1]-start, result

elapsed,token_len, tokens =  timed(PROMPTS[0])
print(f"Gecen sure: {elapsed:.2f} Token uzunlugu: {token_len} ")

one_by_one_time,one_by_one_token_len=0,0
for prompt in PROMPTS:
    elapsed,token_len,tokens=timed(prompt)
    one_by_one_time+=elapsed
    one_by_one_token_len+=token_len
print(f"gecen sure: {one_by_one_time:.2f}")

inputs = tokenizer(PROMPTS, return_tensors="pt", padding=True)
#1. prompt icin uretilen token uzunlugu
print(inputs["input_ids"].shape)
out = model.generate(**inputs, max_new_tokens=24, do_sample=False,pad_token_id = tokenizer.eos_token_id)
tokenizer.decode(out, skip_special_tokens=True)

elapsed,token_len, tokens =  timed(PROMPTS[0])
print(f"Gecen sure: {elapsed:.2f} Token uzunlugu: {token_len} ")

out

tokens

for i in [2,4,6,8,10]:
    elapsed,token_len, tokens =  timed(PROMPTS[:i])
    print(f"Gonderilen sayisi: {i} Gecen sure: {elapsed:.2f} Token uzunlugu: {token_len} ")

params = model.num_parameters()
print(f"model parametre sayisi : {params}")
for label, width in [('fp32', 4), ('fp16', 2), ('int8', 1)]:
  print(f"{label:5s} model boyutu: {params * width / 1e6:.2f} MB")

tokenizer.chat_template

# Türkçe talimat modeli: "ytu-ce-cosmos/turkish-gpt2-large-750m-instructv0.1"
model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
instruct_tokenizer = AutoTokenizer.from_pretrained(model_id)
instruct_model = AutoModelForCausalLM.from_pretrained(model_id)
instruct_model.eval()

print(instruct_tokenizer.chat_template)

inputs = instruct_tokenizer("who are you  ?", return_tensors="pt", padding=True)
out = instruct_model.generate(**inputs, max_new_tokens=120, do_sample=False,pad_token_id = instruct_tokenizer.eos_token_id)
instruct_tokenizer.decode(out, skip_special_tokens=True)

# Türkçe talimat modeli: "ytu-ce-cosmos/turkish-gpt2-large-750m-instructv0.1"
model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
instruct_tokenizer = AutoTokenizer.from_pretrained(model_id)
instruct_model = AutoModelForCausalLM.from_pretrained(model_id)
instruct_model.eval()
print(instruct_tokenizer.chat_template)
messages = [{"role": "user", "content": "Who are you?"}]
formatted_prompt = instruct_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = instruct_tokenizer(formatted_prompt, return_tensors="pt")
out = instruct_model.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.7, pad_token_id=instruct_tokenizer.eos_token_id)
print(instruct_tokenizer.decode(out[0], skip_special_tokens=True))

instruct_tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
# Türkçe talimat modeli: "ytu-ce-cosmos/turkish-gpt2-large-750m-instruct-v0.1"
messages = [
  {"role": "system", "content": "You are a helpful assistant."},
  {"role": "user", "content": "Hello!"},
  {"role": "assistant", "content": "Hi! How can I help you today?"},
  {"role": "user", "content": "What is a chat template?"},
]
print(instruct_tokenizer.apply_chat_template(messages, tokenize=False))

# Türkçe talimat modeli: "ytu-ce-cosmos/turkish-gpt2-large-750m-instructv0.1"
model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
instruct_tokenizer = AutoTokenizer.from_pretrained(model_id)
instruct_model = AutoModelForCausalLM.from_pretrained(model_id)
instruct_model.eval()
print(instruct_tokenizer.chat_template)

pairs = [
    ("Bu kurs ne hakkında?",
     "Bu kurs, büyük dil modelleri (LLM) kullanarak uygulama geliştirmeyi öğretir."),

    ("Örneklerde hangi kütüphane kullanılıyor?",
     "Tüm örneklerde Hugging Face Transformers kütüphanesi kullanılır."),

    ("GPU'ya ihtiyacım var mı?",
     "Hayır, bu kurstaki tüm örnekler ücretsiz bir CPU ortamında çalışır."),

    ("Her bölüm ne kadar sürüyor?",
     "Her bölüm, alıştırmalar dâhil yaklaşık iki saat sürer."),

    ("Kurs ücretsiz mi?",
     "Evet, kurs ücretsizdir ve hiçbir reklam içermez."),

    ("Kodu nerede çalıştırabilirim?",
     "Kodu bir Google hesabı kullanarak Google Colab üzerinde çalıştırabilirsiniz."),

    ("Önce ne öğrenmeliyim?",
     "Bir modeli eğitmeden önce tokenizer (belirteçleyici) bölümünden başlayın."),

    ("Kendi verilerimi kullanabilir miyim?",
     "Evet, kendi metin verilerinizle bir modeli ince ayar (fine-tuning) yaparak eğitebilirsiniz."),

    ("Token (belirteç) nedir?",
     "Token, bir modelin okuduğu en küçük metin parçasıdır."),

    ("Modeller neden kendilerini tekrar eder?",
     "Küçük modeller daha az metin gördükleri için kendilerini tekrar ederler."),

    ("Çıktıyı nasıl kısaltabilirim?",
     "Ayarlardan üretilecek maksimum yeni token sayısını azaltın."),

    ("Türkçe için hangi model daha iyidir?",
     "Qwen gibi çok dilli modeller Türkçe metinleri daha iyi işler."),

    ("Sonuçlarımı nasıl kontrol edebilirim?",
     "Aynı istem (prompt) üzerinde iki modelin çıktısını karşılaştırın."),

    ("Modeller nerede saklanıyor?",
     "Her model Hugging Face Hub üzerinden indirilir."),
]
PROMPT = "### Selin:\n{instruction}\n\n###Cevap:\n{response}"
print(PROMPT)

yeni_soru = "Yapay zeka modelleri nasıl eğitilir?"

"""**from peft import LoraConfig, TaskType, get_peft_model**: peft (Parameter-Efficient Fine-Tuning) kütüphanesinden gerekli bileşenleri içe aktarır.
**LoraConfig**: Modele LoRA (Low-Rank Adaptation) yöntemini uygulamak için gerekli olan hiperparametre ayarlarını (örneğin r, lora_alpha vb.) yapılandırmayı sağlar.
TaskType: Yapılacak görevin türünü belirler (örneğin nedensel dil modelleme için CAUSAL_LM).



**get_peft_model**: Orijinal modeli ve LoRA yapılandırmasını alarak, sadece eğitilebilir küçük LoRA adaptörlerini içeren yeni bir verimli model oluşturur.
**from transformers import AutoModelForCasualLM:** Yorum satırına alınmış bu kod, normalde Hugging Face Transformers kütüphanesinden dil modelini yüklemek için kullanılan sınıfı içe aktarmaya yarar (fakat burada devre dışı bırakılmıştır).
**model.name_or_path**: Bellekte daha önceden tanımlanmış olan model nesnesinin hangi Hugging Face depo adından (ytu-ce-cosmos/turkish-gpt2) veya yerel yoldan yüklendiğini sorgular ve ekrana yazdırır.




"""

from peft import LoraConfig,TaskType,get_peft_model
#from transformers import AutoModelForCasualLM
model.name_or_path

texts = [PROMPT.format(instruction=instruction,response=response) for instruction,response in pairs]
print(texts[0])

model_id = 'ytu-ce-cosmos/turkish-gpt2'

for target in[['c_attn'],'all-linear']:
    config = LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,bias="none",task_type=TaskType.CAUSAL_LM,target_modules=target)
    temp_model = AutoModelForCausalLM.from_pretrained(model_id)
    model = get_peft_model(temp_model,config)
    traineble = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"{target} Traineble parameters: {traineble}")
    print(f"{target} Total parameters: {total} : ")

model_id = 'ytu-ce-cosmos/turkish-gpt2'

for target in[['c_attn'],'all-linear']:
    config = LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,bias="none",task_type=TaskType.CAUSAL_LM,target_modules=target)
    temp_model = AutoModelForCausalLM.from_pretrained(model_id)
    model = get_peft_model(temp_model,config)
    traineble = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"{target} Traineble parameters: {traineble}")
    print(f"{target} Total parameters: {total} : {100*traineble/total:.2f}%")

from datasets import Dataset
from transformers import Trainer,DataCollatorForLanguageModeling,TrainingArguments

lora_config = LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,bias="none",task_type=TaskType.CAUSAL_LM,target_modules='all-linear')

model = get_peft_model(model,lora_config)


dataset = Dataset.from_dict({'text':texts}).map(lambda samples: tokenizer(samples['text'],truncation=True,max_length=128), batched=True)

args = TrainingArguments(
    output_dir='lora', #Eğitim çıktılarının kaydedileceği klasör.
    max_steps=10,#Toplam 10 optimizer güncellemesi gerçekleştirir.
    per_device_train_batch_size = 4,#Her cihazda bir batch içerisinde 4 örnek işlenir.
    learning_rate=1e-3,#Öğrenme oranı (0.001).
    logging_steps=1,#Her eğitim adımında log bilgisi oluşturur.
    save_strategy = 'no',#Otomatik checkpoint kaydetmez.
    use_cpu = True,#Eğitim CPU üzerinde gerçekleştirilir.
    report_to='no'#WandB, TensorBoard gibi raporlama entegrasyonlarını kapatır.
)

!pip install -qq trackio

# Raporlamayı tamamen kapatmak için boş bir liste ([]) kullanıyoruz
args.report_to = []

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False)
)

trainer.train()

q=pairs[0][0]
q=PROMPT[:-21].format(instruction=q)
inputs=tokenizer(q,return_tensors="pt")
model.generate(**inputs,max_new_tokens=100,do_sample=False,pad_token_id=tokenizer.eos_token_id)
tokenizer.decode(out)

q = pairs[0][0]
a = pairs[0][1]
PROMPT.format(instruction=q, response=a)

q=input("soru gir:")
q=PROMPT.format(instruction=q,response='')[:-11]
inputs=tokenizer(PROMPT.format(instruction=q,response=''),return_tensors="pt")
model.generate(**inputs,max_new_tokens=100,do_sample=False,pad_token_id=tokenizer.eos_token_id)
tokenizer.decode(out)
PROMPT

from transformers import AutoModelForCausalLM

def answer(loaded_model, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(loaded_model.device)
    out = loaded_model.generate(**inputs, max_new_tokens=40, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0], skip_special_tokens=True)

# Temel (eğitilmemiş) modeli yükleyelim
base_model = AutoModelForCausalLM.from_pretrained('ytu-ce-cosmos/turkish-gpt2')
base_model.eval()

# Şablonu bozmadan, sadece cevap alanını boş bırakarak formatlayalım
q = pairs[0][0]
q = PROMPT.format(instruction=q, response="")

print("egitilmis model \n", answer(model, q))
#
print("-" * 40)
print("Modelin Yanıtı:\n", answer(base_model, q))

model_id

model.save_pretrained(model_id+'İBB_LLM_Uygulamalari')

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Gerçek kaydedilen klasör adını (alt çizgisiz ve Türkçe karakterli halini) yazıyoruz
saved_adapter_path = '/content/ytu-ce-cosmos/turkish-gpt2İBB_LLM_Uygulamalari'
base_model_id = 'ytu-ce-cosmos/turkish-gpt2'

# 1. Temel modeli ve tokenizer'ı yükleyelim
tok = AutoTokenizer.from_pretrained(base_model_id)
tok.pad_token = tok.eos_token
tok.padding_side = 'left'

base_m = AutoModelForCausalLM.from_pretrained(base_model_id)

# 2. Kaydedilen LoRA adaptörünü temel modelin üzerine yükleyelim
loaded_peft_model = PeftModel.from_pretrained(base_m, saved_adapter_path)
loaded_peft_model.eval()

print("Model ve LoRA adaptörü başarıyla geri yüklendi!")

# Yüklenen model ile test yapalım
test_q = pairs[0][0]
formatted_prompt = PROMPT[:-21].format(instruction=test_q)

inputs = tok(formatted_prompt, return_tensors='pt')
start_idx = inputs["input_ids"].shape[1]

with torch.no_grad():
    outputs = loaded_peft_model.generate(**inputs, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)

print("Soru:", test_q)
print("Cevap:", tok.decode(outputs[0, start_idx:], skip_special_tokens=True))

!du -sh /content/ytu-ce-cosmos/turkish-gpt2_IBB_LLM_Uygulamari


!cp -r /content/ytu-ce-cosmos/turkish-gpt2_IBB_LLM_Uygulamari  /content/drive/MyDrive/



# Depo zaten varsa hata vermemesi için exist_ok=True ekliyoruz
create_repo('ismek-llm-uygulamalari-dersi', private=False, exist_ok=True)

# Commented out IPython magic to ensure Python compatibility.
# %%writefile /content/ytu-ce-cosmos/README.md
# # 🚀 İSMEK LLM Uygulamaları Dersi: Türkçe GPT-2 ile Soru-Cevap Yolculuğu
# 
# Selamlar! Bu depo, İBB İSMEK çatısı altında gerçekleştirdiğimiz **Büyük Dil Modelleri (LLM) Uygulamaları Dersi** kapsamında yaptığımız heyecan verici bir uygulamanın sonuçlarını barındırıyor.
# 
# ## 🎯 Bu Çalışmada Ne Yapmayı Amaçladık?
# İnternetteki devasa Türkçe metinlerle önceden eğitilmiş olan temel bir yapay zeka modelini alıp (**turkish-gpt2**), onu kendi özel alanımızda konuşabilen akıllı bir asistana dönüştürmek istedik. Hedefimiz, modelin dersimizin içeriği, kurallar ve teknik detaylarla ilgili sorduğumuz sorulara doğrudan ve doğru yanıtlar üretebilmesini sağlamaktı.
# 
# ## 🛠️ Arkada Hangi Teknolojiler Çalışıyor?
# - **Ana Kahramanımız (Base Model):** `ytu-ce-cosmos/turkish-gpt2` (124 milyon parametrelik hafif ve hızlı bir model)
# - **Eğitim Tekniği:** **LoRA (Low-Rank Adaptation)**. Modelin tüm devasa yapısını değiştirmek yerine, sadece küçük ek katmanlar ekleyerek eğittik.
# - **Hedef Katmanlar:** Modelin tüm doğrusal (`all-linear`) katmanlarını hedef alarak öğrenme sürecini çok daha dengeli hale getirdik.
# - **Araç Kutumuz:** Hugging Face `transformers`, `peft`, `datasets` kütüphaneleri ve çalışmamızı yürüttüğümüz Google Colab.
# 
# ## 📊 Akıllıca ve Tasarruflu Bir Eğitim (%0.94 Formülü)
# Modelin devasa boyutunu düşününce onu sıfırdan eğitmek çok ciddi bir güç gerektirirdi. Biz LoRA kullanarak ne yaptık?
# - **Modelin Toplam Boyutu:** ~125 Milyon parametre
# - **Bizim Eğittiğimiz Kısım:** Sadece ~1.17 Milyon parametre
# - **Eğitilen Oran:** **%0.94**
# 
# Orijinal modelin hafızasını neredeyse hiç bozmadan, sadece %1'lik küçücük bir kısmı eğiterek yepyeni yetenekler kazandırdık. Bu sayede saatlerce sürecek işlemleri bilgisayarı hiç yormadan, dakikalar içinde tamamladık!
# 
# ## 🏋️ Eğitim Nasıl Geçti?/content/ytu-ce-cosmos/README.md
# Kursun işleyişi, süreleri, gereksinimleri gibi pratik soru-cevap çiftlerinden oluşan minik ama nokta atışı bir veri seti hazırladık. Modelimiz bu verilerle tam 100 adım boyunca CPU üzerinde antrenman yaptı.
# 
# ## 🚀 Bu Modeli Kendi Kodunuzda Nasıl Çalıştırırsınız?
# Yaptığımız bu ince ayarlı modeli kendi projelerinize dahil etmek ve test etmek isterseniz, aşağıdaki tatlı kod bloğunu çalıştırmanız yeterli:
# 
# ```python
# from transformers import AutoModelForCausalLM, AutoTokenizer
# from peft import PeftModel
# 
# # Temel modelimizi ve yükleyeceğimiz adaptörü tanımlıyoruz
# model_id = 'ytu-ce-cosmos/turkish-gpt2'
# saved_adapter_path = 'MuhammetOzturk/Ismek_LLM_Uygulamari_Dersi'
# 
# # Tokenizer ve modeli çağırıyoruz
# tokenizer = AutoTokenizer.from_pretrained(model_id)
# base_model = AutoModelForCausalLM.from_pretrained(model_id)
# 
# # Hazırladığımız sihirli LoRA katmanını temel modele giydiriyoruz
# model = PeftModel.from_pretrained(base_model, saved_adapter_path)
# model.eval()
# ```
# ### Katilimci Listesi
# - Buse Düşer
# - Alperen Kaban
# - Enes Furkan Macit
# - Mustafa Yatağan
# - Selin Bıçakçı
# - İbrahim Halil Soydan
# - Ayse Karagozlu
# - Volkan Ozdikilikler
# - Egnar Ozdikilikler
# - Emirhan Ozeren
# - Mustafa Haluk Sekercioglu


