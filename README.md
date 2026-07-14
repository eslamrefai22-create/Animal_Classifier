# مصنّف حيوانات السافانا — Flask + CNN

مشروع Deployment جاهز: بترفع صورة حيوان، بتتعرض فورًا كمعاينة، وبعد ما
تدوس "صنّف الصورة" بيقولك هي أي نوع (Buffalo / Elephant / Rhino / Zebra)
مع نسبة الثقة.

موديل `Animal_model.pkl` و `class_names.pkl` **متضمّنين بالفعل جوه مجلد
`model/`** — مش محتاج تنسخهم بنفسك، المشروع شغال زي ما هو.

## ✅ إصلاحات اتعملت في النسخة دي

1. **باگ التنبؤ الغلط اتحل**: الموديل بتاعك (EfficientNetB1) فيه أصلاً
   طبقة `Rescaling(1/255)` و `Normalization` مبنية جواه (اتأكدنا من كده
   من `config.json` المخزّن جوه الـ pkl نفسه). الكود القديم كان بيقسم
   الصورة على 255 قبل ما يبعتها للموديل، يعني القيم كانت بتتقسم مرتين،
   وده اللي كان بيخلي التنبؤات غلط (زي الجاموس اللي طلع "Zebra"). دلوقتي
   `app.py` بيبعت الصورة بقيمها الأصلية (0-255) والموديل بنفسه بيعمل
   الـ Rescaling والـ Normalization.

2. **معاينة فورية للصورة**: أول ما تختار صورة، بتتعرض فورًا في نفس
   المكان مع رسالة "✅ الصورة اترفعت" قبل ما تدوس زرار التصنيف أصلاً.

3. **مشكلة الرابط بيفتح جوه VSCode**: ده سببه إن VSCode بيعمل
   Auto Port Forwarding ويفتح الرابط جوه "Simple Browser" المدمج فيه
   بدل المتصفح الحقيقي. أضفنا في `app.py` سطر بيفتح المتصفح الافتراضي
   بتاع جهازك تلقائيًا (كروم / إيدج) أول ما تشغّل `python app.py`،
   فمش هتحتاج تدوس على أي رابط يدويًا خالص. لو لسه بيفتح جوه VSCode
   برضو، دوس بزرار الماوس اليمين على الرابط في التيرمنال واختار
   **"Open Link"**، أو من تبويب **PORTS** تحت في VSCode دوس على أيقونة
   الكرة الأرضية 🌐 بدل الضغط على الرابط مباشرة.

## هيكل المشروع

```
animal_classifier/
├── app.py                        # تطبيق Flask
├── compress_model.py             # سكريبت تضغيط الموديل (اختياري)
├── rebuild_lightweight_model.py  # معمارية بديلة أصغر (اختياري)
├── requirements.txt
├── model/
│   ├── class_names.pkl           # ['Buffalo', 'Elephant', 'Rhino', 'Zebra']
│   └── Animal_model.pkl          # الموديل الكامل (متضمّن بالفعل)
├── static/
│   ├── css/style.css
│   └── uploads/                  # الصور المرفوعة بتتخزن هنا مؤقتًا
└── templates/
    └── index.html
```

## التشغيل محليًا (VSCode)

1. افتح المجلد `animal_classifier` في VSCode (File > Open Folder).
2. افتح Terminal جديد: **Terminal > New Terminal**.
3. اعمل بيئة افتراضية وفعّلها:

```bash
python -m venv venv
# ويندوز:
venv\Scripts\activate
# ماك / لينكس:
source venv/bin/activate
```

4. ثبّت المكتبات (هياخد وقت لأنه بيثبت tensorflow):

```bash
pip install -r requirements.txt
```

5. شغّل المشروع:

```bash
python app.py
```

المتصفح هيفتح لوحده على `http://127.0.0.1:5000`. لو مفتحش، افتحه يدويًا
من أي متصفح (مش من جوه VSCode).

## رفع المشروع على GitHub

- لو الموديل بقى أقل من 25MB بعد الضغط → ارفعه عادي مع باقي الكود.
- لو لسه كبير → أضف `model/*.pkl` و `model/*.h5` لملف `.gitignore`،
  وارفع الموديل مكان تاني (Hugging Face / Google Drive) واكتب رابط
  التحميل في الـ README بتاع الريبو، أو استخدم Git LFS
  (`git lfs track "*.pkl" "*.h5"`) لو عاوز تحتفظ بيه جوه نفس الريبو
  (GitHub نفسه بيسمح لحد 100MB للملف الواحد، لكن Git LFS أنضف).

## أهم نقطة تقنية (سبب كبر الحجم)

قرأنا `config.json` المخزّن جوه `Animal_model.pkl` مباشرة (من غير ما نحتاج
نشغّل الموديل) ولقينا إن المعمارية هي:

```
EfficientNetB1 (backbone)  →  Flatten  →  Dense(256)  →  Dense(128)  →  Dense(64)  →  Dense(4, softmax)
```

الـ `Flatten` بيحول خريطة الـ features اللي طالعة من EfficientNetB1
(بحجم `7×7×1280`) لمتجه ضخم قدره **62,720** رقم، وده بيتوصل بـ
`Dense(256)` → يعني أول Dense layer لوحدها فيها حوالي **16 مليون
parameter**. ده السبب الرئيسي في كبر حجم الملف (270+ MB).

لو حبيت تقلل الحجم مستقبلًا (لـ GitHub مثلًا) من غير ما تضحي بالدقة
كتير، استبدل `Flatten()` بـ `GlobalAveragePooling2D()` وأعد التدريب —
شوف `rebuild_lightweight_model.py`. ده مش مطلوب دلوقتي علشان طلبت نشتغل
بالملفات زي ما هي.
