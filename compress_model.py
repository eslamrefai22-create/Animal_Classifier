"""
شغّل الملف ده على جهازك (لازم يكون عندك tensorflow متثبت) علشان:
 1. تعرف سبب كبر حجم الموديل (بيطبعلك الـ summary).
 2. يحوّل الموديل لصيغة TFLite مع Quantization، وده بيقلل الحجم بشكل كبير.

الاستخدام:
    python compress_model.py
"""

import os
import pickle
import tensorflow as tf

MODEL_PATH = "model/Animal_model.pkl"      # مسار الموديل الأصلي
OUT_DIR = "model"

os.makedirs(OUT_DIR, exist_ok=True)


def load_model():
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return model


def print_summary(model):
    print("\n================= Model Summary =================\n")
    model.summary()

    print("\n=========== أكبر 10 layers من حيث عدد الـ parameters ===========\n")
    layer_params = []
    for layer in model.layers:
        n_params = layer.count_params()
        layer_params.append((layer.name, layer.__class__.__name__, n_params))

    layer_params.sort(key=lambda x: x[2], reverse=True)
    for name, ltype, n in layer_params[:10]:
        print(f"{name:25s} {ltype:20s} {n:,} parameter")

    total = model.count_params()
    print(f"\nإجمالي الـ parameters: {total:,}")
    print("لو لاحظت إن أكبر layer هو Dense كبير جدًا بعد Flatten، ده السبب الرئيسي "
          "في كبر حجم الملف، والحل الجذري هو استبدال Flatten بـ GlobalAveragePooling2D "
          "وإعادة تدريب الموديل (شوف rebuild_lightweight_model.py).")


def convert_to_tflite(model, quantize: str = "dynamic"):
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if quantize == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        out_path = os.path.join(OUT_DIR, "animal_model.tflite")

    elif quantize == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        out_path = os.path.join(OUT_DIR, "animal_model_fp16.tflite")

    else:
        out_path = os.path.join(OUT_DIR, "animal_model_no_quant.tflite")

    tflite_model = converter.convert()
    with open(out_path, "wb") as f:
        f.write(tflite_model)

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"تم الحفظ: {out_path}  ->  الحجم: {size_mb:.2f} MB")
    return out_path, size_mb


if __name__ == "__main__":
    print("بيتم تحميل الموديل...")
    model = load_model()

    print_summary(model)

    print("\n================= تحويل إلى TFLite =================\n")
    _, size_dynamic = convert_to_tflite(model, quantize="dynamic")
    _, size_fp16 = convert_to_tflite(model, quantize="float16")

    print("\n=====================================================\n")
    if min(size_dynamic, size_fp16) <= 25:
        print("تمام، النسخة المضغوطة بقت أقل من 25MB. استخدم ملف .tflite بدل ملف الـ pkl/h5 "
              "في app.py (الكود بيدور عليه تلقائيًا لو موجود في مجلد model/).")
    else:
        print("النسخة المضغوطة لسه أكبر من 25MB. ده معناه إن حجم المشكلة في المعمارية نفسها "
              "مش بس في الأرقام (Dense layer ضخم غالبًا بعد Flatten). "
              "الحل: استخدم rebuild_lightweight_model.py كنقطة بداية لموديل أصغر، "
              "وأعد تدريبه على نفس الداتا، أو استخدم Git LFS / رفع الموديل على "
              "Hugging Face Hub وتحميله وقت التشغيل بدل رفعه على GitHub مباشرة.")
