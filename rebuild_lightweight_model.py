"""
نموذج بديل أصغر بكتير من موديلك الحالي، مبني على MobileNetV2 (Transfer Learning)
+ GlobalAveragePooling2D بدل Flatten.

السبب اللي غالبًا خلّى موديلك 270+ MB هو استخدام Flatten() بعد طبقات الـ Conv،
وده بيحول خريطة الـ features (مثلاً 7x7x512) لمتجه ضخم (25,088) بيتوصل بـ Dense
كبير جدًا = ملايين الـ parameters زيادة عن اللزوم.

GlobalAveragePooling2D بيحول نفس الخريطة لمتجه بحجم عدد الـ channels بس (512 مثلاً)
وده بيقلل عدد الـ parameters بشكل جذري من غير ما يأثر على الدقة عمليًا.

استخدم الملف ده كنقطة بداية، درّبه على نفس الداتا اللي درّبت بيها موديلك الأصلي.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

NUM_CLASSES = 4          # Buffalo, Elephant, Rhino, Zebra
IMG_SIZE = (224, 224, 3)


def build_model():
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=IMG_SIZE,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False   # فريز الـ backbone في البداية

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu"),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


if __name__ == "__main__":
    model = build_model()
    model.summary()
    print(f"\nإجمالي الـ parameters: {model.count_params():,}")
    print("موديل MobileNetV2 بالكامل (بدون التدريب) بيكون عادةً حوالي 9-14 MB بس.")

    # بعد كده كمّل التدريب على الداتا بتاعتك:
    #
    # history = model.fit(train_ds, validation_data=val_ds, epochs=10)
    # model.save("model/Animal_model_light.keras")
