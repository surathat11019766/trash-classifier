import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- เตรียม Dataset ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2  # แบ่ง 20% เป็น validation
)

train_generator = train_datagen.flow_from_directory(
    'trash_dataset',          # โฟลเดอร์ dataset
    target_size=(224,224),    # ขนาดภาพสำหรับโมเดล
    batch_size=32,
    class_mode='categorical',
    subset='training'         # ใช้เป็น training set
)

val_generator = train_datagen.flow_from_directory(
    'trash_dataset',
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical',
    subset='validation'       # ใช้เป็น validation set
)

# --- สร้างโมเดล CNN ---
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(train_generator.num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --- ฝึกโมเดล ---
model.fit(train_generator, validation_data=val_generator, epochs=10)

# --- บันทึกโมเดล ---
model.save('trash_classifier_3class.h5')
print("โมเดลถูกบันทึกเรียบร้อยแล้ว: trash_classifier_3class.h5")

