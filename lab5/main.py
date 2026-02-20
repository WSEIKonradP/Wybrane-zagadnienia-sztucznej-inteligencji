import numpy as np
import tensorflow as tf
from tensorflow import keras as k
from sklearn.model_selection import KFold
from sklearn.model_selection import ParameterSampler

N_CLASSES = 4
MAX_TRAIN = 2000
MAX_TEST_PER_CLASS = 200
RANDOM_STATE = 42
EPOCHS_CV = 4
EPOCHS_FINAL = 12
BATCH_SIZE = 32
N_FOLDS = 2
N_RANDOM_SEARCH = 6

(x_train_full, y_train_full), (x_test_full, y_test_full) = k.datasets.cifar10.load_data()
classes_use = [0, 1, 2, 3]
mask_train = np.isin(y_train_full.ravel(), classes_use)
mask_test = np.isin(y_test_full.ravel(), classes_use)
x_train_full = x_train_full[mask_train]
y_train_full = y_train_full[mask_train]
x_test_full = x_test_full[mask_test]
y_test_full = y_test_full[mask_test]

label_map = {c: i for i, c in enumerate(classes_use)}
y_train_full = np.array([label_map[y.ravel()[0]] for y in y_train_full])
y_test_full = np.array([label_map[y.ravel()[0]] for y in y_test_full])

idx = np.arange(len(x_train_full))
np.random.seed(RANDOM_STATE)
np.random.shuffle(idx)
idx = idx[:MAX_TRAIN]
x_train_full = x_train_full[idx]
y_train_full = y_train_full[idx]

x_test_sub = []
y_test_sub = []
for c in range(N_CLASSES):
    mc = y_test_full == c
    idx_c = np.where(mc)[0][:MAX_TEST_PER_CLASS]
    x_test_sub.append(x_test_full[idx_c])
    y_test_sub.append(y_test_full[idx_c])
x_test = np.concatenate(x_test_sub, axis=0)
y_test = np.concatenate(y_test_sub, axis=0)

mean = x_train_full.astype("float32").mean(axis=(0, 1, 2))
std = x_train_full.astype("float32").std(axis=(0, 1, 2)) + 1e-7
x_train_full = (x_train_full.astype("float32") - mean) / std
x_test = (x_test.astype("float32") - mean) / std
y_train_cat = k.utils.to_categorical(y_train_full, N_CLASSES)
y_test_cat = k.utils.to_categorical(y_test, N_CLASSES)


def cnn_model(num_filters):
    drop_dense = 0.5
    drop_conv = 0
    model = k.Sequential()
    model.add(k.layers.Conv2D(num_filters, (3, 3), activation="relu", kernel_regularizer=None, input_shape=(32, 32, 3), padding="same"))
    model.add(k.layers.BatchNormalization(axis=-1))
    model.add(k.layers.Conv2D(num_filters, (3, 3), activation="relu", kernel_regularizer=None, padding="same"))
    model.add(k.layers.BatchNormalization(axis=-1))
    model.add(k.layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(k.layers.Dropout(drop_conv))
    model.add(k.layers.Conv2D(2 * num_filters, (3, 3), activation="relu", kernel_regularizer=None, padding="same"))
    model.add(k.layers.BatchNormalization(axis=-1))
    model.add(k.layers.Conv2D(2 * num_filters, (3, 3), activation="relu", kernel_regularizer=None, padding="same"))
    model.add(k.layers.BatchNormalization(axis=-1))
    model.add(k.layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(k.layers.Dropout(drop_conv))
    model.add(k.layers.Conv2D(4 * num_filters, (3, 3), activation="relu", kernel_regularizer=None, padding="same"))
    model.add(k.layers.BatchNormalization(axis=-1))
    model.add(k.layers.Conv2D(4 * num_filters, (3, 3), activation="relu", kernel_regularizer=None, padding="same"))
    model.add(k.layers.BatchNormalization(axis=-1))
    model.add(k.layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(k.layers.Dropout(drop_conv))
    model.add(k.layers.Flatten())
    model.add(k.layers.Dense(512, activation="relu", kernel_regularizer=None))
    model.add(k.layers.BatchNormalization())
    model.add(k.layers.Dropout(drop_dense))
    model.add(k.layers.Dense(N_CLASSES, activation="softmax"))
    model.compile(
        loss="categorical_crossentropy",
        metrics=["accuracy"],
        optimizer=k.optimizers.Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999, epsilon=1e-08),
    )
    return model


def augmentation_generator(rotation_range, width_shift_range, height_shift_range, zoom_range):
    return k.preprocessing.image.ImageDataGenerator(
        rotation_range=rotation_range,
        width_shift_range=width_shift_range,
        height_shift_range=height_shift_range,
        zoom_range=zoom_range,
        fill_mode="nearest",
    )


param_dist = {
    "rotation_range": [5, 10, 15, 20, 25],
    "width_shift_range": [0.05, 0.1, 0.15, 0.2],
    "height_shift_range": [0.05, 0.1, 0.15, 0.2],
    "zoom_range": [0.0, 0.1, 0.15, 0.2],
}
cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
candidates = list(ParameterSampler(param_dist, n_iter=N_RANDOM_SEARCH, random_state=RANDOM_STATE))
best_score = -1
best_params = None

for i, params in enumerate(candidates):
    r, w, h, z = params["rotation_range"], params["width_shift_range"], params["height_shift_range"], params["zoom_range"]
    scores = []
    for _, (tr_idx, val_idx) in enumerate(cv.split(x_train_full)):
        x_tr = x_train_full[tr_idx]
        y_tr = y_train_cat[tr_idx]
        x_val = x_train_full[val_idx]
        y_val = y_train_cat[val_idx]
        gen = augmentation_generator(r, w, h, z)
        model = cnn_model(32)
        model.fit(
            gen.flow(x_tr, y_tr, batch_size=BATCH_SIZE, seed=RANDOM_STATE),
            steps_per_epoch=max(1, len(x_tr) // BATCH_SIZE),
            epochs=EPOCHS_CV,
            validation_data=(x_val, y_val),
            verbose=0,
        )
        _, acc = model.evaluate(x_val, y_val, verbose=0)
        scores.append(acc)
    mean_acc = np.mean(scores)
    print(f"Random search {i+1}/{N_RANDOM_SEARCH} params {params} -> CV acc {mean_acc:.4f}")
    if mean_acc > best_score:
        best_score = mean_acc
        best_params = params

print("Best augmentation params:", best_params, "CV accuracy:", best_score)

gen_final = augmentation_generator(
    best_params["rotation_range"],
    best_params["width_shift_range"],
    best_params["height_shift_range"],
    best_params["zoom_range"],
)
model_final = cnn_model(32)
model_final.fit(
    gen_final.flow(x_train_full, y_train_cat, batch_size=BATCH_SIZE, seed=RANDOM_STATE),
    steps_per_epoch=max(1, len(x_train_full) // BATCH_SIZE),
    epochs=EPOCHS_FINAL,
    validation_split=0.0,
    verbose=1,
)
loss_test, acc_test = model_final.evaluate(x_test, y_test_cat, verbose=1)
print(f"Final test loss: {loss_test:.4f}, test accuracy: {acc_test:.4f}")
