import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow import keras as k

IMG_SIZE = 64
LATENT_DIM = 128
BATCH_SIZE = 64
EPOCHS = 100
MAX_IMAGES = 15000
DATA_DIR = "cats"
OUTPUT_DIR = "generated_samples"
LR = 2e-4


def load_images(path_pattern, max_n=None, size=IMG_SIZE):
    paths = glob.glob(path_pattern)[:max_n]
    images = []
    for p in paths:
        try:
            img = k.preprocessing.image.load_img(p, target_size=(size, size), color_mode="rgb")
            img = k.preprocessing.image.img_to_array(img)
            images.append(img)
        except Exception:
            continue
    if not images:
        raise FileNotFoundError(f"No images loaded from {path_pattern}")
    x = np.array(images, dtype=np.float32)
    x = (x / 127.5) - 1.0
    return x


def build_generator(latent_dim):
    model = k.Sequential([
        k.layers.Input(shape=(latent_dim,)),
        k.layers.Dense(4 * 4 * 512, use_bias=False),
        k.layers.BatchNormalization(),
        k.layers.ReLU(),
        k.layers.Reshape((4, 4, 512)),
        k.layers.Conv2DTranspose(256, 4, strides=2, padding="same", use_bias=False),
        k.layers.BatchNormalization(),
        k.layers.ReLU(),
        k.layers.Conv2DTranspose(128, 4, strides=2, padding="same", use_bias=False),
        k.layers.BatchNormalization(),
        k.layers.ReLU(),
        k.layers.Conv2DTranspose(64, 4, strides=2, padding="same", use_bias=False),
        k.layers.BatchNormalization(),
        k.layers.ReLU(),
        k.layers.Conv2DTranspose(3, 4, strides=2, padding="same", activation="tanh"),
    ])
    return model


def build_discriminator(img_size=IMG_SIZE):
    model = k.Sequential([
        k.layers.Input(shape=(img_size, img_size, 3)),
        k.layers.Conv2D(64, 4, strides=2, padding="same"),
        k.layers.LeakyReLU(0.2),
        k.layers.Dropout(0.3),
        k.layers.Conv2D(128, 4, strides=2, padding="same"),
        k.layers.LeakyReLU(0.2),
        k.layers.Dropout(0.3),
        k.layers.Conv2D(256, 4, strides=2, padding="same"),
        k.layers.LeakyReLU(0.2),
        k.layers.Dropout(0.3),
        k.layers.Conv2D(512, 4, strides=2, padding="same"),
        k.layers.LeakyReLU(0.2),
        k.layers.Dropout(0.3),
        k.layers.Flatten(),
        k.layers.Dense(1),
    ])
    return model


def train_step(generator, discriminator, real_batch, g_opt, d_opt, bce):
    n = real_batch.shape[0]
    noise = tf.random.normal([n, LATENT_DIM])
    with tf.GradientTape() as gt, tf.GradientTape() as dt:
        fake = generator(noise, training=True)
        real_logits = discriminator(real_batch, training=True)
        fake_logits = discriminator(fake, training=True)
        g_loss = bce(tf.ones_like(fake_logits), fake_logits)
        d_loss = bce(tf.ones_like(real_logits), real_logits) + bce(tf.zeros_like(fake_logits), fake_logits)
    g_opt.apply_gradients(zip(gt.gradient(g_loss, generator.trainable_variables), generator.trainable_variables))
    d_opt.apply_gradients(zip(dt.gradient(d_loss, discriminator.trainable_variables), discriminator.trainable_variables))
    return float(g_loss), float(d_loss)


def train():
    base = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base, DATA_DIR, "*.jpg")
    x_train = load_images(data_path, max_n=MAX_IMAGES, size=IMG_SIZE)
    dataset = tf.data.Dataset.from_tensor_slices(x_train).shuffle(len(x_train)).batch(BATCH_SIZE, drop_remainder=True)

    generator = build_generator(LATENT_DIM)
    discriminator = build_discriminator(IMG_SIZE)
    bce = k.losses.BinaryCrossentropy(from_logits=True)
    g_opt = k.optimizers.Adam(LR, beta_1=0.5)
    d_opt = k.optimizers.Adam(LR, beta_1=0.5)

    os.makedirs(os.path.join(base, OUTPUT_DIR), exist_ok=True)
    fixed_noise = tf.random.normal([16, LATENT_DIM])

    for epoch in range(EPOCHS):
        g_acc, d_acc = [], []
        for batch in dataset:
            g_l, d_l = train_step(generator, discriminator, batch, g_opt, d_opt, bce)
            g_acc.append(g_l)
            d_acc.append(d_l)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            gen_imgs = generator(fixed_noise, training=False).numpy()
            gen_imgs = ((gen_imgs + 1) * 127.5).astype(np.uint8)
            grid = np.zeros((4 * IMG_SIZE, 4 * IMG_SIZE, 3), dtype=np.uint8)
            for i in range(4):
                for j in range(4):
                    grid[i * IMG_SIZE:(i + 1) * IMG_SIZE, j * IMG_SIZE:(j + 1) * IMG_SIZE] = gen_imgs[i * 4 + j]
            out_path = os.path.join(base, OUTPUT_DIR, f"epoch_{epoch + 1:04d}.png")
            k.preprocessing.image.save_img(out_path, grid)
            print(f"Epoch {epoch + 1}/{EPOCHS} g={np.mean(g_acc):.4f} d={np.mean(d_acc):.4f} -> {out_path}")

    generator.save(os.path.join(base, "generator.keras"))
    discriminator.save(os.path.join(base, "discriminator.keras"))


if __name__ == "__main__":
    train()
