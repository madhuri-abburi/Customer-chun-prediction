import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src.data_preprocessing import preprocess_data
from src.gan_model import Generator, Discriminator


def train_gan():

    print("\n🚀 Training GAN for Churn Data...\n")

    # ---------------- LOAD DATA ----------------
    X_train, X_test, y_train, y_test, _, _ = preprocess_data()

    # Convert ALL to float32
    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test.values, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train = X_train.to(device)
    X_test = X_test.to(device)
    y_test = y_test.to(device)

    noise_dim = 100
    feature_dim = X_train.shape[1]

    generator = Generator(noise_dim, feature_dim).to(device)
    discriminator = Discriminator(feature_dim).to(device)

    criterion = nn.BCELoss()
    g_optimizer = optim.Adam(generator.parameters(), lr=0.0002)
    d_optimizer = optim.Adam(discriminator.parameters(), lr=0.0002)

    epochs = 50
    batch_size = 64

    # ---------------- TRAIN ----------------
    for epoch in range(epochs):

        for i in range(0, len(X_train), batch_size):

            real_data = X_train[i:i+batch_size]
            batch_len = real_data.size(0)

            real_labels = torch.ones(batch_len, 1, device=device)
            fake_labels = torch.zeros(batch_len, 1, device=device)

            # ----- Train Discriminator -----
            noise = torch.randn(batch_len, noise_dim, device=device)
            fake_data = generator(noise)

            d_real = discriminator(real_data)
            d_fake = discriminator(fake_data.detach())

            d_loss_real = criterion(d_real, real_labels)
            d_loss_fake = criterion(d_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake

            d_optimizer.zero_grad()
            d_loss.backward()
            d_optimizer.step()

            # ----- Train Generator -----
            output = discriminator(fake_data)
            g_loss = criterion(output, real_labels)

            g_optimizer.zero_grad()
            g_loss.backward()
            g_optimizer.step()

        if epoch % 10 == 0:
            print(f"Epoch [{epoch}/{epochs}] "
                  f"D Loss: {d_loss.item():.4f} "
                  f"G Loss: {g_loss.item():.4f}")

    print("\n✅ GAN Training Completed\n")

    # ---------------- GENERATE SYNTHETIC DATA ----------------
    noise = torch.randn(len(X_test), noise_dim, device=device)
    synthetic_data = generator(noise)

    synthetic_labels = torch.ones(len(synthetic_data), device=device)

    combined_X = torch.cat([X_test, synthetic_data], dim=0)
    combined_y = torch.cat([y_test, synthetic_labels], dim=0)

    # ---------------- EVALUATION ----------------
    with torch.no_grad():
        preds = discriminator(combined_X)
        preds = (preds > 0.5).float().view(-1)

    combined_y = combined_y.view(-1)

    acc = accuracy_score(combined_y.cpu(), preds.cpu())
    prec = precision_score(combined_y.cpu(), preds.cpu())
    rec = recall_score(combined_y.cpu(), preds.cpu())
    f1 = f1_score(combined_y.cpu(), preds.cpu())

    print("📊 Evaluation Metrics:")
    print("Accuracy :", round(acc, 4))
    print("Precision:", round(prec, 4))
    print("Recall   :", round(rec, 4))
    print("F1 Score :", round(f1, 4))


if __name__ == "__main__":
    train_gan()