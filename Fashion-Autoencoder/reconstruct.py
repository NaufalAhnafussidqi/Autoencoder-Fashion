import torch
import torch.nn as nn
from torchvision import datasets, transforms
import argparse
import matplotlib.pyplot as plt
import os

class Encoder(nn.Module):
    def __init__(self, latent_dim):
        super(Encoder, self).__init__()
        self.flatten = nn.Flatten()
        self.fc = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
    def forward(self, x):
        x = self.flatten(x)
        return self.fc(x)

class Decoder(nn.Module):
    def __init__(self, latent_dim):
        super(Decoder, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )
    def forward(self, z):
        x_recon = self.fc(z)
        return x_recon.view(-1, 1, 28, 28)

class Autoencoder(nn.Module):
    def __init__(self, latent_dim):
        super(Autoencoder, self).__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon

def main():
    parser = argparse.ArgumentParser(description="Merekontruksi Citra Fashion-MNIST via Terminal")
    parser.add_argument('--model', type=str, required=True, help="Path ke file model .pth")
    parser.add_argument('--index', type=int, required=True, help="Indeks gambar yang ingin direkonstruksi (0-9999)")
    parser.add_argument('--latent_dim', type=int, default=32, help="Ukuran latent dimension model (2, 8, atau 32)")
    
    args = parser.parse_args()
    
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
    
    if args.index < 0 or args.index >= len(test_dataset):
        print(f"Error: Indeks harus berada di rentang 0 sampai {len(test_dataset)-1}")
        return

    img_tensor, _ = test_dataset[args.index]
    img_input = img_tensor.unsqueeze(0) 
    
    model = Autoencoder(latent_dim=args.latent_dim)
    if not os.path.exists(args.model):
        print(f"Error: File model '{args.model}' tidak ditemukan!")
        return
        
    model.load_state_dict(torch.load(args.model, map_location=torch.device('cpu')))
    model.eval()
    
    with torch.no_grad():
        img_recon = model(img_input)
    
    img_input_np = img_tensor.squeeze().numpy()
    img_recon_np = img_recon.squeeze().numpy()
    
    plt.imsave('original.png', img_input_np, cmap='gray')
    plt.imsave('reconstructed.png', img_recon_np, cmap='gray')
    
    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(img_input_np, cmap='gray')
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    axes[1].imshow(img_recon_np, cmap='gray')
    axes[1].set_title(f"Reconstructed (Lat {args.latent_dim})")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('comparison.png')
    plt.close()
    
    print(f"Sukses! Gambar indeks {args.index} berhasil direkonstruksi.")
    print("File yang dihasilkan: 'original.png', 'reconstructed.png', dan 'comparison.png'.")

if __name__ == '__main__':
    main()