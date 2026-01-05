import torch
from torchvision import transforms, models
from PIL import Image
import argparse
import matplotlib.pyplot as plt
import warnings

petaKlasifikasi = {0: "pakai_masker", 1: "ga_pakai_masker", 2: "cara_pakai_salah"}

# transformasi gambar (disamain dengan proses training model)
transformasiGambar = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def muatModel(jalurModel='face_mask_model_v2.pth'):
    """memuat model yang sudah dilatih dari jalur/path yang ditentukan"""
    hardware = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    arsitekturModel = models.resnet34(pretrained=True)
    arsitekturModel.fc = torch.nn.Linear(arsitekturModel.fc.in_features, 3)  # 3 kelas output
    arsitekturModel.load_state_dict(torch.load(jalurModel, map_location=hardware))
    arsitekturModel.to(hardware)
    arsitekturModel.eval()  # set model ke mode evaluasi
    return arsitekturModel, hardware

def prediksiGambar(jalurGambar, modelUtama, hardware):
    """memprediksi kelas dari gambar yang diberikan"""
    gambarAsli = Image.open(jalurGambar).convert("RGB")
    gambarInput = transformasiGambar(gambarAsli).unsqueeze(0).to(hardware) # tambah dimensi batch

    with torch.no_grad():
        hasilOutput = modelUtama(gambarInput)
        _, indeksPrediksi = torch.max(hasilOutput, 1)
    
    labelHasil = petaKlasifikasi[indeksPrediksi.item()]
    return labelHasil, gambarAsli

def tampilkanHasil(gambar, hasilPrediksi):
    """menampilkan gambar beserta label hasil prediksi"""
    plt.imshow(gambar)
    plt.title(f"prediksi: {hasilPrediksi}")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    
    warnings.filterwarnings("ignore")
    penguraiArgumen = argparse.ArgumentParser(description="Prediksi status masker pada sebuah gambar.")
    penguraiArgumen.add_argument("jalurGambar", type=str, help="Jalur menuju file gambar input")
    penguraiArgumen.add_argument("--jalurModel", type=str, default="face_mask_model.pth", help="Jalur menuju file model .pth")
    argumen = penguraiArgumen.parse_args()

    # memuat model dan prediksi
    modelTerlatih, perangkat = muatModel(argumen.jalurModel)
    hasil, gambarDoc = prediksiGambar(argumen.jalurGambar, modelTerlatih, perangkat)

    print(f"hasil prediksi: {hasil}")
    tampilkanHasil(gambarDoc, hasil)