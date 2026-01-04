import torch
import cv2
from torchvision import transforms, models
from PIL import Image
import torch.nn.functional as F

# setup device
hardware = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"jalan di {hardware}")

# load model RN4
def muatModel():
    modelArsitektur = models.resnet34(pretrained=False)
    modelArsitektur.fc = torch.nn.Linear(modelArsitektur.fc.in_features, 3)
    modelArsitektur.load_state_dict(torch.load('face_mask_model.pth', map_location=hardware))
    modelArsitektur.to(hardware)
    modelArsitektur.eval() # set model ke evaluation mode
    return modelArsitektur

modelUtama = muatModel()

# transform gambar gen
transformasiGambar = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

petaKlasifikasi = {0: "pakai masker", 1: "ga pakai masker", 2: "cara pakai salah"}
daftarWarna = {0: (0, 255, 0), 1: (0, 0, 255), 2: (0, 255, 255)}

captureVideo = cv2.VideoCapture(0)

while True:
    berhasilBaca, bingkaiGambar = captureVideo.read()
    if not berhasilBaca: break

    # load frame untuk komputer
    gambarRGB = cv2.cvtColor(bingkaiGambar, cv2.COLOR_BGR2RGB)
    gambarPil = Image.fromarray(gambarRGB)
    gambarInput = transformasiGambar(gambarPil).unsqueeze(0).to(hardware)

    with torch.no_grad():
        hasilPrediksi = modelUtama(gambarInput)
        # probabilitas untuk softmax
        probabilitas = F.softmax(hasilPrediksi, dim=1)
        tingkatKeyakinan, indeksPrediksi = torch.max(probabilitas, 1)
        
        skorKeyakinan = tingkatKeyakinan.item()
        
        # logika filter (threshold 0.6)
        if skorKeyakinan < 0.6:
            labelTeks = "menganalisis..."
            warnaLabel = (255, 255, 255)
        else:
            labelTeks = f"{petaKlasifikasi[indeksPrediksi.item()]}"
            warnaLabel = daftarWarna[indeksPrediksi.item()]

    # visual untuk frame
    cv2.putText(bingkaiGambar, labelTeks, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, warnaLabel, 2)
    cv2.rectangle(bingkaiGambar, (10, 10), (bingkaiGambar.shape[1]-10, bingkaiGambar.shape[0]-10), warnaLabel, 2)
    
    cv2.imshow('Live Face Mask Detection', bingkaiGambar)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

captureVideo.release()
cv2.destroyAllWindows()