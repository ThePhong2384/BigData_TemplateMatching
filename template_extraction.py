import torch, os
import torchvision.ops as ops
from segment_anything import sam_model_registry
from PIL import Image
import numpy as np

# CHỈ CẦN FILE NÀY (350MB)
CHECKPOINT = "sam_hq_vit_b.pth" 
MODEL_TYPE = "vit_b"
DEVICE = torch.device('cpu')
BBOX = [212, 221, 273, 284] 

def main():
    # Nạp SAM Base
    sam = sam_model_registry[MODEL_TYPE]().to(DEVICE)
    sam.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE), strict=False)
    encoder = sam.image_encoder.eval()

    img = Image.open("test.jpg").convert("RGB")
    W_orig, H_orig = img.size 
    img_tensor = torch.as_tensor(np.array(img.resize((1024, 1024)))).permute(2, 0, 1).unsqueeze(0).float()

    with torch.no_grad():
        # Lấy đặc trưng 256 kênh trực tiếp từ SAM
        f = encoder(img_tensor) 
        
        # RoIAlign trên không gian 64x64 (SAM output)
        scale = 64.0 / max(W_orig, H_orig) 
        roi = torch.tensor([[0, BBOX[0]*scale, BBOX[1]*scale, BBOX[2]*scale, BBOX[3]*scale]])
        
        tw, th = int(np.ceil((BBOX[2]-BBOX[0])*scale)), int(np.ceil((BBOX[3]-BBOX[1])*scale))
        template = ops.roi_align(f, roi, output_size=(th, tw), aligned=True)

        torch.save(template, "template.pt")
        print(f"Thành công! Mẫu 256 kênh đã sẵn sàng. Kích thước: {template.shape}")

if __name__ == "__main__":
    main()